"""Valid data-bearing catalogs, and one breaker per data and live check ID.

Collection IDs start with their kind (``vector``, ``raster``, ``zarr``); breakers add missing kinds.
"""

from __future__ import annotations

import json
import shutil
import struct
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from hypothesis import strategies as st

from rashid_core import ValidationOptions, ids
from rashid_core._media import COG_MEDIA_TYPE, PARQUET_MEDIA_TYPE
from rashid_core.live import ProbeResponse
from tests.conftest import CatalogBuilder, CollectionBuilder, mutate_json
from tests.integration import _data_assets as assets
from tests.integration.test_data_catalog import _TABLE_COLUMNS
from tests.integration.test_data_storage import _FLOOD_TABLE, _classified_asset
from tests.property.registry import (
    Breaker,
    Where,
    at,
    at_last_link,
    breaks,
    root_catalog,
    whole_catalog,
)
from tests.unit.test_data_zarr import STORES, zarr_asset

#: Where the live breakers say the catalog is published. TreeProber serves it.
BASE_URL = "https://data.example.com/"

#: The metadata passes say nothing about bytes, so the data and live runs skip them.
_LEAN = ValidationOptions(rules=(), structural=False, extensions=False)


# --- valid catalogs ---------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """One collection of a base catalog."""

    kind: str  # "vector", "raster", or "zarr"
    name: str
    items: int = 1
    store: str = "flat"
    #: The west edge the raster files store; STAC wraps what passes 180.
    west: float = assets.BBOX[0]


_NAMES = st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=6)
_SPECS = st.one_of(
    st.builds(Spec, st.just("vector"), _NAMES, st.integers(0, 2)),
    st.builds(
        Spec,
        st.just("raster"),
        _NAMES,
        st.integers(1, 2),
        west=st.sampled_from([assets.BBOX[0], assets.BBOX[0] + 360, 179.0]),
    ),
    st.builds(Spec, st.just("zarr"), _NAMES, st.just(0), st.sampled_from(["flat", "pyramid"])),
)


def catalog_specs() -> st.SearchStrategy[list[Spec]]:
    """One to three collections with distinct names, of any mix of kinds."""
    return st.lists(_SPECS, min_size=1, max_size=3, unique_by=lambda spec: spec.name)


def _write_members(store: Path) -> None:
    """Give each node of a fixture store its own document, as a Zarr writer does."""
    root = json.loads((store / "zarr.json").read_text(encoding="utf-8"))
    for name, member in root.get("consolidated_metadata", {}).get("metadata", {}).items():
        (store / name).mkdir(parents=True, exist_ok=True)
        (store / name / "zarr.json").write_text(json.dumps(member), encoding="utf-8")


def write_catalog(root: Path, specs: list[Spec]) -> Path:
    """Write a valid catalog holding ``specs`` at ``root`` and return it."""
    CatalogBuilder(root, self_base=BASE_URL).write()
    for spec in specs:
        add_collection(root, spec)
    return root


def _wrapped(longitude: float) -> float:
    return longitude - 360 if longitude > 180 else longitude


def _asset(href: str, media_type: str) -> dict[str, Any]:
    return {"href": href, "type": media_type, "roles": ["data"]}


def seal(document: Path) -> None:
    """Declare the true file:size and file:checksum of every local file asset."""

    def update(data: dict[str, Any]) -> None:
        for asset in data.get("assets", {}).values():
            href = asset.get("href")
            if isinstance(href, str) and "://" not in href and (document.parent / href).is_file():
                payload = (document.parent / href).read_bytes()
                asset["file:size"] = len(payload)
                asset["file:checksum"] = assets.multihash(payload)

    mutate_json(document, update)


def add_collection(root: Path, spec: Spec) -> Path:
    """Write one valid collection of ``spec.kind``, link it from the root, and return its directory."""
    cid = f"{spec.kind}-{spec.name}"
    directory = root / cid
    title = f"Collection {cid}"
    if spec.kind == "zarr":
        CollectionBuilder(cid, 0, title, assets={"data": zarr_asset()}).write(directory)
        shutil.copytree(STORES / spec.store, directory / "data.zarr")
        _write_members(directory / "data.zarr")
    else:
        vector = spec.kind == "vector"
        href, media_type = (
            ("./data.parquet", PARQUET_MEDIA_TYPE) if vector else ("./data.tif", COG_MEDIA_TYPE)
        )
        extra: dict[str, Any] = {"table:columns": _TABLE_COLUMNS} if vector else {}
        own = {"data": _asset(href, media_type)} if vector else {}
        collection = CollectionBuilder(cid, 0, title, assets=own, **extra)
        properties: dict[str, Any] = {"datetime": "2024-01-01T00:00:00Z", **extra}
        for index in range(spec.items):
            collection.item(
                f"{cid}-{index}", assets={"data": _asset(href, media_type)}, properties=properties
            )
        collection.write(directory)
        bbox = [_wrapped(spec.west), 50.0, _wrapped(spec.west + 2), 52.0]
        middle = [_wrapped(spec.west + 1), 51.0]
        located = {"bbox": bbox, "geometry": {"type": "Point", "coordinates": middle}}
        mutate_json(
            directory / "collection.json",
            lambda d: d["extent"]["spatial"].update(bbox=[bbox]),
        )
        own_dir = [directory] if vector else []
        for holder in [*own_dir, *(directory / item.item_id for item in collection.items)]:
            if vector:
                assets.write_geoparquet(holder / "data.parquet")
            else:
                assets.write_cog(holder / "data.tif", size=256, west=spec.west)
                mutate_json(holder / f"{holder.name}.json", lambda d: d.update(located))
        for document in directory.rglob("*.json"):
            seal(document)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {
                "rel": "child",
                "href": f"./{cid}/collection.json",
                "type": "application/json",
                "title": title,
            }
        ),
    )
    return directory


def collection_of(root: Path, kind: str) -> Path:
    """The first collection of ``kind``, added if the catalog has none."""
    found = sorted(root.glob(f"{kind}-*/collection.json"))
    return found[0].parent if found else add_collection(root, Spec(kind, "added"))


def first_item(directory: Path) -> Path:
    """The first item document under a raster collection, which always has one."""
    return min(directory.glob("*/*.json"))


# --- the live host ------------------------------------------------------------


@dataclass(frozen=True)
class TreeProber:
    """A host serving ``root`` under :data:`BASE_URL`; each flag breaks one behavior."""

    root: Path
    down: bool = False
    ranges: bool = True
    origin: bool = True
    expose: bool = True
    preflight_headers: str = (
        "Range, If-Match, If-Modified-Since, If-None-Match, If-Unmodified-Since"
    )
    redirect_http: bool = False
    store_cors: bool = True
    client_requests: bool = True
    served_type: str | None = None
    version: int = 11

    def _file(self, url: str) -> Path | None:
        path = self.root / unquote(url.removeprefix(BASE_URL))
        return path if url.startswith(BASE_URL) and path.is_file() else None

    def _up(self) -> None:
        if self.down:
            raise OSError("connection refused")

    def get_range(self, url: str) -> ProbeResponse:
        self._up()
        headers: dict[str, str] = {}
        if self.origin and (self.store_cors or not url.endswith("/zarr.json")):
            headers["access-control-allow-origin"] = "*"
        if self.expose:
            headers["access-control-expose-headers"] = "Content-Range, Accept-Ranges, ETag"
        if self.ranges:
            headers["accept-ranges"] = "bytes"
        status = 206 if self.ranges else 200
        status = status if self._file(url) else 404
        return ProbeResponse(status=status, headers=headers, version=self.version)

    def head(self, url: str) -> ProbeResponse:
        self._up()
        if self.redirect_http:
            return ProbeResponse(
                status=301, headers={"location": "http://" + url.removeprefix("https://")}
            )
        path = self._file(url)
        if path is None:
            return ProbeResponse(status=404, headers={})
        served = {} if self.served_type is None else {"content-type": self.served_type}
        length = {"content-length": str(path.stat().st_size)}
        return ProbeResponse(status=200, headers={**length, **served})

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        """Each request that :class:`Prober` has no method for, answered as RFC 9110 says."""
        self._up()
        path = self._file(url)
        if path is None or not url.startswith(BASE_URL):
            return ProbeResponse(status=404, headers={"access-control-allow-origin": "*"})
        size = path.stat().st_size
        answered = {"access-control-allow-origin": "*", "content-length": str(size)}
        answered["access-control-expose-headers"] = "Content-Range, Accept-Ranges, ETag"
        first, _, last = headers.get("Range", "").removeprefix("bytes=").partition("-")
        if method == "HEAD" or not last:
            return ProbeResponse(status=200, headers=answered)
        if not self.client_requests and not first:
            return ProbeResponse(status=200, headers=answered)
        start = int(first) if first else max(size - int(last), 0)
        end = min(int(last), size - 1) if first else size - 1
        if start > end:
            return ProbeResponse(status=416, headers=answered)
        answered["content-range"] = f"bytes {start}-{end}/{size}"
        answered["content-length"] = str(end - start + 1)
        return ProbeResponse(status=206, headers=answered)

    def preflight(self, url: str) -> ProbeResponse:
        self._up()
        headers = {
            "access-control-allow-origin": "*",
            "access-control-allow-methods": "GET, HEAD",
            "access-control-allow-headers": self.preflight_headers,
        }
        return ProbeResponse(status=204, headers=headers)


def live_options(prober: TreeProber, *, data: bool = False) -> ValidationOptions:
    """Probe ``prober``'s tree as published under :data:`BASE_URL`."""
    return replace(_LEAN, data=data, live=True, live_prober=prober, live_base_url=BASE_URL)


# --- data breakers ------------------------------------------------------------


def _edit_asset(document: Path, key: str, **fields: Any) -> None:
    mutate_json(document, lambda d: d["assets"][key].update(fields))


def _rewrite(document: Path, write: Any) -> ValidationOptions:
    """Rewrite the bytes of ``document``'s data asset with ``write``, then reseal them."""
    href = load(document)["assets"]["data"]["href"]
    write(document.parent / href)
    seal(document)
    return _LEAN


def load(document: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(document.read_text(encoding="utf-8"))
    return data


def _vector(root: Path) -> Path:
    return collection_of(root, "vector") / "collection.json"


def _raster(root: Path) -> Path:
    return collection_of(root, "raster") / "collection.json"


def _zarr(root: Path) -> Path:
    return collection_of(root, "zarr") / "collection.json"


def _raster_item(root: Path) -> Path:
    return first_item(collection_of(root, "raster"))


@breaks(ids.DAT_UNAVAILABLE, at(whole_catalog))
def _unreachable_asset(root: Path) -> ValidationOptions:
    asset = _asset("s3://bucket/data.parquet", PARQUET_MEDIA_TYPE)
    mutate_json(_vector(root), lambda d: d["assets"].__setitem__("upstream", asset))
    return _LEAN


@breaks(ids.DAT_CHECKSUM, at(_vector, "/assets/data/file:checksum"))
def _wrong_checksum(root: Path) -> ValidationOptions:
    _edit_asset(_vector(root), "data", **{"file:checksum": assets.multihash(b"")})
    return _LEAN


@breaks(ids.DAT_SIZE, at(_vector, "/assets/data/file:size"))
def _wrong_size(root: Path) -> ValidationOptions:
    document = _vector(root)
    size = load(document)["assets"]["data"]["file:size"]
    _edit_asset(document, "data", **{"file:size": size + 1})
    return _LEAN


@breaks(ids.DAT_FORMAT, at(_vector, "/assets/data/type"))
def _wrong_media_type(root: Path) -> ValidationOptions:
    _edit_asset(_vector(root), "data", type="application/vnd.pmtiles")
    return _LEAN


@breaks(ids.DAT_CONSISTENCY, at(_raster_item, "/assets/data"))
def _bbox_elsewhere(root: Path) -> ValidationOptions:
    mutate_json(_raster_item(root), lambda d: d.__setitem__("bbox", [10.0, 60.0, 12.0, 62.0]))
    return _LEAN


@breaks(ids.DAT_PARTITION_SCHEMA, at(_vector, "/partition:glob"))
def _diverging_partitions(root: Path) -> ValidationOptions:
    document = _vector(root)
    parts = document.parent / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", columns={"extra": list(range(6))})
    mutate_json(document, lambda d: d.__setitem__("partition:glob", "parts/*.parquet"))
    return _LEAN


@breaks(ids.DAT_TABULAR, at(_vector, "/assets/data"))
def _undocumented_table(root: Path) -> ValidationOptions:
    document = _vector(root)
    mutate_json(document, lambda d: d.pop("table:columns"))
    return _rewrite(document, lambda path: assets.write_geoparquet(path, geo=False))


@breaks(ids.DAT_MIRROR, at(_raster, "/assets/items"))
def _mirror_without_ids(root: Path) -> ValidationOptions:
    return _mirror(root, None)


@breaks(ids.MIR_LAYOUT, at(_raster, "/assets/items"))
def _mirror_with_json_assets(root: Path) -> ValidationOptions:
    return _mirror(root, ["a"], layout={"assets": pa.array(['{"data": {}}'])})


def _mirror(root: Path, item_ids: list[str] | None, **columns: Any) -> ValidationOptions:
    directory = collection_of(root, "raster")
    mirror = {"href": "./items.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["collection-mirror"]}
    mutate_json(directory / "collection.json", lambda d: d["assets"].__setitem__("items", mirror))
    assets.write_item_mirror(directory / "items.parquet", item_ids, **columns)
    seal(directory / "collection.json")
    return _LEAN


@breaks(ids.DAT_VECTOR_COLUMNS, at(_vector, "/assets/data"))
def _undocumented_vector(root: Path) -> ValidationOptions:
    mutate_json(_vector(root), lambda d: d.pop("table:columns"))
    return _LEAN


@breaks(ids.DAT_COLUMN_SCHEMA, at(_vector, "/table:columns"))
def _undeclared_column(root: Path) -> ValidationOptions:
    mutate_json(_vector(root), lambda d: d["table:columns"].pop())
    return _LEAN


@breaks(ids.DAT_COLUMN_CLASH, at(_vector, "/assets"))
def _text_in_a_second_table(root: Path) -> ValidationOptions:
    document = _vector(root)
    table = _asset("./names.parquet", PARQUET_MEDIA_TYPE)
    mutate_json(document, lambda d: d["assets"].__setitem__("names", table))
    pq.write_table(pa.table({"value": ["one"]}), document.parent / "names.parquet")
    return _LEAN


@breaks(ids.DAT_OVERVIEW_FORMAT, at(_raster, "/assets/overview"))
def _single_band_overview(root: Path) -> ValidationOptions:
    directory = collection_of(root, "raster")
    overview = {"href": "./overview.tif", "type": COG_MEDIA_TYPE, "roles": ["visual", "overview"]}
    mutate_json(
        directory / "collection.json", lambda d: d["assets"].__setitem__("overview", overview)
    )
    assets.write_cog(directory / "overview.tif", size=256, count=1)
    seal(directory / "collection.json")
    return _LEAN


@breaks(ids.DAT_COLUMN_DESCRIPTIONS, at(_vector, "/assets/data"))
def _bare_column(root: Path) -> ValidationOptions:
    mutate_json(_vector(root), lambda d: d["table:columns"][0].pop("description"))
    return _LEAN


@breaks(
    ids.DAT_CLASS_COLORS,
    at(_raster_item, "/assets/data/bands/0/classification:classes/2/color_hint"),
)
def _class_color_off_the_table(root: Path) -> ValidationOptions:
    document = _raster_item(root)
    _edit_asset(document, "data", **_classified_asset(**{"permanent-water": "1E90FF"}))
    return _rewrite(
        document, lambda path: assets.write_cog(path, size=256, nodata=0, colormap=_FLOOD_TABLE)
    )


@breaks(ids.DAT_NATIVE_CRS, at(_vector, "/assets/data"))
def _registry_code_native_crs(root: Path) -> ValidationOptions:
    return _rewrite(_vector(root), lambda path: write_native_crs_geoparquet(path, "srid:3857"))


@breaks(ids.DAT_GEO_KEYS, at(_vector, "/assets/data"))
def _second_geo_key(root: Path) -> ValidationOptions:
    return _rewrite(_vector(root), lambda path: assets.repeat_geo(path, b"{}"))


@breaks(ids.DAT_RASTER_BASE, at(_raster_item, "/assets/data"))
def _base_lost_under_its_overviews(root: Path) -> ValidationOptions:
    def write(path: Path) -> None:
        assets.write_cog(path, size=600)
        with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
            out.write(np.zeros((1, out.height, out.width), dtype="uint8"))

    return replace(_rewrite(_raster_item(root), write), full_scan=True)


@breaks(ids.DAT_GEOMETRY_TYPES, at(_vector, "/assets/data"))
def _undeclared_geometry_type(root: Path) -> ValidationOptions:
    other = {"geometry_types": ["Polygon"]}
    options = _rewrite(_vector(root), lambda path: assets.write_geoparquet(path, geo_column=other))
    return replace(options, full_scan=True)


@breaks(ids.DAT_GEOMETRY_BOUNDS, at(_vector, "/assets/data"))
def _extent_without_the_data(root: Path) -> ValidationOptions:
    box = [[10.0, 60.0, 12.0, 62.0]]
    mutate_json(_vector(root), lambda d: d["extent"]["spatial"].update(bbox=box))
    return replace(_LEAN, full_scan=True)


# Byte rewrites that each break one storage rule, in the shapes the storage tests use.
_GEOPARQUET_REWRITES: dict[str, dict[str, Any]] = {
    ids.DAT_ORDERING: {"points": assets.interleaved_points()},
    ids.DAT_ROWGROUP_STATS: {"covering": False},
    ids.DAT_ROWGROUP_SIZE: {"points": assets.ordered_points(150_001), "row_group_size": 200_000},
    ids.DAT_GEOPARQUET_VERSION: {"version": "1.0.0"},
    ids.DAT_GEO_BBOX: {"geo_column": {"bbox": [14.0, 50.0, 16.0, 52.0]}},
    ids.DAT_COMPRESSION: {"compression": "none"},
}
_COG_REWRITES: dict[str, Any] = {
    ids.DAT_COG: assets.write_plain_tiff,
    ids.DAT_COG_STATS: lambda path: assets.write_cog(path, size=256, stats=False),
    ids.DAT_VALID_PERCENT: lambda path: assets.write_cog(path, size=256, valid_percent=False),
    ids.DAT_OVERVIEWS: lambda path: assets.write_cog(
        path, size=400, blocksize=256, overviews=False
    ),
    ids.DAT_TILE_SIZE: assets.write_tiled_tiff,
    ids.DAT_SCENE_MASK: lambda path: assets.write_cog(path, size=256, count=3),
}


def _geoparquet_breaker(settings: dict[str, Any]) -> Breaker:
    return lambda root: _rewrite(
        _vector(root), lambda path: assets.write_geoparquet(path, **settings)
    )


def _cog_breaker(write: Any) -> Breaker:
    return lambda root: _rewrite(_raster_item(root), write)


for _check_id, _settings in _GEOPARQUET_REWRITES.items():
    breaks(_check_id, at(_vector, "/assets/data"))(_geoparquet_breaker(_settings))
for _check_id, _write in _COG_REWRITES.items():
    _pointer = "/assets/data/type" if _check_id == ids.DAT_COG else "/assets/data"
    breaks(_check_id, at(_raster_item, _pointer))(_cog_breaker(_write))


def write_native_crs_geoparquet(path: Path, crs: str) -> None:
    """A native-geometry Parquet file whose GEOMETRY logical type names ``crs``.

    pyarrow drops an authority-code crs on write but keeps an ``srid:`` one.
    """

    class _Wkb(pa.ExtensionType):
        def __init__(self) -> None:
            super().__init__(pa.binary(), "geoarrow.wkb")

        def __arrow_ext_serialize__(self) -> bytes:
            return f'{{"crs": "{crs}"}}'.encode()

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type: pa.DataType, serialized: bytes) -> _Wkb:
            return cls()

    points = assets.ordered_points()
    wkb = pa.array([struct.pack("<BIdd", 1, 1, x, y) for x, y in points], type=pa.binary())
    geometry = pa.ExtensionArray.from_storage(_Wkb(), wkb)
    pq.write_table(
        pa.table({"geometry": geometry, "value": list(range(len(points)))}), path, row_group_size=2
    )


# --- Zarr breakers --------------------------------------------------------------

#: Each check and the fixture store that breaks it (see tests/unit/test_data_zarr.py).
_BROKEN_STORES = {
    ids.ZAR_STORE_VERSION: "zarr-v2",
    ids.ZAR_CONVENTIONS: "no-conventions",
    ids.ZAR_TRANSFORM: "no-transform",
    ids.ZAR_AXIS_ORDER: "axis-order",
    ids.ZAR_ROW_MAJOR: "transposed",
    ids.ZAR_CRS: "no-crs",
    ids.ZAR_PYRAMID: "no-pyramid",
    ids.ZAR_LAYOUT_FIELDS: "layout-fields",
    ids.ZAR_LEVEL_STEP: "step-three",
    ids.ZAR_READ_AMPLIFICATION: "time-chunked",
    ids.ZAR_NONSPATIAL_CHUNK: "time-chunked-four",
    ids.ZAR_CHUNK_SIZE: "small-chunks",
    ids.ZAR_SHARD_SPAN: "wide-shard",
    ids.ZAR_CODECS: "unsupported-codec",
    ids.ZAR_VARIABLES: "two-variables",
}

#: Asset edits that break a check against the store the base already has.
_ZARR_ASSET_EDITS: dict[str, dict[str, Any]] = {
    ids.ZAR_ASSET: {"type": "application/vnd.zarr"},
    ids.ZAR_DISPLAY_RANGE: {"bands": [{"name": "temp", "nodata": -9999}]},
    ids.ZAR_NODATA: {"bands": [{"name": "temp", "statistics": {"minimum": 0, "maximum": 1}}]},
    ids.ZAR_VARIABLES: {"bands": [{"name": "temp"}, {"name": "prec"}]},
    ids.ZAR_SHAPE: {"proj:shape": [300, 200]},
}


#: The Zarr checks that do not report once on the asset. A Zarr v2 store has no array rashid reads.
_ZARR_SITES: dict[str, Where] = {
    ids.ZAR_STORE_VERSION: at(_zarr, "/assets/data", "/assets/data"),
    ids.ZAR_ASSET: at(_zarr, "/assets/data/type"),
    ids.ZAR_SHAPE: at(_zarr, "/assets/data/proj:shape"),
}


def _zarr_breaker(check_id: str) -> Breaker:
    def breaker(root: Path) -> ValidationOptions:
        directory = collection_of(root, "zarr")
        if check_id in _BROKEN_STORES:
            shutil.rmtree(directory / "data.zarr")
            shutil.copytree(STORES / _BROKEN_STORES[check_id], directory / "data.zarr")
        _edit_asset(directory / "collection.json", "data", **_ZARR_ASSET_EDITS.get(check_id, {}))
        return _LEAN

    return breaker


for _check_id in {**_BROKEN_STORES, **_ZARR_ASSET_EDITS}:
    _where = _ZARR_SITES.get(_check_id, at(_zarr, "/assets/data"))
    breaks(_check_id, _where)(_zarr_breaker(_check_id))


# --- live breakers --------------------------------------------------------------

#: Host misbehaviors as TreeProber flags, with the collection kinds each needs:
#: the range and preflight checks probe a partial-read file, which a GeoParquet is.
_HOST_FAULTS: dict[str, tuple[dict[str, Any], tuple[str, ...]]] = {
    ids.LIV_UNAVAILABLE: ({"down": True}, ()),
    ids.LIV_RANGE: ({"ranges": False}, ("vector",)),
    ids.LIV_CORS_ORIGIN: ({"origin": False}, ()),
    ids.LIV_CORS_EXPOSE: ({"expose": False}, ("vector",)),
    ids.LIV_CORS_PREFLIGHT: ({"preflight_headers": "If-Match"}, ("vector",)),
    ids.LIV_RANGE_CLIENTS: ({"client_requests": False}, ("vector",)),
    ids.LIV_MEDIA_TYPE: ({"served_type": "application/octet-stream"}, ()),
    ids.LIV_HTTP_VERSION: ({"version": 10}, ()),
    ids.LIV_OFF_HTTPS: ({"redirect_http": True}, ()),
    ids.ZAR_CORS: ({"store_cors": False}, ("zarr",)),
}


def _host_breaker(flags: dict[str, Any], kinds: tuple[str, ...]) -> Breaker:
    def breaker(root: Path) -> ValidationOptions:
        for kind in kinds:
            collection_of(root, kind)
        return live_options(TreeProber(root, **flags))

    return breaker


for _check_id, (_flags, _kinds) in _HOST_FAULTS.items():
    breaks(_check_id, None)(_host_breaker(_flags, _kinds))


@breaks(ids.LIV_HEAD_LENGTH, at(_vector, "/assets/data"))
def _stale_size(root: Path) -> ValidationOptions:
    _wrong_size(root)
    return live_options(TreeProber(root))


@breaks(ids.LIV_NOT_SERVED, at(_vector, "/assets/data/href"))
def _missing_asset(root: Path) -> ValidationOptions:
    (_vector(root).parent / "data.parquet").unlink()
    return live_options(TreeProber(root))


@breaks(ids.LIV_LINK_TARGET, at_last_link(root_catalog, "describedby", "href"))
def _missing_link_target(root: Path) -> ValidationOptions:
    (root / "README.md").unlink()
    return live_options(TreeProber(root))


@breaks(ids.LIV_SELF_BASE, at_last_link(root_catalog, "self", "href"))
def _self_link_elsewhere(root: Path) -> ValidationOptions:
    def move(document: dict[str, Any]) -> None:
        (link,) = (link for link in document["links"] if link["rel"] == "self")
        link["href"] = "https://elsewhere.example.org/catalog.json"

    mutate_json(root / "catalog.json", move)
    return live_options(TreeProber(root))
