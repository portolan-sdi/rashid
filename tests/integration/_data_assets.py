"""Generators for real GeoParquet and COG asset bytes used by the data-pass tests.

Not collected by pytest; import it only after ``importorskip`` of the geospatial stack.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from pyproj import CRS
from rasterio.enums import ColorInterp
from rasterio.transform import from_bounds

BBOX = [4.0, 50.0, 6.0, 52.0]


def multihash(payload: bytes) -> str:
    return "1220" + hashlib.sha256(payload).hexdigest()


def ordered_points(n: int = 6) -> list[tuple[float, float]]:
    """Points on the bbox diagonal, ascending — nearby rows stay nearby."""
    minx, miny, maxx, maxy = BBOX
    return [
        (minx + (maxx - minx) * i / (n - 1), miny + (maxy - miny) * i / (n - 1)) for i in range(n)
    ]


def interleaved_points(n: int = 16) -> list[tuple[float, float]]:
    """Each consecutive pair spans the whole extent, so no row group can be skipped.

    Sixteen points at ``row_group_size`` 2 give eight row groups, PORTO-FMT-006's judging floor.
    """
    minx, miny, maxx, maxy = BBOX
    return [(minx, miny) if i % 2 == 0 else (maxx, maxy) for i in range(n)]


def scattered_points(n: int, seed: int = 0) -> list[tuple[float, float]]:
    """Globally scattered points in insertion order, never spatially sorted.

    Deterministic per ``n`` and ``seed``: the order a plain stac-geoparquet writer emits.
    """
    rng = np.random.default_rng(seed)
    xs = rng.uniform(-180.0, 180.0, n).tolist()
    ys = rng.uniform(-85.0, 85.0, n).tolist()
    return list(zip(xs, ys, strict=True))


def local_points(n: int, seed: int = 0) -> list[tuple[float, float]]:
    """Points scattered inside one city-sized box."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(4.85, 4.95, n).tolist()
    ys = rng.uniform(52.30, 52.40, n).tolist()
    return list(zip(xs, ys, strict=True))


_HILBERT_ORDER = 16
_HILBERT_SIDE = 1 << _HILBERT_ORDER


def hilbert_sorted(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The same points in Hilbert order, a space-filling-curve sort.

    Not Z-order: Morton boxes cover ~35% of the extent at five row groups (Hilbert 27%) and fail.
    """

    def key(point: tuple[float, float]) -> int:
        x = min(_HILBERT_SIDE - 1, int((point[0] + 180.0) / 360.0 * _HILBERT_SIDE))
        y = min(_HILBERT_SIDE - 1, int((point[1] + 90.0) / 180.0 * _HILBERT_SIDE))
        d = 0
        s = _HILBERT_SIDE >> 1
        while s > 0:
            rx = 1 if (x & s) > 0 else 0
            ry = 1 if (y & s) > 0 else 0
            d += s * s * ((3 * rx) ^ ry)
            if ry == 0:
                if rx == 1:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            s >>= 1
        return d

    return sorted(points, key=key)


def write_geoparquet(  # noqa: PLR0913 - keyword-only fixture settings vary independent file properties
    path: Path,
    *,
    points: list[tuple[float, float]] | None = None,
    covering: bool = True,
    row_group_size: int = 2,
    geo: bool = True,
    version: str = "1.1.0",
    epsg: int = 4326,
    columns: Mapping[str, object] | None = None,
    bboxes: list[tuple[float, float, float, float]] | None = None,
    null_rows: set[int] | None = None,
    nan_rows: set[int] | None = None,
    geo_column: Mapping[str, object] | None = None,
    compression: Any = "snappy",  # one codec, or one for each column
) -> None:
    """A GeoParquet file of WKB points; ``bboxes`` and ``geo_column`` override its boxes and metadata.

    ``null_rows`` get a null geometry and box; ``nan_rows`` an empty point and a NaN box.
    """
    pts = points if points is not None else ordered_points()
    boxes = bboxes if bboxes is not None else [(x, y, x, y) for x, y in pts]
    nulls = null_rows or set()
    nans = nan_rows or set()
    pts = [(math.nan, math.nan) if i in nans else point for i, point in enumerate(pts)]
    boxes = [(math.nan,) * 4 if i in nans else box for i, box in enumerate(boxes)]
    empty = nulls | nans
    placed = [box for i, box in enumerate(boxes) if i not in empty] or boxes
    wkb = [None if i in nulls else struct.pack("<BIdd", 1, 1, x, y) for i, (x, y) in enumerate(pts)]
    cols: dict[str, object] = {
        "geometry": pa.array(wkb, type=pa.binary()),
        "value": list(range(len(pts))),
    }
    if columns:
        cols.update(columns)
    meta: dict[str, object] = {
        "version": version,
        "primary_column": "geometry",
        "columns": {
            "geometry": {
                "encoding": "WKB",
                "geometry_types": ["Point"],
                "crs": json.loads(CRS.from_epsg(epsg).to_json()),
                "bbox": [f(box[i] for box in placed) for i, f in enumerate((min, min, max, max))],
            }
        },
    }
    if covering:
        cols["bbox"] = pa.StructArray.from_arrays(
            [
                pa.array(
                    [None if r in nulls else box[i] for r, box in enumerate(boxes)],
                    pa.float64(),
                )
                for i in range(4)
            ],
            names=["xmin", "ymin", "xmax", "ymax"],
        )
        meta["columns"]["geometry"]["covering"] = {  # type: ignore[index]
            "bbox": {
                "xmin": ["bbox", "xmin"],
                "ymin": ["bbox", "ymin"],
                "xmax": ["bbox", "xmax"],
                "ymax": ["bbox", "ymax"],
            }
        }
    meta["columns"]["geometry"].update(geo_column or {})  # type: ignore[index]
    table = pa.table(cols)
    if geo:
        table = table.replace_schema_metadata({b"geo": json.dumps(meta).encode()})
    pq.write_table(table, path, row_group_size=row_group_size, compression=compression)


def edit_geo(path: Path, edit: Callable[[dict[str, Any]], object]) -> None:
    """Rewrite a file of :func:`write_geoparquet` with its ``geo`` metadata changed in place."""
    table = pq.read_table(path)
    assert table.schema.metadata is not None
    geo = json.loads(table.schema.metadata[b"geo"])
    edit(geo)
    table = table.replace_schema_metadata({b"geo": json.dumps(geo).encode()})
    pq.write_table(table, path, row_group_size=2)


def repeat_geo(path: Path, *values: bytes) -> None:
    """Rewrite a file with more ``geo`` keys behind the first one, which pyarrow cannot write."""
    table = pq.read_table(path)
    others = {f"ge{index}".encode(): value for index, value in enumerate(values)}
    metadata = {**(table.schema.metadata or {}), **others}
    pq.write_table(table.replace_schema_metadata(metadata), path, row_group_size=2)
    data = path.read_bytes()
    for name in others:
        assert data.count(b"\x03" + name) == 1
        data = data.replace(b"\x03" + name, b"\x03geo")
    path.write_bytes(data)


def drop_geo_fields(path: Path, *fields: str) -> None:
    """Remove ``fields`` from the geometry column entry of the ``geo`` metadata."""
    edit_geo(path, lambda geo: [geo["columns"]["geometry"].pop(field) for field in fields])


def convert_covering(path: Path, convert: Callable[[float], object]) -> None:
    """Rewrite the covering column of a file of :func:`write_geoparquet` with other values."""
    table = pq.read_table(path)
    rows = table.column("bbox").to_pylist()
    values = pa.array([{side: convert(value) for side, value in row.items()} for row in rows])
    index = table.schema.get_field_index("bbox")
    metadata = table.schema.metadata
    table = table.set_column(index, "bbox", values).replace_schema_metadata(metadata)
    pq.write_table(table, path, row_group_size=2)


def write_native_geo_key(path: Path, *, bbox: list[float], bare: str = "") -> None:
    """A GeoParquet 2.0 file with native statistics and a covering column that has none.

    ``bare`` names a second native geometry column, which also has none.
    """
    write_geoparquet(path, version="2.0.0", geo_column={"bbox": bbox})
    table = pq.read_table(path)
    wkb = pa.chunked_array(table.column("geometry")).combine_chunks()
    geometry = pa.ExtensionArray.from_storage(_wkb_geometry_type(), wkb)
    native = table.set_column(0, "geometry", geometry).replace_schema_metadata(
        table.schema.metadata
    )
    if bare:
        native = native.append_column(bare, geometry)
    pq.write_table(native, path, row_group_size=2, write_statistics=["geometry", "value"])


class _WkbGeometryType(pa.ExtensionType):
    """A minimal ``geoarrow.wkb`` extension type, written as native ``GEOMETRY`` with statistics.

    pyarrow 25 drops the extension crs on write, so these files have none; fakes drive CRS cases.
    """

    def __init__(self) -> None:
        super().__init__(pa.binary(), "geoarrow.wkb")

    def __arrow_ext_serialize__(self) -> bytes:
        return b"{}"

    @classmethod
    def __arrow_ext_deserialize__(
        cls, storage_type: pa.DataType, serialized: bytes
    ) -> _WkbGeometryType:
        del storage_type, serialized  # pyarrow's hook signature; nothing varies
        return cls()


def _wkb_geometry_type() -> _WkbGeometryType:
    # One process runs many tests; the name registers once.
    with contextlib.suppress(pa.ArrowKeyError):
        pa.register_extension_type(_WkbGeometryType())
    return _WkbGeometryType()


def write_native_geoparquet(
    path: Path,
    *,
    points: list[tuple[float, float]] | None = None,
    row_group_size: int = 2,
    columns: Mapping[str, object] | None = None,
) -> None:
    """A Parquet file whose geometry is the native ``GEOMETRY`` logical type.

    No ``geo`` key: the file DuckDB writes with ``GEOPARQUET_VERSION 'NONE'`` and Iceberg publishes.
    """
    pts = points if points is not None else ordered_points()
    wkb = [struct.pack("<BIdd", 1, 1, x, y) for x, y in pts]
    geometry = pa.ExtensionArray.from_storage(_wkb_geometry_type(), pa.array(wkb, type=pa.binary()))
    cols: dict[str, object] = {"geometry": geometry, "value": list(range(len(pts)))}
    if columns:
        cols.update(columns)
    pq.write_table(pa.table(cols), path, row_group_size=row_group_size)


def write_item_mirror(  # noqa: PLR0913 - keyword-only fixture settings vary independent file properties
    path: Path,
    ids: list[str] | None,
    *,
    covering: bool = True,
    row_group_size: int = 2,
    ordered: bool = True,
    points: list[tuple[float, float]] | None = None,
    datetimes: list[str] | None = None,
    bboxes: list[tuple[float, float, float, float]] | None = None,
    layout: dict[str, pa.Array | None] | None = None,
) -> None:
    """A stac-geoparquet item mirror, one row per item, conformant by default (PORTO-FMT-043).

    ``ordered``/``covering`` False break PTL-DAT-006 and PTL-DAT-007; ``layout`` replaces columns, or drops them.
    """
    count = len(ids) if ids else 1
    source = ordered_points(max(count, 2)) if ordered else interleaved_points()
    pts = points if points is not None else source[:count]
    columns: dict[str, object] = {}
    if ids is not None:
        columns["id"] = pa.array(ids, type=pa.string())
    columns["stac_extensions"] = pa.array([[]] * count, type=pa.list_(pa.string()))
    columns["links"] = pa.array([[{"rel": "self", "href": "./item.json"}]] * count)
    columns["assets"] = pa.array([{"data": {"href": "./scene.tif"}}] * count)
    if datetimes is not None:
        # stac-geoparquet stores the instant, not the string: cast so the
        # column carries a real timestamp with its zone.
        columns["datetime"] = pa.array(datetimes, type=pa.string()).cast(
            pa.timestamp("us", tz="UTC")
        )
    for name, column in (layout or {}).items():
        columns.pop(name, None)
        if column is not None:
            columns[name] = column
    write_geoparquet(
        path,
        points=pts,
        covering=covering,
        row_group_size=row_group_size,
        columns=columns or None,
        bboxes=bboxes,
    )


def band_statistics(band: Any) -> dict[str, str]:
    """The GDAL statistics tags of a band."""
    return {
        "STATISTICS_MINIMUM": str(float(band.min())),
        "STATISTICS_MAXIMUM": str(float(band.max())),
        "STATISTICS_MEAN": str(float(band.mean())),
        "STATISTICS_STDDEV": str(float(band.std())),
    }


def write_cog(  # noqa: PLR0913 - keyword-only fixture settings vary independent file properties
    path: Path,
    *,
    stats: bool = True,
    valid_percent: bool = True,
    nodata: float | None = None,
    overviews: bool = True,
    size: int = 1024,
    blocksize: int | None = None,
    count: int = 1,
    dtype: str = "uint8",
    alpha: bool = False,
    mask: bool = False,
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
    west: float = BBOX[0],
    crs: str | None = "EPSG:4326",
    tags: dict[str, str] | None = None,
) -> None:
    """A valid COG; by default it has internal overviews and statistics on band 1 only.

    ``overviews=False`` sets ``OVERVIEWS=NONE``, which cog_validate still passes with a warning.
    """
    band = (np.arange(size * size, dtype="uint8") % 251).reshape(1, size, size)
    arr = np.repeat(band, count, axis=0).astype(dtype)
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            path,
            "w",
            driver="COG",
            height=size,
            width=size,
            count=count,
            dtype=dtype,
            crs=crs,
            transform=from_bounds(west, BBOX[1], west + 2, BBOX[3], size, size),
            compress="deflate",
            blocksize=blocksize if blocksize is not None else min(512, size),
            nodata=nodata,
            overviews="AUTO" if overviews else "NONE",
        ) as dst,
    ):
        dst.write(arr)
        if alpha:
            dst.colorinterp = [*dst.colorinterp[:-1], ColorInterp.alpha]
        if mask:
            dst.write_mask(np.full((size, size), 255, dtype="uint8"))
        if colormap is not None:
            dst.write_colormap(1, colormap)
        if stats:
            computed = band_statistics(arr[0])
            if valid_percent:
                computed["STATISTICS_VALID_PERCENT"] = "100"
            dst.update_tags(1, **{**computed, **(tags or {})})


def write_tiled_tiff(path: Path, *, size: int = 1024, blockx: int = 512, blocky: int = 256) -> None:
    """A tiled GeoTIFF with (by default, non-square) internal tiles.

    Plain GTiff driver, since the COG driver writes only square tiles.
    """
    arr = (np.arange(size * size, dtype="uint8") % 251).reshape(1, size, size)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_bounds(*BBOX, size, size),
        tiled=True,
        blockxsize=blockx,
        blockysize=blocky,
    ) as dst:
        dst.write(arr)


def write_pmtiles(path: Path, *, bbox: list[float] | None = None, tile: bytes = b"tile") -> None:
    """A whole PMTiles v3 archive with one tile, and no compression of any part."""
    # One entry: the number of entries, then tile 0, run length 1, the length, and the offset + 1.
    directory = bytes([1, 0, 1, len(tile), 1])
    metadata = b"{}"
    starts = [127, 127 + len(directory), 0, 127 + len(directory) + len(metadata)]
    lengths = [len(directory), len(metadata), 0, len(tile)]
    sections = [number for pair in zip(starts, lengths, strict=True) for number in pair]
    header = struct.pack("<7sB8Q3Q", b"PMTiles", 3, *sections, 1, 1, 1)
    header += bytes([1, 1, 1, 0, 0, 0])  # clustered, no compression twice, any tile type, zooms
    west, south, east, north = (round(side * 1e7) for side in bbox or BBOX)
    header += struct.pack("<4iB2i", west, south, east, north, 0, west, south)
    path.write_bytes(header + directory + metadata + tile)


def write_plain_tiff(path: Path, *, size: int = 1024) -> None:
    """A striped GeoTIFF above 512px — a real TIFF that is not a COG."""
    arr = (np.arange(size * size, dtype="uint8") % 251).reshape(1, size, size)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_bounds(*BBOX, size, size),
    ) as dst:
        dst.write(arr)
