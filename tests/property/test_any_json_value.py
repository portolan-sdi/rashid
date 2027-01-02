"""A document can hold any JSON value in a field, and validation never raises on it."""

from __future__ import annotations

import contextlib
import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from tests.conftest import (
    CatalogBuilder,
    default_asset,
    mirror_providers,
    mutate_json,
    resolve_pointer,
)
from tests.property.permitted import (
    contacts,
    mirror_links,
    partition_fields,
    pmtiles_asset_and_link,
)
from tests.unit.test_live import FakeProber
from tests.unit.test_remote import DirFetcher

pytestmark = pytest.mark.integration

# JSON can escape a lone surrogate, so the text strategy includes them.
_JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.text(st.characters(exclude_categories=()), max_size=4),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=2), inner, max_size=2)
    ),
    max_leaves=4,
)
#: Numbers that JSON can spell and no float can hold.
_HUGE = st.sampled_from([10**400, -(10**400)])
_FILES = st.sampled_from(
    ["catalog.json", "roads/collection.json", "roads/roads-2024/roads-2024.json"]
)


def _write(directory: str) -> Path:
    catalog = CatalogBuilder(Path(directory) / "catalog")
    catalog.collection("roads").item("roads-2024")
    return catalog.write()


#: Every relation that a rule, the crawl, or the live pass reads.
_RELS = (
    *("root", "parent", "child", "item", "collection", "self", "alternate", "icon", "pmtiles"),
    *("agents", "describedby", "license", "via", "canonical"),
    *("latest-version", "predecessor-version", "successor-version", "version-history"),
)
_LINK = {
    "rel": "",
    "href": "./catalog.json",
    "type": "application/json",
    "title": "Title",
    "hreflang": "en",
    "pmtiles:layers": ["data"],
}


@settings(max_examples=100)
@given(file=_FILES, field=st.sampled_from(sorted(_LINK)), value=_JSON | _HUGE)
@example(file="catalog.json", field="href", value="./\ud800.json")
@example(file="catalog.json", field="href", value="?\ud800")
def test_any_value_in_a_link_field_is_validated(file: str, field: str, value: Any) -> None:
    """One link for each relation carries the value, so one example reaches every reader of a link."""
    links = [{**_LINK, "rel": rel, field: value} for rel in _RELS]
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp)
        mutate_json(root / file, lambda data: data["links"].extend(links))
        validate(root)
        fetcher = DirFetcher(root)
        by_url = ValidationOptions(fetcher=fetcher, live_prober=FakeProber(), data=False)
        validate(f"{fetcher.base}catalog.json", options=by_url)


@settings(max_examples=100)
@given(
    at_item=st.booleans(),
    size=st.sampled_from([4, 6]),
    slot=st.none() | st.integers(0, 5),
    value=_JSON | _HUGE,
)
def test_any_bbox_value_is_validated(
    at_item: bool, size: int, slot: int | None, value: Any
) -> None:
    """The value replaces one number, or the whole bbox when ``slot`` is None."""
    box: Any = [4.0, 50.0, 6.0, 52.0] if size == 4 else [4.0, 50.0, 0.0, 6.0, 52.0, 9.0]
    if slot is None:
        box = value
    else:
        box[slot % size] = value

    def mutate(data: dict[str, Any]) -> None:
        if at_item:
            data["bbox"] = box
        else:
            data["extent"]["spatial"]["bbox"] = [box]

    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp)
        name = "roads-2024/roads-2024.json" if at_item else "collection.json"
        mutate_json(root / "roads" / name, mutate)
        validate(root)


_COG = "image/tiff; application=geotiff; profile=cloud-optimized"
_URI = "https://stac-extensions.github.io/{}/schema.json"
_EXTENSIONS = ["projection/v2.0.0", "classification/v2.0.0", "table/v1.2.0", "raster/v2.0.0"]


def _enrich(data: dict[str, Any]) -> None:
    """Give a collection or an item a value in each field that a rule reads."""
    band = {
        "name": "b",
        "nodata": 0,
        "data_type": "uint8",
        "statistics": {"minimum": 0, "maximum": 1, "mean": 0.5, "stddev": 0.5},
        "classification:classes": [{"value": 1, "name": "a", "title": "A", "color_hint": "FF0000"}],
    }
    raster = {
        **default_asset(),
        "href": "./scene.tif",
        "type": _COG,
        "roles": ["data", "visual", "overview"],
        "alternate": {"s3": {"href": "s3://b/scene.tif", "title": "S3"}},
        "proj:code": "EPSG:4326",
        "proj:shape": [1, 2],
        "bands": [band],
        "raster:bands": [band],
    }
    style = {"href": "./s.json", "type": "application/vnd.mapbox.style+json", "roles": ["style"]}
    zarr = {"href": "./z.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    columns = [{"name": "geometry", "type": "binary", "description": "Shape."}]
    data["stac_extensions"] = [
        *data.get("stac_extensions", []),
        *(_URI.format(name) for name in _EXTENSIONS),
    ]
    data["assets"] |= {"scene": raster, "style": style, "zarr": zarr}
    data["assets"]["data"]["table:columns"] = columns
    data["links"] += [
        {"rel": "icon", "href": "./logo.png", "type": "image/png", "title": "Logo"},
        {"rel": "license", "href": "https://example.org/license", "type": "text/html"},
        {"rel": "successor-version", "href": "./next.json", "type": "application/json"},
    ]
    own = data if data["type"] == "Collection" else data["properties"]
    own |= {"version": "1", "deprecated": True, "bands": [band], "table:columns": columns}
    own |= {"statistics": band["statistics"], "proj:code": "EPSG:4326"}
    if data["type"] == "Feature":
        own |= {"title": "Scene", "classification:classes": band["classification:classes"]}
        own |= {"start_datetime": "2024-01-01T00:00:00Z", "end_datetime": "2024-02-01T00:00:00Z"}
    else:
        pmtiles_asset_and_link(data)
        partition_fields(data)
        contacts(data)
        mirror_links(data)
        data |= {
            "providers": mirror_providers(),
            "license": "other",
            "updated": "2026-07-01T12:00:00Z",
            "keywords": ["roads"],
            "item_assets": {"scene": {key: raster[key] for key in ("type", "roles", "bands")}},
            "summaries": {"bands": [band], "statistics": {"minimum": 0, "maximum": 1}},
        }


def _rich_documents() -> dict[str, dict[str, Any]]:
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp)
        for path in root.glob("roads/**/*.json"):
            mutate_json(path, _enrich)
        return {
            path.relative_to(root).as_posix(): json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(root.rglob("*.json"))
        }


_RICH = _rich_documents()


_Place = tuple[str | int, ...]
_Fault = tuple[tuple[str, _Place], Any]


def _places(value: Any) -> Iterator[_Place]:
    """The path of each value inside a JSON value."""
    entries = enumerate(value) if isinstance(value, list) else ()
    for key, member in value.items() if isinstance(value, dict) else entries:
        yield (key,)
        yield from ((key, *below) for below in _places(member))


_ALL = [(name, place) for name, document in _RICH.items() for place in _places(document)]
#: Half of the faults are on a whole field or a whole entry, which a nested place seldom is.
_FAULTS = st.tuples(
    st.sampled_from(_ALL)
    | st.sampled_from([(name, place) for name, place in _ALL if len(place) < 3]),
    _JSON | _HUGE,
)


def _with_faults(faults: list[_Fault]) -> dict[str, Any]:
    """The documents with each value in its place, unless another one took the place away."""
    documents = json.loads(json.dumps(_RICH))
    for (name, place), value in faults:
        holder = documents[name]
        with contextlib.suppress(LookupError, TypeError):
            for step in place[:-1]:
                holder = holder[step]
            holder[place[-1]] = value
    return dict(documents)


@settings(max_examples=100)
@given(
    faults=st.lists(_FAULTS, min_size=10, max_size=40),
    typed=st.integers(0, 9).map(bool),
    schema=st.booleans(),
)
def test_any_values_in_any_fields_give_a_usable_report(
    faults: list[_Fault], typed: bool, schema: bool
) -> None:
    """The report is valid JSON, and each pointer names a value, or a member its parent lacks."""
    documents = _with_faults(faults)
    if typed:  # No rule reads an object of another type, so most examples keep the types.
        for name, document in documents.items():
            document["type"] = _RICH[name]["type"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "catalog"
        for path, document in documents.items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(json.dumps(document), encoding="utf-8")
        report = validate(root, options=ValidationOptions(schema=schema, data=False))
    json.dumps(report.to_dict(), allow_nan=False)
    for finding in report.findings:
        if finding.json_pointer:
            parent, _, member = finding.json_pointer.rpartition("/")
            holder = resolve_pointer(documents[finding.path], parent)
            if not isinstance(holder, dict):
                resolve_pointer(holder, f"/{member}")
