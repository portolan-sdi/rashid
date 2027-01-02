"""PTL-MIR-004 names every column that departs from the stac-geoparquet layout, and no other.

The permitted types are the ones that stac-geoparquet, rustac, GeoArrow, and DuckDB write.
"""

from __future__ import annotations

from functools import reduce
from pathlib import Path, PurePosixPath
from typing import Any
from unittest import mock

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Kind, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.mirror_layout import check_mirror_layout
from rashid_core.ids import MIR_LAYOUT
from rashid_core.model import Severity

Layout = dict[str, pa.DataType]

_ITEM: dict[str, Any] = {
    "id": "scene",
    "stac_extensions": ["https://stac-extensions.github.io/projection/v2.0.0/schema.json"],
    "geometry": {"type": "Point", "coordinates": [4.0, 50.0]},
    "bbox": [4.0, 50.0, 4.0, 50.0],
    "links": [{"rel": "self", "href": "./scene.json"}],
    "assets": {"data": {"href": "./scene.tif"}},
    "properties": dict.fromkeys(
        ("datetime", "start_datetime", "end_datetime"), "2024-01-01T00:00:00Z"
    ),
}
_DATETIMES = ("datetime", "start_datetime", "end_datetime")

_TEXT = st.sampled_from(
    [pa.string(), pa.large_string(), pa.string_view(), pa.dictionary(pa.int32(), pa.string())]
)
_NUMBER = st.sampled_from([pa.float64(), pa.float32(), pa.int64()])


def _lists(element: st.SearchStrategy[pa.DataType]) -> st.SearchStrategy[pa.DataType]:
    makers = st.sampled_from([pa.list_, pa.large_list, pa.list_view, pa.large_list_view])
    return st.builds(lambda make, kind: make(kind), makers, element)


def _structs(*names: str, of: st.SearchStrategy[pa.DataType]) -> st.SearchStrategy[pa.DataType]:
    return st.fixed_dictionaries(dict.fromkeys(names, of)).map(lambda d: pa.struct(d.items()))


def _with_title(struct: pa.DataType) -> pa.DataType:
    fields = [struct.field(index) for index in range(struct.num_fields)]
    return pa.struct([*fields, pa.field("title", pa.string())])


#: Each GeoArrow geometry nests its points in zero to three lists. A point is a struct of its
#: dimensions (separated), or a list of two to four numbers (interleaved).
_GEOARROW = st.builds(
    lambda point, depth: reduce(lambda kind, _: pa.list_(kind), range(depth), point),
    st.sampled_from(["xy", "xyz", "xym", "xyzm"]).flatmap(
        lambda names: st.sampled_from(
            [
                pa.struct([(name, pa.float64()) for name in names]),
                pa.list_(pa.float64(), len(names)),
            ]
        )
    ),
    st.integers(0, 3),
)
_ASSET = _structs("href", of=_TEXT)
_PERMITTED: dict[str, st.SearchStrategy[pa.DataType]] = {
    "id": _TEXT,
    "stac_extensions": _lists(_TEXT | st.just(pa.null())),
    "geometry": st.sampled_from(
        [
            pa.binary(),
            pa.large_binary(),
            pa.binary_view(),
        ]
    )
    | _GEOARROW,
    "bbox": _structs("xmin", "ymin", "xmax", "ymax", of=_NUMBER)
    | _structs("xmin", "ymin", "zmin", "xmax", "ymax", "zmax", of=_NUMBER),
    "links": _lists(_structs("href", "rel", of=_TEXT).map(_with_title) | st.just(pa.null())),
    "assets": st.dictionaries(
        st.text("abcxyz-_09", min_size=1, max_size=8), _ASSET | _ASSET.map(_with_title), min_size=1
    ).map(lambda assets: pa.struct(assets.items())),
}
_TIMES = st.sampled_from([pa.timestamp("us", tz="UTC"), pa.timestamp("ns")])
_LAYOUTS = st.fixed_dictionaries(
    _PERMITTED, optional=dict.fromkeys(_DATETIMES, _TIMES) | {"type": _TEXT}
)

_FLAT = pa.struct({"href": pa.string()})
#: Types that no reader of the column accepts.
_WRONG: dict[str, list[pa.DataType]] = {
    "id": [pa.int64(), pa.binary(), pa.list_(pa.string())],
    "stac_extensions": [pa.string(), pa.list_(pa.int64()), pa.struct({"a": pa.string()})],
    "geometry": [
        pa.string(),
        pa.float64(),
        pa.bool_(),
        pa.list_(pa.string()),
        pa.struct({"type": pa.string(), "coordinates": pa.list_(pa.float64())}),
        pa.struct({"x": pa.string(), "y": pa.string()}),
        pa.list_(pa.struct({"x": pa.float64()})),
    ],
    "bbox": [
        pa.list_(pa.float64()),
        pa.list_(pa.float64(), 4),
        pa.string(),
        pa.struct({"xmin": pa.float64(), "ymin": pa.float64(), "xmax": pa.float64()}),
        pa.struct({name: pa.string() for name in ("xmin", "ymin", "xmax", "ymax")}),
    ],
    "links": [
        pa.string(),
        pa.list_(pa.string()),
        pa.list_(_FLAT),
        pa.list_(pa.struct({"href": pa.int64(), "rel": pa.string()})),
    ],
    "assets": [
        pa.string(),
        pa.map_(pa.string(), _FLAT),
        pa.struct({"B02": pa.string()}),
        pa.struct({"data": _FLAT, "B02": pa.struct({"title": pa.string()})}),
    ],
    **{name: [pa.string(), pa.int64(), pa.float64(), pa.date32()] for name in _DATETIMES},
}


def _check(
    layout: Layout, items: list[dict[str, Any]] | None = None, kind: Kind = "collection"
) -> list[DataDefect]:
    """The findings for a mirror with these columns, of a collection with these items."""
    path = PurePosixPath("scenes/collection.json")
    collection = Node(path, Path(path), kind, "scenes", {})
    nodes = [
        Node(PurePosixPath(f"scenes/{n}.json"), Path(f"{n}.json"), "item", str(n), data)
        for n, data in enumerate([_ITEM] if items is None else items)
    ]
    graph = mock.Mock(spec=CatalogGraph)
    graph.items_of.return_value = nodes
    files = mock.Mock(spec=AssetFiles)
    files.parquet.return_value = mock.Mock(schema_arrow=pa.schema(list(layout.items())))
    return check_mirror_layout(collection, "items", files, graph)


@given(_LAYOUTS)
def test_a_permitted_layout_is_clean(layout: Layout) -> None:
    assert _check(layout) == []


@given(_LAYOUTS, st.data())
def test_exactly_the_departing_columns_are_named(layout: Layout, data: st.DataObject) -> None:
    dropped = data.draw(st.sets(st.sampled_from(sorted(_PERMITTED))))
    left = sorted(set(layout) - dropped - {"type"})
    mistyped = data.draw(st.sets(st.sampled_from(left)) if left else st.just(set()))
    for name in dropped:
        del layout[name]
    for name in mistyped:
        layout[name] = data.draw(st.sampled_from([*_WRONG[name], pa.null()]))
    defects = _check(layout)
    if not dropped | mistyped:
        assert defects == []
        return
    [defect] = defects
    assert (defect.rule_id, defect.severity) == (MIR_LAYOUT, Severity.WARNING)
    faults = defect.message.split(": ", 1)[1].split("; ")
    assert {fault.split("'")[1] for fault in faults if fault.startswith("it has no")} == dropped
    assert {fault.split("'")[1] for fault in faults if fault.startswith("'")} == mistyped
    assert len(faults) == len(dropped | mistyped)


@given(_LAYOUTS, st.sets(st.sampled_from(["stac_extensions", "links", "assets", "bbox"])))
@example(
    {"id": pa.string(), "geometry": pa.binary()},
    {"stac_extensions", "links", "assets", "bbox"},
)
def test_a_column_that_is_empty_in_every_item_can_be_null_or_absent(
    layout: Layout, empty: set[str]
) -> None:
    """stac-geoparquet and rustac write no column for a field that no item fills."""
    for name in empty:
        layout[name] = pa.null()
    assert _check(layout, [_ITEM | {name: [] for name in empty}]) == []
    for name in empty:
        del layout[name]
    bare = {name: value for name, value in _ITEM.items() if name not in empty}
    assert _check(layout, [bare, bare | {name: [] for name in empty}]) == []
    # One item that fills the fields makes each column necessary.
    assert len(_check(layout, [bare, _ITEM])) == bool(empty)


def test_the_message_names_the_column_and_both_types() -> None:
    layout = {
        "id": pa.string(),
        "geometry": pa.binary(),
        "bbox": pa.list_(pa.float64()),
        "links": pa.list_(pa.struct({"href": pa.string(), "rel": pa.string()})),
        "assets": pa.string(),
    }
    [defect] = _check(layout)
    assert defect.asset_key == "items"
    assert defect.message == (
        "mirror asset 'items' does not have the stac-geoparquet column layout: it has no"
        " 'stac_extensions' column; 'bbox' has type list, not a struct of the numbers xmin, ymin,"
        " xmax, ymax; 'assets' has type string, not a struct with one struct for each asset"
    )


def test_a_long_list_of_bad_assets_is_cut() -> None:
    bands = pa.struct({f"B{n:02}": pa.string() for n in range(12)})
    [defect] = _check({"assets": bands}, [{"assets": {"B00": {"href": "./b.tif"}}}])
    assert "has 12 entries" in defect.message
    assert defect.message.endswith("B00, B01, B02, …")


def test_only_stac_extensions_can_be_absent_when_no_item_was_read() -> None:
    [defect] = _check({"id": pa.string()}, [])
    assert "stac_extensions" not in defect.message
    assert all(f"'{name}'" in defect.message for name in ("geometry", "bbox", "links", "assets"))


def test_an_extension_type_is_its_storage_type() -> None:
    """Arrow's JSON type stores text, and a registered WKB type stores bytes."""
    [defect] = _check({"assets": pa.json_(pa.string())}, [{"assets": _ITEM["assets"]}])
    assert defect.message.endswith(
        "'assets' has type string, not a struct with one struct for each asset"
    )


def test_lists_of_other_elements_are_named() -> None:
    layout: Layout = {"stac_extensions": pa.list_(pa.int64()), "links": pa.list_(pa.string())}
    [defect] = _check(layout, [{name: _ITEM[name] for name in layout}])
    assert "'stac_extensions' is a list of int64, not a list of strings" in defect.message
    assert "'links' is a list of string, not a list of link structs" in defect.message


def test_a_mirror_role_outside_a_collection_is_ignored() -> None:
    """Only a collection has items to mirror."""
    assert _check({"id": pa.int64()}, kind="item") == []


@given(_LAYOUTS, st.data())
def test_a_column_without_values_can_have_any_type(layout: Layout, data: st.DataObject) -> None:
    """DuckDB writes ``{}`` as a map, and ``[]`` or a null as JSON text."""
    empty = data.draw(st.sets(st.sampled_from(sorted(_WRONG)), min_size=1))
    for name in empty:
        layout[name] = data.draw(st.sampled_from(_WRONG[name]))
    held = {name: None if name in empty else value for name, value in _ITEM.items()}
    held["properties"] = dict.fromkeys(empty)
    assert _check(layout, [held]) == []
    assert len(_check(layout, [held, _ITEM])) == 1


def test_an_asset_name_is_cut_to_one_short_line() -> None:
    names = {"a\n\x1b[31mred": pa.string(), "k" * 200_000: pa.string()}
    [defect] = _check({"assets": pa.struct(names.items())}, [{"assets": _ITEM["assets"]}])
    assert defect.message.isprintable()
    assert "a  [31mred" in defect.message
    assert len(defect.message) < 400


@pytest.mark.parametrize("kind", [kind for kinds in _WRONG.values() for kind in kinds], ids=str)
def test_each_wrong_type_is_reported(kind: pa.DataType) -> None:
    for name, kinds in _WRONG.items():
        if kind in kinds:
            field = {"properties": _ITEM["properties"]} if name in _DATETIMES else _ITEM
            assert f"'{name}' " in _check({name: kind}, [field])[0].message
