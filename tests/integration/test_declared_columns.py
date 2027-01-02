"""``table:columns`` compared with the columns of the Parquet files (PTL-DAT-025)."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.data import validate_data
from rashid_core.ids import DAT_COLUMN_SCHEMA
from rashid_core.model import Finding, Severity
from tests.conftest import (
    CatalogBuilder,
    findings_for,
    mutate_json,
    nest_items_under_organizing_catalog,
    table_columns,
)
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def _columns(**types: str) -> list[dict[str, str]]:
    return [{"name": n, "type": t, "description": f"The {n}."} for n, t in types.items()]


_SOURCE = {"href": "./b.csv", "type": "text/csv", "roles": ["data", "source"]}
_GEO = {"geometry": "binary", "value": "int64"}
_SHARED_HINT = "make the metadata agree with the schema of the file"


def _asset(name: str, **fields: Any) -> dict[str, Any]:
    return {"href": f"./{name}", "type": PARQUET_MEDIA_TYPE, "roles": ["data"], **fields}


def _table(root: Path, files: dict[str, dict[str, Any]], **fields: Any) -> Path:
    """A collection with one plain Parquet asset per entry of ``files``."""
    catalog = CatalogBuilder(root)
    catalog.collection("roads", assets={name: _asset(name) for name in files}, **fields)
    catalog.write()
    for name, columns in files.items():
        pq.write_table(pa.table(columns), root / "roads" / name)
    return root


def _vector(root: Path, **fields: Any) -> Path:
    catalog = CatalogBuilder(root)
    catalog.collection("roads", assets={"data": _asset("data.parquet")}, **fields)
    catalog.write()
    assets.write_geoparquet(root / "roads" / "data.parquet")
    return root


def _edit_asset(root: Path, name: str, **fields: Any) -> None:
    mutate_json(root / "roads" / "collection.json", lambda d: d["assets"][name].update(fields))


def _add_asset(root: Path, asset: dict[str, Any]) -> None:
    mutate_json(root / "roads" / "collection.json", lambda d: d["assets"].update(other=asset))


def _findings(root: Path) -> list[Finding]:
    return findings_for(validate(root), DAT_COLUMN_SCHEMA)


def _messages(root: Path) -> list[str]:
    return [finding.message for finding in _findings(root)]


def test_a_missing_column_and_a_wrong_type_are_reported(tmp_path: Path) -> None:
    columns = _columns(**{**_GEO, "value": "string"}, gone="string")
    root = _vector(tmp_path, **{"table:columns": columns})
    findings = _findings(root)
    assert [(f.severity, f.json_pointer) for f in findings] == [
        (Severity.WARNING, "/table:columns")
    ] * 2
    assert [f.message for f in findings] == [
        "the collection: table:columns declares 1 column that the file does not have: gone",
        "the collection: table:columns gives a wrong type for 1 column: value (string, but int64"
        " in the file)",
    ]


@pytest.mark.parametrize("own", [False, True])
def test_a_lost_collection_can_explain_a_key_that_no_list_has(tmp_path: Path, own: bool) -> None:
    columns = table_columns(_columns(geometry="binary"))
    asset = _asset("data.parquet", **(columns if own else {}))
    properties = {"datetime": "2024-01-01T00:00:00Z", **({} if own else columns)}
    catalog = CatalogBuilder(tmp_path)
    keys: Any = {"partition:keys": [{"name": "value"}]}
    roads = catalog.collection("roads", assets={}, **keys)
    roads.item("p", assets={"d": asset}, properties=properties)
    catalog.write()
    assets.write_geoparquet(tmp_path / "roads" / "p" / "data.parquet")
    collection = PurePosixPath("roads/collection.json")
    for lost in (False, True):
        graph = CatalogGraph.load(tmp_path)
        if lost:
            del graph.nodes[collection]
            graph.unread = frozenset({collection})
        assert [f for f in validate_data(graph) if f.rule_id == DAT_COLUMN_SCHEMA] == []


@pytest.mark.parametrize("name", ["catalog.json", "p/collection.json"])
def test_only_a_nearer_collection_can_declare_the_key_of_an_item(tmp_path: Path, name: str) -> None:
    columns = table_columns(_columns(**_GEO, gone="string"))
    asset = _asset("data.parquet", **columns)
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("roads", assets={}).item("p", assets={"d": asset})
    catalog.write()
    assets.write_geoparquet(tmp_path / "roads" / "p" / "data.parquet")
    (tmp_path / "roads" / name).write_text("{", encoding="utf-8")
    found = [
        f for f in validate_data(CatalogGraph.load(tmp_path)) if f.rule_id == DAT_COLUMN_SCHEMA
    ]
    assert len(found) == (name == "catalog.json")


def test_a_lost_catalog_can_hold_items_that_the_shared_list_describes(tmp_path: Path) -> None:
    root = _vector(tmp_path, **{"table:columns": _columns(**_GEO, gone="string")})
    for lost in (False, True):
        graph = CatalogGraph.load(root)
        graph.unread = frozenset({PurePosixPath("roads/2024/catalog.json")} if lost else ())
        found = [f for f in validate_data(graph) if f.rule_id == DAT_COLUMN_SCHEMA]
        assert len(found) == (not lost)


def test_the_covering_column_is_optional(tmp_path: Path) -> None:
    """The bbox covering is an index, so a publisher can leave it out or declare it."""
    root = _vector(tmp_path, **{"table:columns": _columns(**_GEO)})
    assert _messages(root) == []
    declared = _columns(**_GEO, bbox="struct")
    mutate_json(root / "roads" / "collection.json", lambda d: d.update({"table:columns": declared}))
    assert _messages(root) == []


def test_an_undeclared_column_is_reported(tmp_path: Path) -> None:
    root = _vector(tmp_path, **{"table:columns": _columns(geometry="binary")})
    (finding,) = _findings(root)
    assert finding.message == "the collection: table:columns leaves out 1 column of the file: value"
    assert finding.fix_hint == _SHARED_HINT


def test_a_long_list_is_cut(tmp_path: Path) -> None:
    files = {"a.parquet": {f"c{i}": [1] for i in range(8)}}
    (message,) = _messages(_table(tmp_path, files, **{"table:columns": _columns(c0="int64")}))
    assert message.endswith("7 columns of the file: c1, c2, c3, c4, c5, and 2 more")


@pytest.mark.parametrize(("primary", "count"), [("geometry", 0), ("value", 1)])
def test_the_primary_geometry_is_the_one_of_the_file(
    tmp_path: Path, primary: str, count: int
) -> None:
    fields = {"table:columns": _columns(**_GEO), "table:primary_geometry": primary}
    findings = _findings(_vector(tmp_path, **fields))
    assert [f.json_pointer for f in findings] == ["/table:primary_geometry"] * count


def test_a_shared_list_covers_all_files_together(tmp_path: Path) -> None:
    """PORTO-FMT-046 puts one list on the collection, whatever file a column is in."""
    files: dict[str, dict[str, Any]] = {
        "a.parquet": {"id": [1], "height": [1.5]},
        "b.parquet": {"id": [1], "owner": ["x"]},
    }
    columns = _columns(id="int64", height="double", owner="string")
    root = _table(tmp_path, files, **{"table:columns": columns})
    assert _messages(root) == []
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["table:columns"].append({"name": "gone", "description": "Nowhere."}),
    )
    assert _messages(root) == [
        "the collection: table:columns declares 1 column that no data file has: gone"
    ]


def test_a_column_is_absent_only_if_every_data_file_was_read(tmp_path: Path) -> None:
    files = {"a.parquet": {"id": [1]}}
    root = _table(tmp_path, files, **{"table:columns": _columns(id="int64", gone="string")})
    assert len(_messages(root)) == 1
    other = {"href": "./b.csv", "type": "text/csv", "roles": ["data"]}
    _add_asset(root, other)
    (root / "roads" / "b.csv").write_text("gone\n1\n", encoding="utf-8")
    assert _messages(root) == []


def test_an_unread_file_can_hold_the_declared_type(tmp_path: Path) -> None:
    """A local run skips the remote file, and must not report what a full run does not."""
    files = {"a.parquet": {"id": [1]}}
    root = _table(tmp_path, files, **table_columns(_columns(id="string")))
    assert len(_messages(root)) == 1
    other = _asset("absent.parquet")
    _add_asset(root, other)
    assert _messages(root) == []


def test_a_source_original_does_not_hide_an_absent_column(tmp_path: Path) -> None:
    files = {"a.parquet": {"id": [1]}}
    root = _table(tmp_path, files, **table_columns(_columns(id="int64", gone="string")))
    _add_asset(root, _SOURCE)
    assert len(_messages(root)) == 1


def test_an_asset_can_state_only_its_primary_geometry(tmp_path: Path) -> None:
    root = _vector(tmp_path, **table_columns(_columns(**_GEO)))
    _edit_asset(root, "data", **{"table:primary_geometry": "value"})
    (finding,) = _findings(root)
    assert finding.json_pointer == "/assets/data/table:primary_geometry"


@pytest.mark.parametrize(("primary", "count"), [("geom", 1), ("wkb", 0), ("id", 1)])
def test_the_primary_geometry_of_a_plain_file_is_one_of_its_columns(
    tmp_path: Path, primary: str, count: int
) -> None:
    fields = {
        **table_columns(_columns(wkb="binary", id="int64")),
        "table:primary_geometry": primary,
    }
    assert (
        len(_messages(_table(tmp_path, {"a.parquet": {"wkb": [b""], "id": [1]}}, **fields)))
        == count
    )


@pytest.mark.parametrize(("primary", "count"), [("geometry", 0), ("wkb", 0), ("value", 1)])
def test_the_primary_geometry_can_be_the_one_of_a_second_file(
    tmp_path: Path, primary: str, count: int
) -> None:
    columns = table_columns(_columns(**_GEO, wkb="binary"))
    root = _vector(tmp_path, **columns, **{"table:primary_geometry": primary})
    _add_asset(root, _asset("plain.parquet"))
    pq.write_table(pa.table({"wkb": [b""]}), root / "roads" / "plain.parquet")
    assert len(_messages(root)) == count


def test_a_source_original_does_not_hide_the_partition_files(tmp_path: Path) -> None:
    root = _partitioned(tmp_path, {**_GEO, "z": ""}, "parts/*.parquet", ["parts/a.parquet"])
    _add_asset(root, _SOURCE)
    assert len(_messages(root)) == 1


def test_a_malformed_link_does_not_stop_the_data_pass(tmp_path: Path) -> None:
    root = _table(tmp_path, {"a.parquet": {"id": [1]}}, **table_columns(_columns(id="string")))
    mutate_json(root / "roads" / "collection.json", lambda d: d["links"].append({"rel": ["x"]}))
    assert len(_messages(root)) == 1


def test_the_covering_of_a_second_geometry_is_optional(tmp_path: Path) -> None:
    root = _vector(tmp_path, **table_columns(_columns(**_GEO, label="binary")))
    path = root / "roads" / "data.parquet"
    box = {"xmin": 0.0, "ymin": 0.0, "xmax": 1.0, "ymax": 1.0}
    extra: dict[str, list[object]] = {"label": [b""] * 6, "label_bbox": [box] * 6}
    assets.write_geoparquet(path, columns=extra)
    assert len(_messages(root)) == 1
    covering = {"bbox": {side: ["label_bbox", side] for side in box}}
    assets.edit_geo(path, lambda geo: geo["columns"].update(label={"covering": covering}))
    assert _messages(root) == []


def test_a_dotted_name_is_a_struct_field_only_of_a_struct(tmp_path: Path) -> None:
    files = {"a.parquet": {"id": [1]}}
    messages = _messages(_table(tmp_path, files, **table_columns(_columns(**{"id.code": "int64"}))))
    assert [message.rsplit(": ", 1)[1] for message in messages] == ["id.code", "id"]


def test_a_column_of_the_shared_list_needs_no_second_entry(tmp_path: Path) -> None:
    files = {"a.parquet": {"id": [1], "code": ["x"]}}
    root = _table(tmp_path, files, **table_columns(_columns(id="int64")))
    _edit_asset(root, "a.parquet", **table_columns(_columns(code="string")))
    assert _messages(root) == []


def test_the_hint_names_the_one_asset_with_the_extra_columns(tmp_path: Path) -> None:
    files: dict[str, dict[str, Any]] = {"a.parquet": {"id": [1]}, "b.parquet": {"id": [1]}}
    files["b.parquet"]["count"] = [1]
    root = _table(tmp_path, files, **table_columns(_columns(id="int64")))
    (finding,) = _findings(root)
    assert "table:columns to asset 'b.parquet'" in (finding.fix_hint or "")
    _edit_asset(root, "a.parquet", href="./b.parquet")
    (finding,) = _findings(root)  # both files have them now
    assert finding.fix_hint == _SHARED_HINT


def test_an_own_list_replaces_the_shared_one(tmp_path: Path) -> None:
    """PORTO-FMT-048: data assets with differing schemas may each declare their columns."""
    files: dict[str, dict[str, Any]] = {"a.parquet": {"id": [1]}, "b.parquet": {"code": ["x"]}}
    root = _table(tmp_path, files, **{"table:columns": _columns(id="int64")})
    _edit_asset(root, "b.parquet", **{"table:columns": _columns(code="string")})
    assert _messages(root) == []
    _edit_asset(root, "b.parquet", **{"table:columns": _columns(kode="string")})
    findings = _findings(root)
    assert [f.message.split(": ", 2)[1:] for f in findings] == [
        ["table:columns declares 1 column that the file does not have", "kode"],
        ["table:columns leaves out 1 column of the file", "code"],
    ]
    assert {f.json_pointer for f in findings} == {"/assets/b.parquet/table:columns"}


@pytest.mark.parametrize(
    ("role", "count"), [("data", 1), ("archive", 0), ("source", 0), ("collection-mirror", 0)]
)
def test_only_data_assets_follow_the_shared_list(tmp_path: Path, role: str, count: int) -> None:
    root = _table(tmp_path, {"a.parquet": {"id": [1]}}, **{"table:columns": _columns(x="string")})
    _edit_asset(root, "a.parquet", roles=[role] if role != "collection-mirror" else ["data", role])
    assert bool(_messages(root)) == bool(count)


@pytest.mark.parametrize("organized", [False, True])
def test_an_item_declares_its_columns_in_its_properties(tmp_path: Path, *, organized: bool) -> None:
    """PORTO-FMT-047; the list on the parent collection can describe the files of its items."""
    shared: dict[str, Any] = {"table:columns": _columns(**_GEO, gone="string")}
    catalog = CatalogBuilder(tmp_path)
    properties = {"datetime": "2024-01-01T00:00:00Z", **shared}
    catalog.collection("roads", assets={"data": _asset("data.parquet")}, **shared).item(
        "part", assets={"data": _asset("data.parquet")}, properties=properties
    )
    catalog.write()
    assets.write_geoparquet(tmp_path / "roads" / "data.parquet")
    assets.write_geoparquet(tmp_path / "roads" / "part" / "data.parquet")
    if organized:
        nest_items_under_organizing_catalog(tmp_path, tmp_path / "roads")
    (finding,) = _findings(tmp_path)
    assert (finding.object_id, finding.json_pointer) == ("part", "/properties/table:columns")


@pytest.mark.parametrize("own", [False, True])
@pytest.mark.parametrize(("stored", "listed"), [(False, True), (True, False)])
@pytest.mark.parametrize(
    ("item", "folder", "href"),
    [
        ("p", "p/year=2024", "./year=2024/data.parquet"),
        ("p", "p/year=2024", "./year%3D2024/data.parquet"),
        ("year=2024", "year=2024", "./data.parquet"),
    ],
)
def test_an_item_can_be_a_partition_with_its_key_in_the_path(  # noqa: PLR0913 - one case each
    tmp_path: Path, item: str, folder: str, href: str, *, stored: bool, listed: bool, own: bool
) -> None:
    """PORTO-FMT-022 lets each partition be an item; the key can be in the list or the file only."""
    columns = table_columns(_columns(**_GEO, **({"year": "int64"} if listed else {})))
    asset = _asset("", href=href, **(columns if own else {}))
    properties = {"datetime": "2024-01-01T00:00:00Z", **({} if own else columns)}
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("roads", assets={}).item(item, assets={"d": asset}, properties=properties)
    catalog.write()
    path = tmp_path / "roads" / folder / "data.parquet"
    path.parent.mkdir(exist_ok=True)
    assets.write_geoparquet(path, columns={"year": [2024] * 6} if stored else None)
    assert _messages(tmp_path) == []


@pytest.mark.parametrize("organized", [False, True])
def test_an_item_can_be_a_partition_with_a_key_of_the_collection(
    tmp_path: Path, *, organized: bool
) -> None:
    """A ``directory`` scheme has the value of the key as the folder, and no ``key=``."""
    catalog = CatalogBuilder(tmp_path)
    columns = table_columns(_columns(**_GEO, province="string"))
    properties = {"datetime": "2024-01-01T00:00:00Z", **columns}
    keys: dict[str, Any] = {"partition:keys": [{"name": "province"}]}
    catalog.collection("roads", assets={}, **keys).item(
        "sevilla", assets={"data": _asset("data.parquet")}, properties=properties
    )
    catalog.write()
    assets.write_geoparquet(tmp_path / "roads" / "sevilla" / "data.parquet")
    if organized:
        nest_items_under_organizing_catalog(tmp_path, tmp_path / "roads")
    assert _messages(tmp_path) == []
    mutate_json(tmp_path / "roads" / "collection.json", lambda d: d.pop("partition:keys"))
    assert len(_messages(tmp_path)) == 1


def _partitioned(root: Path, columns: dict[str, str], glob: str, names: list[str]) -> Path:
    fields: dict[str, Any] = {
        "partition:glob": glob,
        "partition:keys": [{"name": "year", "type": "int64"}],
    }
    fields.update(table_columns(_columns(**columns)))
    catalog = CatalogBuilder(root)
    catalog.collection("roads", assets={}, **fields)
    catalog.write()
    for name in names:
        path = root / "roads" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        assets.write_geoparquet(path)
    return root


@pytest.mark.parametrize(
    ("extra", "missing"),
    [({"year": "int64"}, None), ({"region": "string"}, None), ({"z": ""}, "z")],
)
def test_partition_files_follow_the_collection_list(
    tmp_path: Path, extra: dict[str, str], missing: str | None
) -> None:
    """A key of ``partition:keys`` or of a ``key=value`` folder can be in the path only."""
    names = [f"parts/region=eu/{year}.parquet" for year in (2023, 2024)]
    root = _partitioned(tmp_path, {**_GEO, **extra}, "parts/*/*.parquet", names)
    messages = _messages(root)
    assert len(messages) == (missing is not None)
    assert all(message.endswith(f": {missing}") for message in messages)


def test_a_partition_file_can_store_a_key_that_the_list_omits(tmp_path: Path) -> None:
    root = _partitioned(tmp_path, _GEO, "parts/*/*.parquet", ["parts/region=eu/a.parquet"])
    path = root / "roads" / "parts" / "region=eu" / "a.parquet"
    assets.write_geoparquet(path, columns={"region": ["eu"] * 6, "year": [2024] * 6})
    assert _messages(root) == []


_TYPES: list[tuple[str, Any, list[Any]]] = [
    ("string", pa.string(), ["a"]),
    ("VARCHAR(20)", pa.large_string(), ["a"]),
    ("utf8", pa.dictionary(pa.int32(), pa.string()), ["a"]),
    ("dictionary<values=string, indices=int32, ordered=0>", pa.string(), ["a"]),
    ("int32", pa.int64(), [1]),
    ("BIGINT", pa.int16(), [1]),
    ("number", pa.int64(), [1]),
    ("number", pa.float64(), [1.0]),
    ("double", pa.float32(), [1.0]),
    ("decimal(10, 2)", pa.decimal128(10, 2), [Decimal("1.00")]),
    ("integer", pa.decimal128(10, 0), [Decimal(1)]),
    ("boolean", pa.bool_(), [True]),
    ("timestamp[us, tz=UTC]", pa.timestamp("ms"), [0]),
    ("date", pa.timestamp("us"), [0]),
    # The table extension recommends the types of the file format: INT64 stores a timestamp.
    ("INT64", pa.timestamp("us"), [0]),
    ("INT32", pa.date32(), [0]),
    # Types that do not name one family of values.
    ("byte_array", pa.string(), ["a"]),
    ("geometry", pa.binary(), [b""]),
    ("list<int64>", pa.int64(), [1]),
    ("object", pa.string(), ["a"]),
    ("", pa.string(), ["a"]),
    ("string", pa.list_(pa.string()), [["a"]]),
    ("string", pa.null(), [None]),
]


@pytest.mark.parametrize(("declared", "actual", "values"), _TYPES)
def test_a_compatible_type_gives_no_finding(
    tmp_path: Path, declared: str, actual: Any, values: list[Any]
) -> None:
    files = {"a.parquet": {"c": pa.array(values, type=actual)}}
    assert _messages(_table(tmp_path, files, **{"table:columns": _columns(c=declared)})) == []


@pytest.mark.parametrize(
    ("declared", "values"),
    [
        ("string", [1]),
        ("int64", ["1"]),
        ("int64", [1.5]),
        ("double", [1]),
        ("boolean", ["t"]),
        ("integer", [Decimal("1.25")]),
    ],
)
def test_a_type_of_another_family_is_reported(
    tmp_path: Path, declared: str, values: list[Any]
) -> None:
    files = {"a.parquet": {"c": values}}
    (message,) = _messages(_table(tmp_path, files, **{"table:columns": _columns(c=declared)}))
    assert f"c ({declared}, but " in message


def test_the_message_gives_the_type_of_the_values_of_a_dictionary(tmp_path: Path) -> None:
    files = {"a.parquet": {"c": pa.array(["1"]).dictionary_encode()}}
    (message,) = _messages(_table(tmp_path, files, **table_columns(_columns(c="int64"))))
    assert message.endswith("c (int64, but string in the file)")


def test_malformed_entries_and_struct_fields_are_ignored(tmp_path: Path) -> None:
    columns = [None, "id", {"type": "int64"}, {"name": 3}, *_columns(id="int64"), {"name": "s.x"}]
    files = {"a.parquet": {"id": [1], "s": [{"x": 1}]}}
    assert _messages(_table(tmp_path, files, **{"table:columns": columns})) == []


@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize("own", [False, True])
def test_a_lost_collection_can_declare_the_key_that_a_file_leaves_out(
    tmp_path: Path, *, lost: bool, own: bool
) -> None:
    columns = table_columns(_columns(**_GEO, province="string"))
    asset = _asset("data.parquet", **(columns if own else {}))
    properties = {"datetime": "2024-01-01T00:00:00Z", **({} if own else columns)}
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("roads", assets={}).item("p", assets={"d": asset}, properties=properties)
    catalog.write()
    assets.write_geoparquet(tmp_path / "roads" / "p" / "data.parquet")
    collection = PurePosixPath("roads/collection.json")
    graph = CatalogGraph.load(tmp_path)
    if lost:
        del graph.nodes[collection]
        graph.unread = frozenset({collection})
    found = [f for f in validate_data(graph) if f.rule_id == DAT_COLUMN_SCHEMA]
    assert len(found) == (0 if lost else 1)
