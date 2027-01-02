"""A malformed file keeps its findings to itself: every other object is still checked."""

from __future__ import annotations

import datetime
import decimal
import json
import shutil
import struct
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import data as data_pass
from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import checks as plain_checks
from rashid_core.data import validate_data
from rashid_core.data.formats import checks, geoparquet, mirror, partitions
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.geoparquet import (
    check_geoparquet,
    geo_from_parquet,
    partitioned_vector_columns,
)
from rashid_core.data.reader import FilesystemHttpReader, Locator
from rashid_core.ids import (
    DAT_COLUMN_SCHEMA,
    DAT_COMPRESSION,
    DAT_GEOPARQUET_VERSION,
    DAT_MIRROR,
    DAT_ORDERING,
    DAT_PARTITION_SCHEMA,
    DAT_ROWGROUP_STATS,
    DAT_SIZE,
    DAT_UNAVAILABLE,
    DAT_VECTOR_COLUMNS,
)
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, mutate_json
from tests.integration import _data_assets as assets
from tests.property.data_live import Spec, write_catalog
from tests.property.test_any_json_value import _HUGE, _JSON

_CORNERS = ["xmin", "ymin", "xmax", "ymax"]
#: Enough rows for the row-ordering check, which reads the covering's own column.
_ROWS = 200


def _two_collections(tmp: str | Path) -> Path:
    """Collection ``vector-a`` is valid, and ``vector-b`` declares one byte too many."""
    root = write_catalog(
        Path(tmp) / "catalog", [Spec("vector", "a", items=0), Spec("vector", "b", items=0)]
    )
    mutate_json(
        root / "vector-b" / "collection.json",
        lambda d: d["assets"]["data"].update({"file:size": d["assets"]["data"]["file:size"] + 1}),
    )
    return root


def _write(path: Path, edit: Any) -> None:
    """A covering GeoParquet file at ``path`` whose ``geo`` metadata went through ``edit``."""
    assets.write_geoparquet(path, points=assets.ordered_points(_ROWS), row_group_size=_ROWS)
    table = pq.read_table(path)
    geo = json.loads((table.schema.metadata or {})[b"geo"])
    edit(geo)
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)


def _data_findings(root: Path) -> list[Finding]:
    return [f for f in validate(root).findings if f.rule_id.startswith("PTL-DAT-")]


def _assert_the_other_object_was_checked(findings: list[Finding]) -> None:
    assert (DAT_SIZE, "vector-b") in [(f.rule_id, f.object_id) for f in findings]
    assert [f.message for f in findings if f.rule_id == DAT_UNAVAILABLE] == []


def _bbox(geo: dict[str, Any]) -> dict[str, Any]:
    covering: dict[str, Any] = geo["columns"]["geometry"]["covering"]["bbox"]
    return covering


_MALFORMED = {
    "primary-column-list": lambda geo: geo.update(primary_column=["geometry"]),
    "primary-column-object": lambda geo: geo.update(primary_column={"name": "geometry"}),
    "path-of-lists": lambda geo: _bbox(geo).update({c: [["bbox"], c] for c in _CORNERS}),
    "path-of-objects": lambda geo: _bbox(geo).update({c: [{"a": 1}, c] for c in _CORNERS}),
    "path-is-text": lambda geo: _bbox(geo).update({c: f"bbox.{c}" for c in _CORNERS}),
}


@pytest.mark.parametrize("name", _MALFORMED)
def test_malformed_geo_metadata_is_an_error_on_its_own_file(tmp_path: Path, name: str) -> None:
    root = _two_collections(tmp_path)
    _write(root / "vector-a" / "data.parquet", _MALFORMED[name])
    findings = _data_findings(root)
    _assert_the_other_object_was_checked(findings)
    assert (DAT_ROWGROUP_STATS, Severity.ERROR, "vector-a") in [
        (f.rule_id, f.severity, f.object_id) for f in findings
    ]


def test_a_file_that_names_no_geometry_column_has_no_default_crs(tmp_path: Path) -> None:
    """Without the column there is no CRS to compare, so a declared one is not wrong."""
    root = _two_collections(tmp_path)
    _write(root / "vector-a" / "data.parquet", _MALFORMED["primary-column-list"])
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d["assets"]["data"].update({"proj:epsg": 3857}),
    )
    assert "PTL-DAT-005" not in {f.rule_id for f in _data_findings(root)}


@pytest.mark.parametrize("edit", ["missing", "list"])
def test_native_statistics_do_not_need_the_geo_key_to_name_the_column(
    tmp_path: Path, edit: str
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_native_geoparquet(
        path, points=assets.interleaved_points(_ROWS), row_group_size=_ROWS
    )
    with pq.ParquetFile(path) as parquet:
        table = parquet.read()
    broken = {"bbox": {corner: ["absent", corner] for corner in _CORNERS}}
    column = {"encoding": "WKB", "covering": broken}
    geo: dict[str, Any] = {"version": "2.0.0", "columns": {"geometry": column}}
    if edit == "list":
        geo["primary_column"] = ["geometry"]
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = check_geoparquet("data", files)
        spatial = geo_from_parquet(files)
    assert spatial is not None
    assert spatial.bbox is not None  # so the declared extent is compared
    assert [d for d in found if d.severity is Severity.ERROR] == []
    # The boxes come from the geometry. The covering would give an info about unreadable boxes.
    assert [d.severity for d in found if d.rule_id == DAT_ORDERING] == [Severity.WARNING]


@pytest.mark.parametrize("as_integer", [True, False])
def test_a_decimal_covering_gives_statistics_in_either_storage(
    tmp_path: Path, as_integer: bool
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    corner = pa.array([decimal.Decimal("4.5")] * table.num_rows, pa.decimal128(5, 1))
    leaves = pa.StructArray.from_arrays([corner] * 4, names=_CORNERS)
    table = table.set_column(table.schema.get_field_index("bbox"), "bbox", leaves)
    pq.write_table(table, path, store_decimal_as_integer=as_integer)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        assert [d for d in check_geoparquet("data", files) if d.severity is Severity.ERROR] == []


def test_a_failure_on_an_asset_without_a_footprint_keeps_the_extent_check(
    tmp_path: Path,
) -> None:
    root = _two_collections(tmp_path)

    def edit(data: dict[str, Any]) -> None:
        data["assets"]["notes"] = {"href": "./README.md", "roles": ["metadata"]}
        data["extent"]["spatial"]["bbox"] = [[-100.0, -50.0, 100.0, 60.0]]

    mutate_json(root / "vector-a" / "collection.json", edit)

    class Reader(FilesystemHttpReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            if href == "./README.md":
                raise OSError("no such volume")
            return super().locate(node, href)

    findings = validate_data(CatalogGraph.load(root), reader_factory=Reader)
    assert {"PTL-DAT-000", "PTL-DAT-005"} <= {
        f.rule_id for f in findings if f.object_id == "vector-a"
    }


def test_an_extent_is_not_too_wide_when_a_file_was_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file whose checks failed can reach the edge of the declared extent."""
    root = _two_collections(tmp_path)
    shutil.copy(root / "vector-a" / "data.parquet", root / "vector-a" / "odd.parquet")

    def edit(data: dict[str, Any]) -> None:
        data["assets"]["odd"] = {**data["assets"]["data"], "href": "./odd.parquet"}
        data["extent"]["spatial"]["bbox"] = [[-100.0, -50.0, 100.0, 60.0]]

    mutate_json(root / "vector-a" / "collection.json", edit)

    def extents() -> list[str]:
        findings = [f for f in _data_findings(root) if f.object_id == "vector-a"]
        return [f.message for f in findings if f.rule_id == "PTL-DAT-005"]

    assert len(extents()) == 1
    real = check_geoparquet
    monkeypatch.setattr(
        checks,
        "check_geoparquet",
        lambda key, files: (_explode if key == "odd" else real)(key, files),
    )
    assert extents() == []


@pytest.mark.parametrize(
    "corner", ["west", "5", datetime.date(2024, 1, 1), datetime.datetime(2024, 1, 1), True]
)
def test_a_covering_column_that_holds_no_numbers_gives_no_statistics(
    tmp_path: Path, corner: Any
) -> None:
    root = _two_collections(tmp_path)
    path = root / "vector-a" / "data.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    leaves = pa.StructArray.from_arrays([pa.array([corner] * table.num_rows)] * 4, names=_CORNERS)
    pq.write_table(table.set_column(table.schema.get_field_index("bbox"), "bbox", leaves), path)
    findings = _data_findings(root)
    _assert_the_other_object_was_checked(findings)
    assert (DAT_ROWGROUP_STATS, Severity.ERROR, "vector-a") in [
        (f.rule_id, f.severity, f.object_id) for f in findings
    ]


def _put(geo: dict[str, Any], slot: str, value: Any) -> None:
    """Replace one part of the ``geo`` metadata."""
    columns = geo["columns"]
    holder, key = {
        "primary_column": (geo, "primary_column"),
        "columns": (geo, "columns"),
        "column": (columns, "geometry"),
        "covering": (columns["geometry"], "covering"),
        "bbox": (columns["geometry"]["covering"], "bbox"),
    }.get(slot, (_bbox(geo), slot))
    holder[key] = value


_SLOTS = ["primary_column", "columns", "column", "covering", "bbox", *_CORNERS]


@given(
    slot=st.sampled_from(_SLOTS),
    value=_JSON | _HUGE,
    depth=st.integers(0, 2),
)
@example(slot="primary_column", value="geometry", depth=1)
@example(slot="xmin", value=["bbox"], depth=1)
def test_any_geo_metadata_value_leaves_the_other_object_checked(
    slot: str, value: Any, depth: int
) -> None:
    for _ in range(depth):
        value = [value, "xmin"]

    with tempfile.TemporaryDirectory() as tmp:
        root = _two_collections(tmp)
        _write(root / "vector-a" / "data.parquet", lambda geo: _put(geo, slot, value))
        _assert_the_other_object_was_checked(_data_findings(root))


def _explode(*_args: object, **_kwargs: object) -> Any:
    raise RuntimeError("odd file")


def test_an_unexpected_failure_is_one_warning_on_its_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The asset's byte findings, its sibling asset, and the next object all keep theirs."""
    root = _two_collections(tmp_path)

    def edit(data: dict[str, Any]) -> None:
        data["assets"]["data"]["file:size"] += 1
        data["assets"]["other"] = {"href": "./README.md", "roles": ["metadata"], "file:size": 1}

    mutate_json(root / "vector-a" / "collection.json", edit)
    monkeypatch.setattr(checks, "check_geoparquet", _explode)
    findings = _data_findings(root)
    sizes = [(f.object_id, f.json_pointer) for f in findings if f.rule_id == DAT_SIZE]
    assert sizes == [
        ("vector-a", "/assets/data/file:size"),
        ("vector-a", "/assets/other/file:size"),
        ("vector-b", "/assets/data/file:size"),
    ]
    warned = [f for f in findings if f.rule_id == DAT_UNAVAILABLE]
    assert [(f.object_id, f.json_pointer, f.severity) for f in warned] == [
        ("vector-a", "/assets/data", Severity.WARNING),
        ("vector-b", "/assets/data", Severity.WARNING),
    ]
    assert warned[0].message == "asset 'data' data validation could not run: odd file"


def test_an_unexpected_failure_without_the_geospatial_stack_is_kept_to_its_asset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _two_collections(tmp_path)
    monkeypatch.setattr(plain_checks, "check_column_descriptions", _explode)
    findings = validate_data(CatalogGraph.load(root), plain_checks.check_node)
    assert [(f.rule_id, f.object_id) for f in findings] == [
        (DAT_UNAVAILABLE, "vector-a"),
        (DAT_SIZE, "vector-b"),
        (DAT_UNAVAILABLE, "vector-b"),
    ]


def test_an_unexpected_failure_in_one_partition_keeps_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _two_collections(tmp_path)
    parts = root / "vector-a" / "parts"
    parts.mkdir()
    for name in ("a", "b", "c"):
        assets.write_geoparquet(parts / f"{name}.parquet", covering=name != "c")
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d.update({"partition:glob": "parts/*.parquet"}),
    )
    real = check_geoparquet

    def check(key: str, *args: Any, **kwargs: Any) -> Any:
        return _explode() if key.endswith("a.parquet") else real(key, *args, **kwargs)

    monkeypatch.setattr(partitions, "check_geoparquet", check)
    found = {f.rule_id: f.message for f in _data_findings(root) if f.object_id == "vector-a"}
    assert found[DAT_UNAVAILABLE] == (
        "partition file 'parts/a.parquet' data validation could not run: odd file"
    )
    assert "parts/c.parquet" in found[DAT_ROWGROUP_STATS]


def test_a_partition_whose_columns_fail_keeps_its_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its schema is still compared, and the next file says whether the data is vector."""
    root = _two_collections(tmp_path)
    parts = root / "vector-a" / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet")
    table = pq.read_table(parts / "b.parquet")
    table = table.append_column("more", pa.nulls(table.num_rows, pa.int64()))
    pq.write_table(table, parts / "b.parquet")
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d.update({"partition:glob": "parts/*.parquet"}),
    )
    real, asked = partitioned_vector_columns, []

    def columns(node: Node, parquet: Any) -> Any:
        asked.append(node.id)
        return _explode() if len(asked) == 1 else real(node, parquet)

    monkeypatch.setattr(partitions, "partitioned_vector_columns", columns)
    found = {f.rule_id: f.message for f in _data_findings(root) if f.object_id == "vector-a"}
    assert "parts/a.parquet" in found[DAT_UNAVAILABLE]
    assert "parts/b.parquet" in found[DAT_PARTITION_SCHEMA]
    assert asked == ["vector-a", "vector-a"]


@pytest.mark.parametrize("first", ["{", None])
def test_the_first_partition_with_readable_metadata_says_what_the_data_is(
    tmp_path: Path, first: str | None
) -> None:
    root = _two_collections(tmp_path)
    parts = root / "vector-a" / "parts"
    parts.mkdir()
    for name in ("a", "b"):
        assets.write_geoparquet(parts / f"{name}.parquet")
    table = pq.read_table(parts / "a.parquet")
    metadata = {b"geo": first.encode()} if first else None
    pq.write_table(table.replace_schema_metadata(metadata), parts / "a.parquet")
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: [
            d.update({"partition:glob": "parts/*.parquet"}),
            d.pop("assets"),
            d.pop("table:columns"),
        ],
    )
    found = [f for f in _data_findings(root) if f.rule_id == DAT_VECTOR_COLUMNS]
    assert len(found) == (first is not None)  # plain Parquet belongs to the tabular rules


def test_a_worker_that_outlives_the_pass_opens_no_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _two_collections(tmp_path)
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d.update({"partition:glob": "*.parquet"}),
    )
    graph = CatalogGraph.load(root)
    node = next(node for node in graph.iter("collection") if node.id == "vector-a")
    opened: list[object] = []
    monkeypatch.setattr(partitions, "AssetFiles", opened.append)
    ended = threading.Event()
    ended.set()
    with pytest.raises(data_pass._PassEnded):
        checks.check_node(node, data_pass._EndableReader(FilesystemHttpReader(graph), ended), graph)
    assert opened == []


def test_a_worker_stops_between_two_partitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collection without assets asks the reader for nothing else."""
    root = _two_collections(tmp_path)
    assets.write_geoparquet(root / "vector-a" / "more.parquet")
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: [d.pop("assets"), d.update({"partition:glob": "*.parquet"})],
    )
    graph = CatalogGraph.load(root)
    node = next(node for node in graph.iter("collection") if node.id == "vector-a")
    opened: list[Locator] = []
    ended = threading.Event()

    def open_one(located: Locator) -> AssetFiles:
        opened.append(located)
        ended.set()
        return AssetFiles(located)

    monkeypatch.setattr(partitions, "AssetFiles", open_one)
    with pytest.raises(data_pass._PassEnded):
        checks.check_node(node, data_pass._EndableReader(FilesystemHttpReader(graph), ended), graph)
    assert len(opened) == 1


def test_partitions_with_unreadable_geo_metadata_keep_the_column_comparison(tmp_path: Path) -> None:
    root = _two_collections(tmp_path)
    table = pa.table({"value": [1, 2]}).replace_schema_metadata({b"geo": b"{"})
    pq.write_table(table, root / "vector-a" / "data.parquet")
    columns = [{"name": "value", "type": "int64"}, {"name": "gone", "type": "int64"}]
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: [
            d.pop("assets"),
            d.update({"partition:glob": "*.parquet", "table:columns": columns}),
        ],
    )
    (found,) = [f for f in _data_findings(root) if f.rule_id == DAT_COLUMN_SCHEMA]
    assert "gone" in found.message


def _lacks_statistics(path: Path) -> bool:
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = check_geoparquet("data", files)
    return DAT_ROWGROUP_STATS in {d.rule_id for d in found if d.severity is Severity.ERROR}


def test_a_dotted_name_is_not_a_path_into_the_covering(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    _write(path, lambda geo: _bbox(geo).update({corner: [f"bbox.{corner}"] for corner in _CORNERS}))
    assert _lacks_statistics(path)


def _name_primary(path: Path, column: str, version: str = "1.1.0", **options: Any) -> None:
    """Add a ``geo`` key that names the primary column and describes none."""
    with pq.ParquetFile(path) as parquet:
        table = parquet.read()
    geo = json.dumps({"version": version, "primary_column": column, "columns": {}})
    pq.write_table(table.replace_schema_metadata({b"geo": geo.encode()}), path, **options)


def test_a_geo_key_without_the_native_column_leaves_its_crs_to_the_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_native_geoparquet(path)
    _name_primary(path, "geometry")
    monkeypatch.setattr(geoparquet, "_native_crs", lambda _parquet, _name: "EPSG:32631")
    real = mock.Mock(wraps=geoparquet._native_bboxes)
    monkeypatch.setattr(geoparquet, "_native_bboxes", real)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        assert check_geoparquet("data", files, rows=False) == []
        read = geo_from_parquet(files)
    assert read is not None
    assert read.epsg == 32631
    assert real.call_count == 1


@pytest.mark.parametrize("version", ["1.1.0", "2.0.0"])
def test_a_geo_key_that_only_names_a_native_column_keeps_that_choice(
    tmp_path: Path, version: str
) -> None:
    path = tmp_path / "a.parquet"
    far = [struct.pack("<BIdd", 1, 1, 100.0 + i, 10.0) for i in range(6)]
    column = pa.ExtensionArray.from_storage(assets._wkb_geometry_type(), pa.array(far, pa.binary()))
    assets.write_native_geoparquet(path, columns={"footprint": column})
    _name_primary(path, "footprint", version)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = check_geoparquet("data", files, rows=False)
        read = geo_from_parquet(files)
    # Only GeoParquet 2.x recommends a covering beside native statistics (PORTO-FMT-008).
    assert [(d.rule_id, d.severity) for d in found] == (
        [(DAT_ROWGROUP_STATS, Severity.WARNING)] if version == "2.0.0" else []
    )
    assert read is not None
    assert read.bbox == [100.0, 10.0, 105.0, 10.0]


@pytest.mark.parametrize(
    ("version", "count"), [("1.1.0", 0), ("2.0.0", 1), ("2.x", 0), (2.0, 0), (None, 0)]
)
def test_only_geoparquet_2_is_told_to_add_a_covering(
    tmp_path: Path, version: object, count: int
) -> None:
    """The spec recommends it "for GeoParquet 2.x" (PORTO-FMT-008)."""
    path = tmp_path / "a.parquet"
    assets.write_native_geoparquet(path)
    with pq.ParquetFile(path) as parquet:
        table = parquet.read()
    entry = {"encoding": "WKB", "geometry_types": ["Point"]}
    geo = {"version": version, "primary_column": "geometry", "columns": {"geometry": entry}}
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = check_geoparquet("data", files, rows=False)
    assert [d.severity for d in found if d.rule_id == DAT_ROWGROUP_STATS] == (
        [Severity.WARNING] * count
    )


def test_a_native_column_without_statistics_gets_no_default_crs(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    assets.write_native_geoparquet(path)
    _name_primary(path, "geometry", write_statistics=False)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        read = geo_from_parquet(files)
    assert read is not None
    assert read.epsg is None


def test_geo_metadata_without_an_entry_for_the_column_states_no_crs(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path)
    for edit, epsg in (
        (lambda geo: geo["columns"]["geometry"].pop("crs", None), 4326),
        (lambda geo: geo["columns"].clear(), None),
        (lambda geo: geo.pop("columns"), None),
    ):
        assets.edit_geo(path, edit)
        with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
            read = geo_from_parquet(files)
        assert read is not None
        assert read.epsg == epsg


@pytest.mark.parametrize("leaf", ["x", {"value": 1.0}])
def test_a_covering_leaf_that_shares_its_name_with_a_column_gives_no_statistics(
    tmp_path: Path, leaf: Any
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    leaves = pa.StructArray.from_arrays([pa.array([leaf] * table.num_rows)] * 4, names=_CORNERS)
    table = table.set_column(table.schema.get_field_index("bbox"), "bbox", leaves)
    for corner in _CORNERS:
        table = table.append_column(f"bbox.{corner}", pa.array([1.0] * table.num_rows))
    pq.write_table(table, path)
    assert _lacks_statistics(path)


def test_a_covering_column_that_shares_its_name_with_a_leaf_gives_no_statistics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.parquet"
    _write(path, lambda geo: _bbox(geo).update({corner: [f"bbox.{corner}"] for corner in _CORNERS}))
    table = pq.read_table(path)
    texts = {f"bbox.{corner}": pa.array(["x"] * table.num_rows) for corner in _CORNERS}
    columns = {**texts, **{name: table.column(name) for name in table.column_names}}
    pq.write_table(pa.table(columns).replace_schema_metadata(table.schema.metadata), path)
    assert _lacks_statistics(path)


@pytest.mark.parametrize("step", ["_order_defects", "_stated_extent_defects"])
@pytest.mark.parametrize("partitioned", [False, True])
def test_a_check_that_raises_keeps_the_findings_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, partitioned: bool, step: str
) -> None:
    root = _two_collections(tmp_path)
    _write(root / "vector-a" / "data.parquet", lambda geo: geo.update(version="1.0.0"))
    if partitioned:
        mutate_json(
            root / "vector-a" / "collection.json",
            lambda d: [d.pop("assets"), d.update({"partition:glob": "*.parquet"})],
        )
    monkeypatch.setattr(geoparquet, step, mock.Mock(side_effect=ZeroDivisionError("no size")))
    found = [f for f in _data_findings(root) if f.object_id == "vector-a"]
    assert DAT_GEOPARQUET_VERSION in {f.rule_id for f in found}
    (crash,) = [f for f in found if f.rule_id == DAT_UNAVAILABLE]
    assert crash.severity is Severity.WARNING
    assert "data validation could not run: no size" in crash.message


@pytest.mark.parametrize("compression", ["snappy", "none"])
def test_geo_metadata_that_cannot_be_parsed_is_reported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compression: str
) -> None:
    """The tabular check reads it too."""
    root = _two_collections(tmp_path)
    assets.write_geoparquet(root / "vector-a" / "data.parquet", compression=compression)
    monkeypatch.setattr(geoparquet, "geo_metadata", mock.Mock(side_effect=RecursionError("deep")))
    found = [f.rule_id for f in _data_findings(root) if f.object_id == "vector-a"]
    assert found.count(DAT_UNAVAILABLE) == 1


def test_a_reader_that_fails_for_one_asset_keeps_the_partitions(tmp_path: Path) -> None:
    root = _two_collections(tmp_path)
    document = root / "vector-a" / "collection.json"
    mutate_json(document, lambda d: d.update({"partition:glob": "*.parquet"}))

    class Reader(FilesystemHttpReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            if node.id == "vector-a":
                raise OSError("no such volume")
            return super().locate(node, href)

    findings = validate_data(CatalogGraph.load(root), reader_factory=Reader)
    assert [(f.object_id, f.json_pointer) for f in findings if f.rule_id == DAT_UNAVAILABLE] == [
        ("vector-a", "/assets/data")
    ]
    assert (DAT_SIZE, "vector-b") in [(f.rule_id, f.object_id) for f in findings]


def test_a_partition_that_fails_to_close_keeps_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _two_collections(tmp_path)
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d.update({"partition:glob": "*.parquet"}),
    )
    real = AssetFiles.close

    def close(files: AssetFiles) -> None:
        real(files)
        raise OSError("close failed")

    monkeypatch.setattr(AssetFiles, "close", close)
    findings = _data_findings(root)
    assert (DAT_SIZE, "vector-b") in [(f.rule_id, f.object_id) for f in findings]
    assert {f.path for f in findings if f.rule_id == DAT_UNAVAILABLE} == {
        "vector-a/collection.json",
        "vector-b/collection.json",
    }


@pytest.mark.parametrize("covering", [True, False])
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("described", ["primary", "primary only", "column"])
def test_a_described_geometry_column_that_the_file_lacks_is_reported(
    tmp_path: Path, covering: bool, native: bool, described: str
) -> None:
    """A writer that drops the column can leave its metadata and its covering behind."""
    path = tmp_path / "a.parquet"
    write = assets.write_native_geoparquet if native else assets.write_geoparquet
    write(path)
    with pq.ParquetFile(path) as parquet:
        table = parquet.read()
    source = tmp_path / "source.parquet"
    assets.write_geoparquet(source, covering=covering)
    geo = json.loads((pq.read_schema(source).metadata or {})[b"geo"])
    stated = [-10, -10, -9, -9]  # no point of the file, so only a stale entry gives it
    if described != "primary only":
        geo["columns"]["gone"] = {**geo["columns"]["geometry"], "bbox": stated, "crs": None}
    if described != "column":
        geo["primary_column"] = "gone"
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        defects = check_geoparquet("data", files)
        read = geo_from_parquet(files)
    found = [d for d in defects if "'gone'" in d.message]
    assert [(d.rule_id, d.severity) for d in found] == [
        (DAT_GEOPARQUET_VERSION, Severity.WARNING if native else Severity.ERROR)
    ]
    if native:
        assert [d for d in defects if d.severity is Severity.ERROR] == []
    extent = [4.0, 50.0, 6.0, 52.0] if native or described == "column" else None
    assert read is not None
    assert (read.bbox, read.epsg) == (extent, 4326 if extent else None)


def test_one_partition_with_two_faults_counts_once(tmp_path: Path) -> None:
    root = _two_collections(tmp_path)

    def edit(geo: dict[str, Any]) -> None:
        geo["version"] = "1.0.0"
        geo["columns"]["gone"] = geo["columns"]["geometry"]

    _write(root / "vector-a" / "data.parquet", edit)
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: [d.pop("assets"), d.update({"partition:glob": "*.parquet"})],
    )
    (found,) = [f for f in _data_findings(root) if f.rule_id == DAT_GEOPARQUET_VERSION]
    assert "partition files fail" not in found.message
    assert "'1.0.0'" in found.message
    assert "'gone'" in found.message


def test_a_file_that_a_glob_matches_twice_counts_once(tmp_path: Path) -> None:
    root = _two_collections(tmp_path)
    nested = root / "vector-a" / "data" / "data"
    nested.mkdir(parents=True)
    for name in ("b.parquet", "c.parquet"):
        assets.write_geoparquet(nested / name, version="1.0.0")
    mutate_json(
        root / "vector-a" / "collection.json",
        lambda d: d.update({"partition:glob": "**/data/**/*.parquet"}),
    )
    (found,) = [f for f in _data_findings(root) if f.rule_id == DAT_GEOPARQUET_VERSION]
    assert found.message.startswith("2 of 2 partition files fail this check")


# --- two faults in one file ---------------------------------------------------


def _with_mirror(root: Path, edit: Callable[[pa.Table], pa.Table]) -> Path:
    """Collection ``mirrored``: a mirror of two items, in a file that an old writer made."""
    catalog = CatalogBuilder(root / "mirrored")
    asset = {"href": "./items.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["collection-mirror"]}
    collection = catalog.collection("scenes", assets={"items": asset})
    for name, (x, y) in zip("ab", assets.ordered_points(2), strict=True):
        point = {"type": "Point", "coordinates": [x, y]}
        when = {"datetime": "2024-01-01T00:00:00Z"}
        collection.item(name, geometry=point, bbox=[x, y, x, y], properties=when)
    path = catalog.write() / "scenes" / "items.parquet"
    assets.write_item_mirror(path, ["a", "b"], datetimes=["2024-01-01T00:00:00Z"] * 2)
    assets.edit_geo(path, lambda geo: geo.update(version="1.0.0"))
    pq.write_table(edit(pq.read_table(path)), path, compression="none")
    return catalog.root


def _column(name: str, values: pa.Array) -> Callable[[pa.Table], pa.Table]:
    return lambda table: table.set_column(table.schema.get_field_index(name), name, values)


def _box_with(name: str, values: pa.Array) -> Callable[[pa.Table], pa.Table]:
    """The box column with one more field, or another type for a corner."""

    def edit(table: pa.Table) -> pa.Table:
        box: Any = pa.chunked_array(table.column("bbox")).combine_chunks()
        fields = {**{corner: box.field(corner) for corner in _CORNERS}, name: values}
        leaves = pa.StructArray.from_arrays(list(fields.values()), names=list(fields))
        return _column("bbox", leaves)(table)

    return edit


_START = int(datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp())
_NANOSECONDS = pa.array([_START * 10**9 + 1] * 2, pa.timestamp("ns", tz="UTC"))
_NOT_UTF8 = pa.array([b"\xff", b"b"]).cast(pa.string(), safe=False)
#: A second fault in the mirror, and the columns that disagree with the items because of it.
_ODD_VALUES: dict[str, tuple[Callable[[pa.Table], pa.Table], list[str]]] = {
    "nanoseconds": (_column("datetime", _NANOSECONDS), []),
    "year-33658": (_column("datetime", pa.array([10**15] * 2, pa.timestamp("ms"))), ["datetime"]),
    "zone": (_column("datetime", pa.array([_START] * 2, pa.timestamp("s", tz="No/Where"))), []),
    "date": (_column("datetime", pa.array([2**31 - 1] * 2, pa.date32())), ["datetime"]),
    "id": (_column("id", _NOT_UTF8), ["the collection's items"]),
    "box-field": (_box_with("seen", _NANOSECONDS), []),
    "box-corner": (_box_with("xmin", _NANOSECONDS), ["bbox"]),
}


@pytest.mark.parametrize("name", _ODD_VALUES)
def test_an_odd_value_in_a_mirror_keeps_the_other_findings(tmp_path: Path, name: str) -> None:
    edit, wrong = _ODD_VALUES[name]
    found = _data_findings(_with_mirror(tmp_path, edit))
    rules = [f.rule_id for f in found]
    assert DAT_GEOPARQUET_VERSION in rules
    assert DAT_UNAVAILABLE not in rules
    messages = [f.message for f in found if f.rule_id == DAT_MIRROR]
    assert len(messages) == len(wrong)
    assert all(text in message for text, message in zip(wrong, messages, strict=True))


def test_a_mirror_comparison_that_raises_keeps_the_findings_around_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(mirror, "_mirror_field_defects", _explode)
    one_row = _with_mirror(tmp_path, lambda table: table.slice(0, 1))
    found = {f.rule_id: f for f in _data_findings(one_row)}
    assert {DAT_GEOPARQUET_VERSION, DAT_MIRROR} <= found.keys()
    assert found[DAT_UNAVAILABLE].severity is Severity.WARNING
    assert found[DAT_UNAVAILABLE].message == (
        "item mirror 'items' data validation could not run: odd file"
    )


#: Column values that Arrow stores and Python, or a check that expects another type, can refuse.
_ODD_COLUMNS: dict[str, pa.Array] = {
    "nanoseconds": _NANOSECONDS,
    "not UTF-8": _NOT_UTF8,
    "far": pa.array([10**15, None], pa.timestamp("ms", tz="No/Where")),
    "late": pa.array([2**31 - 1, 0], pa.date32()),
    "nested": pa.array(
        [[{"a": [10**18]}], None], pa.list_(pa.struct({"a": pa.list_(pa.duration("us"))}))
    ),
}


@given(
    route=st.sampled_from(["asset", "partition", "mirror"]),
    column=st.sampled_from(["odd", "id", "datetime", "bbox", "geometry"]),
    odd=st.none() | st.sampled_from(sorted(_ODD_COLUMNS)),
    slot=st.none() | st.sampled_from(_SLOTS),
    value=_JSON | _HUGE,
)
@example(route="mirror", column="datetime", odd="nanoseconds", slot=None, value=None)
@example(route="asset", column="odd", odd=None, slot="primary_column", value="x")
def test_a_second_fault_never_hides_the_first(
    route: str, column: str, odd: str | None, slot: str | None, value: Any
) -> None:
    """The file is uncompressed, has an old version, and declares a wrong size."""

    def edit(table: pa.Table) -> pa.Table:
        if odd is not None:
            index = table.schema.get_field_index(column)
            metadata = table.schema.metadata
            table = table.remove_column(index) if index >= 0 else table
            table = table.append_column(column, _ODD_COLUMNS[odd]).replace_schema_metadata(metadata)
        geo = json.loads((table.schema.metadata or {})[b"geo"])
        if slot is not None:
            _put(geo, slot, value)
        return table.replace_schema_metadata({b"geo": json.dumps(geo).encode()})

    with tempfile.TemporaryDirectory() as tmp:
        root = _with_mirror(Path(tmp), edit)
        document = root / "scenes" / "collection.json"
        if route == "partition":
            mutate_json(
                document, lambda d: [d.pop("assets"), d.update({"partition:glob": "./*.parquet"})]
            )
        else:
            roles = ["data" if route == "asset" else "collection-mirror"]
            mutate_json(
                document, lambda d: d["assets"]["items"].update({"file:size": 1, "roles": roles})
            )
        findings = [f for f in _data_findings(root) if f.object_id == "scenes"]
    first = {DAT_GEOPARQUET_VERSION, DAT_COMPRESSION} | (
        {DAT_SIZE} if route != "partition" else set()
    )
    assert first <= {f.rule_id for f in findings}
    # The same rule also reports a column that the file does not have.
    assert any("declares '1.0.0'" in f.message for f in findings)
