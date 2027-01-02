"""Unit tests for the data pass wiring, with a fake validator and no bytes read.

``test_data_checks`` and ``test_data_catalog`` cover the byte-reading and geospatial stack.
"""

from __future__ import annotations

import builtins
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

import rashid_core.data as data_pass
from rashid_core import ValidationOptions
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.config import RulesConfig
from rashid_core.data import validate_data
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import AssetReader, Locator
from rashid_core.ids import (
    DAT_CHECKSUM,
    DAT_CLASS_COLORS,
    DAT_COG,
    DAT_COG_STATS,
    DAT_COLUMN_CLASH,
    DAT_COLUMN_DESCRIPTIONS,
    DAT_COLUMN_SCHEMA,
    DAT_COMPRESSION,
    DAT_CONSISTENCY,
    DAT_FORMAT,
    DAT_GEO_BBOX,
    DAT_GEO_KEYS,
    DAT_GEOPARQUET_VERSION,
    DAT_MIRROR,
    DAT_NATIVE_CRS,
    DAT_ORDERING,
    DAT_OVERVIEW_FORMAT,
    DAT_OVERVIEWS,
    DAT_PARTITION_SCHEMA,
    DAT_RASTER_BASE,
    DAT_ROWGROUP_SIZE,
    DAT_ROWGROUP_STATS,
    DAT_SCENE_MASK,
    DAT_SIZE,
    DAT_STORAGE_SCHEME,
    DAT_TABULAR,
    DAT_TILE_SIZE,
    DAT_UNAVAILABLE,
    DAT_VALID_PERCENT,
    DAT_VECTOR_COLUMNS,
    MIR_LAYOUT,
    ZAR_ASSET,
    ZAR_AXIS_ORDER,
    ZAR_CHUNK_SIZE,
    ZAR_CODECS,
    ZAR_CONVENTIONS,
    ZAR_CRS,
    ZAR_DISPLAY_RANGE,
    ZAR_LAYOUT_FIELDS,
    ZAR_LEVEL_STEP,
    ZAR_NODATA,
    ZAR_NONSPATIAL_CHUNK,
    ZAR_PYRAMID,
    ZAR_READ_AMPLIFICATION,
    ZAR_ROW_MAJOR,
    ZAR_SHAPE,
    ZAR_SHARD_SPAN,
    ZAR_STORE_VERSION,
    ZAR_TRANSFORM,
    ZAR_VARIABLES,
)
from rashid_core.model import Severity
from rashid_core.runner import validate
from tests.conftest import CatalogBuilder, table_columns

pytestmark = pytest.mark.unit


def _graph(catalog: CatalogBuilder) -> CatalogGraph:
    catalog.collection("roads").item("seg1")
    return CatalogGraph.load(catalog.write())


def _defect_on_items(
    rule_id: str = DAT_CHECKSUM, field: str | None = "file:checksum"
) -> data_pass.Validator:
    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.kind != "item":
            return []
        return [DataDefect(rule_id, Severity.ERROR, "asset 'data' bytes diverge", "data", field)]

    return check


def test_defect_maps_to_finding(catalog: CatalogBuilder) -> None:
    graph = _graph(catalog)

    findings = validate_data(graph, _defect_on_items())

    assert len(findings) == 1
    finding = findings[0]
    assert finding.rule_id == DAT_CHECKSUM
    assert finding.severity is Severity.ERROR
    assert finding.object_id == "seg1"
    assert finding.json_pointer == "/assets/data/file:checksum"
    assert finding.path.endswith("seg1.json")


def test_defect_without_field_points_at_asset(catalog: CatalogBuilder) -> None:
    findings = validate_data(_graph(catalog), _defect_on_items(DAT_CONSISTENCY, field=None))

    assert findings[0].json_pointer == "/assets/data"


@dataclass
class _NoOpValidator:
    seen: list[Node] = field(default_factory=list)

    def __call__(self, node: Node, _reader: AssetReader) -> list[DataDefect]:
        self.seen.append(node)
        return []


def test_no_defects_is_clean(catalog: CatalogBuilder) -> None:
    assert validate_data(_graph(catalog), _NoOpValidator()) == []


def test_systemic_failure_reported_once(catalog: CatalogBuilder) -> None:
    def boom(_node: Node, _reader: AssetReader) -> list[DataDefect]:
        raise RuntimeError("reader exploded")

    findings = validate_data(_graph(catalog), boom)

    assert len(findings) == 1
    assert findings[0].rule_id == DAT_UNAVAILABLE
    assert findings[0].severity is Severity.WARNING
    assert "reader exploded" in findings[0].message


def _items_graph(catalog: CatalogBuilder, count: int) -> CatalogGraph:
    collection = catalog.collection("roads")
    for i in range(count):
        collection.item(f"seg{i}")
    return CatalogGraph.load(catalog.write())


def _flag(node: Node) -> list[DataDefect]:
    return [DataDefect(DAT_CHECKSUM, Severity.ERROR, f"{node.id} diverges", "data")]


def test_findings_keep_catalog_order_when_objects_finish_out_of_order(
    catalog: CatalogBuilder,
) -> None:
    """The first object waits for the last one, so the pool must run them at once.

    A serial loop blocks until the wait times out, which fails the test rather than hanging it.
    """
    graph = _items_graph(catalog, 6)
    last_done = threading.Event()

    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.id == "seg0" and not last_done.wait(timeout=10):
            raise AssertionError("seg5 never ran while seg0 waited")
        if node.id == "seg5":
            last_done.set()
        return _flag(node) if node.kind == "item" else []

    findings = validate_data(graph, check)

    assert [f.object_id for f in findings] == [f"seg{i}" for i in range(6)]


class _HrefReader:
    """Locates ``remote.tif`` as an https URL and ``local.tif`` as a file."""

    def locate(self, node: Node, href: str) -> Locator | None:
        if href == "remote.tif":
            return Locator(is_remote=True, source="https://example.org/remote.tif")
        if href == "local.tif":
            return Locator(is_remote=False, source="/nowhere/local.tif")
        return None

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        return None


def test_objects_with_a_remote_asset_run_on_the_remote_pool(catalog: CatalogBuilder) -> None:
    roads = catalog.collection("roads")
    roads.item("far", assets={"data": {"href": "remote.tif"}})
    roads.item("near", assets={"data": {"href": "local.tif"}})
    roads.item("both", assets={"a": {"href": "local.tif"}, "b": {"href": "remote.tif"}})
    roads.item("bare")
    graph = CatalogGraph.load(catalog.write())
    pools: dict[str | None, str] = {}

    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        pools[node.id] = threading.current_thread().name.rsplit("_", 1)[0]
        return []

    validate_data(graph, check, reader_factory=lambda graph: _HrefReader())

    assert pools == {
        "roads": "data-local",
        "far": "data-remote",
        "near": "data-local",
        "both": "data-remote",
        "bare": "data-local",
    }


def test_a_reader_that_fails_to_locate_is_reported_once(catalog: CatalogBuilder) -> None:
    """Choosing a pool must not raise what the validator would report."""
    catalog.collection("roads").item("seg1", assets={"data": {"href": "x.tif"}})
    graph = CatalogGraph.load(catalog.write())

    class Broken(_HrefReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            raise OSError("cannot resolve")

    def check(node: Node, reader: AssetReader) -> list[DataDefect]:
        for asset in node.data.get("assets", {}).values():
            reader.locate(node, asset["href"])
        return []

    findings = validate_data(graph, check, reader_factory=lambda graph: Broken())

    assert [f.rule_id for f in findings] == [DAT_UNAVAILABLE]
    assert "cannot resolve" in findings[0].message


def test_systemic_failure_returns_without_waiting_on_running_objects(
    catalog: CatalogBuilder,
) -> None:
    """A failure is reported at once, not after every object in flight finishes."""
    graph = _items_graph(catalog, 2)
    release = threading.Event()

    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.id == "seg0":
            raise RuntimeError("reader exploded")
        if node.id == "seg1":
            release.wait(timeout=30)
        return []

    started = time.monotonic()
    try:
        findings = validate_data(graph, check)
    finally:
        release.set()

    assert time.monotonic() - started < 10
    assert [f.rule_id for f in findings] == [DAT_UNAVAILABLE]


class _EndlessReader(_HrefReader):
    """Streams chunks forever, as a multi-gigabyte asset seems to a checksum."""

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        def chunks() -> Iterator[bytes]:
            while True:
                yield b"x" * 1024

        return chunks()


def test_systemic_failure_stops_a_running_stream(catalog: CatalogBuilder) -> None:
    """An object still streaming stops at its next chunk once the pass returns.

    Pool threads are not daemons, so a stream that ran on would hold the process open at exit.
    """
    graph = _items_graph(catalog, 2)
    streaming = threading.Event()
    stopped: list[BaseException] = []
    done = threading.Event()

    def check(node: Node, reader: AssetReader) -> list[DataDefect]:
        if node.id == "seg0":
            streaming.wait(timeout=10)
            raise RuntimeError("reader exploded")
        if node.id == "seg1":
            stream = reader.stream(node, "remote.tif")
            assert stream is not None
            try:
                for _chunk in stream:
                    streaming.set()
            except BaseException as exc:
                stopped.append(exc)
                raise
            finally:
                done.set()
        return []

    findings = validate_data(graph, check, reader_factory=lambda graph: _EndlessReader())

    assert [f.rule_id for f in findings] == [DAT_UNAVAILABLE]
    assert done.wait(timeout=10), "the stream ran on after the pass returned"
    assert "ended" in str(stopped[0])


def test_systemic_failure_keeps_earlier_findings_and_drops_later_ones(
    catalog: CatalogBuilder,
) -> None:
    graph = _items_graph(catalog, 3)

    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.id == "seg1":
            raise RuntimeError("reader exploded")
        return _flag(node) if node.kind == "item" else []

    findings = validate_data(graph, check)

    assert [(f.rule_id, f.object_id) for f in findings] == [
        (DAT_CHECKSUM, "seg0"),
        (DAT_UNAVAILABLE, None),
    ]


def test_missing_geospatial_stack_downgrades_to_warning(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_import = builtins.__import__
    attempts = []

    def no_formats(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "rashid_core.data.formats":
            attempts.append(name)
            raise ImportError("No module named 'pyarrow'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_formats)
    asset = {
        "href": "./wrong.bin",
        "type": "application/vnd.apache.parquet",
        "roles": ["data"],
        "table:columns": [{"name": "value", "type": "int64"}],
        "file:size": 999,
        "file:checksum": "1220" + "00" * 32,
    }
    store = {"href": "./store", "type": "application/vnd.zarr; version=3"}
    collection = catalog.collection("roads", assets={"bad": asset, "zarr": store})
    collection.item(
        "seg1",
        assets={
            "bad": {**asset, "href": "../wrong.bin"},
            "zarr": {**store, "href": "../store"},
        },
    )
    catalog.collection("empty", **table_columns([{"name": "value", "type": "int64"}]))
    root = catalog.write()
    (root / "roads/wrong.bin").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "roads/store").mkdir()
    (root / "roads/store/.zgroup").write_text('{"zarr_format": 2}')

    findings = validate_data(CatalogGraph.load(root))

    assert attempts == ["rashid_core.data.formats"]
    warnings = [
        f for f in findings if f.rule_id == DAT_UNAVAILABLE and f.severity is Severity.WARNING
    ]
    assert len(warnings) == 1
    assert "geospatial checks skipped" in warnings[0].message
    for instruction in (
        "pyarrow",
        "rasterio",
        "rio-cogeo",
        "pyproj",
        "shapely",
        "rashid-core[data]",
        "or rashid",
        "--no-data",
        "ValidationOptions(data=False)",
    ):
        assert instruction in warnings[0].message
    for object_id in ("roads", "seg1"):
        assert [f.rule_id for f in findings if f.object_id == object_id] == [
            DAT_CHECKSUM,
            DAT_SIZE,
            DAT_FORMAT,
            DAT_COLUMN_DESCRIPTIONS,
            ZAR_STORE_VERSION,
        ]

    assert [f.rule_id for f in findings if f.object_id == "empty"] == [DAT_COLUMN_DESCRIPTIONS]


def test_data_pass_surfaces_by_default(catalog: CatalogBuilder) -> None:
    """The data pass is on by default; an injected defect surfaces without data=True."""
    root = _graph(catalog).root_path
    report = validate(root, options=ValidationOptions(data_validator=_defect_on_items()))
    assert any(f.rule_id == DAT_CHECKSUM for f in report.findings)


def test_disabling_one_rule_silences_only_it(catalog: CatalogBuilder) -> None:
    graph_root = _graph(catalog).root_path

    def two_defects(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.kind != "item":
            return []
        return [
            DataDefect(DAT_CHECKSUM, Severity.ERROR, "checksum", "data", "file:checksum"),
            DataDefect(DAT_SIZE, Severity.ERROR, "size", "data", "file:size"),
        ]

    report = validate(
        graph_root,
        options=ValidationOptions(
            config=RulesConfig(disabled=frozenset({DAT_SIZE})),
            data=True,
            data_validator=two_defects,
        ),
    )
    ids = {f.rule_id for f in report.findings}
    assert DAT_CHECKSUM in ids
    assert DAT_SIZE not in ids


def test_disabling_all_rules_skips_pass(catalog: CatalogBuilder) -> None:
    """Every rule the pass can emit, named one by one, must skip it.

    The pass also runs the Zarr store checks and the mirror layout check, so three id families.
    """
    graph_root = _graph(catalog).root_path
    validator = _NoOpValidator()

    all_ids = frozenset(
        {
            ZAR_ASSET,
            ZAR_AXIS_ORDER,
            ZAR_CHUNK_SIZE,
            ZAR_CODECS,
            ZAR_CONVENTIONS,
            ZAR_CRS,
            ZAR_DISPLAY_RANGE,
            ZAR_LAYOUT_FIELDS,
            ZAR_LEVEL_STEP,
            ZAR_NODATA,
            ZAR_NONSPATIAL_CHUNK,
            ZAR_PYRAMID,
            ZAR_READ_AMPLIFICATION,
            ZAR_ROW_MAJOR,
            ZAR_SHAPE,
            ZAR_SHARD_SPAN,
            ZAR_STORE_VERSION,
            ZAR_TRANSFORM,
            ZAR_VARIABLES,
            DAT_CHECKSUM,
            DAT_CLASS_COLORS,
            DAT_COLUMN_CLASH,
            DAT_GEO_KEYS,
            DAT_SIZE,
            DAT_STORAGE_SCHEME,
            DAT_FORMAT,
            DAT_COLUMN_SCHEMA,
            DAT_COMPRESSION,
            DAT_GEO_BBOX,
            DAT_COG,
            DAT_CONSISTENCY,
            DAT_ORDERING,
            DAT_ROWGROUP_STATS,
            DAT_ROWGROUP_SIZE,
            DAT_COG_STATS,
            DAT_VALID_PERCENT,
            DAT_OVERVIEWS,
            DAT_GEOPARQUET_VERSION,
            DAT_TILE_SIZE,
            DAT_PARTITION_SCHEMA,
            DAT_RASTER_BASE,
            DAT_TABULAR,
            DAT_MIRROR,
            DAT_VECTOR_COLUMNS,
            DAT_OVERVIEW_FORMAT,
            DAT_SCENE_MASK,
            DAT_COLUMN_DESCRIPTIONS,
            DAT_NATIVE_CRS,
            MIR_LAYOUT,
        }
    )
    validate(
        graph_root,
        options=ValidationOptions(
            config=RulesConfig(disabled=all_ids), data=True, data_validator=validator
        ),
    )

    assert validator.seen == []


def test_parse_error_nodes_are_skipped(catalog: CatalogBuilder) -> None:
    root = _graph(catalog).root_path
    # Corrupt the collection JSON so its node carries a parse_error.
    (root / "roads" / "collection.json").write_text("{ not json", encoding="utf-8")
    graph = CatalogGraph.load(root)

    validator = _NoOpValidator()
    validate_data(graph, validator)
    assert "unknown" not in [node.kind for node in validator.seen]


def test_defect_with_explicit_pointer_keeps_it(catalog: CatalogBuilder) -> None:
    # Node-level defects (the partition-schema check) bind to no asset and
    # carry their own pointer instead of the /assets/<key> construction.
    def check(node: Node, _reader: AssetReader) -> list[DataDefect]:
        if node.kind != "collection":
            return []
        return [
            DataDefect(
                DAT_PARTITION_SCHEMA,
                Severity.ERROR,
                "partition schemas diverge",
                "",
                json_pointer="/partition:glob",
            )
        ]

    findings = validate_data(_graph(catalog), check)

    assert len(findings) == 1
    assert findings[0].rule_id == DAT_PARTITION_SCHEMA
    assert findings[0].json_pointer == "/partition:glob"


def test_data_pass_runs_by_default(catalog: CatalogBuilder) -> None:
    """Byte verification is the default; no data=True opt-in required."""
    catalog.collection("roads")
    root = catalog.write()
    validator = _NoOpValidator()

    validate(root, options=ValidationOptions(structural=False, data_validator=validator))
    assert validator.seen, "the data pass did not run under the default configuration"


def test_data_false_skips_the_pass(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    validator = _NoOpValidator()

    validate(
        root, options=ValidationOptions(structural=False, data=False, data_validator=validator)
    )
    assert validator.seen == []
