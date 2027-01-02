"""Unit tests for data scope: ``--data-scope local`` reads only the catalog's own assets.

In local scope the remote read is a sentinel that fails the test, so zero remote bytes is asserted.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import rashid_core.cli as cli_mod
import rashid_core.data.reader as reader_mod
from rashid_core import DataCoverage, Finding, RulesConfig, Severity, ValidationOptions, _store
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.cli import main
from rashid_core.data import Validator, validate_data
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import AssetReader, FilesystemHttpReader, LocalOnlyReader, Locator
from rashid_core.registry import check_ids
from rashid_core.report import LiveCoverage, Report
from rashid_core.runner import validate
from tests.conftest import VALID_MULTIHASH, CatalogBuilder

pytestmark = pytest.mark.unit

_REMOTE_HREF = "https://data.example.org/elevation.tif"
_REMOTE_BYTES = bytes(range(256)) * 8
_LOCAL_HREF = "./items.parquet"
_LOCAL_BYTES = b"PAR1" + b"y" * 200_000  # spans several 64 KiB chunks


def _mirror_assets() -> dict[str, Any]:
    """One asset in the tree, one on another host: a mirror in miniature."""
    return {
        "data": {
            "href": _LOCAL_HREF,
            "type": "application/vnd.apache.parquet",
            "roles": ["data"],
            "file:size": len(_LOCAL_BYTES),
            "file:checksum": VALID_MULTIHASH,
        },
        "elevation": {
            "href": _REMOTE_HREF,
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data"],
            "file:size": len(_REMOTE_BYTES),
            "file:checksum": VALID_MULTIHASH,
        },
    }


def _mirror_graph(catalog: CatalogBuilder) -> tuple[CatalogGraph, Node]:
    catalog.collection("roads").item("seg1", assets=_mirror_assets())
    graph = CatalogGraph.load(catalog.write())
    item = next(node for node in graph.iter("item"))
    (item.abs_path.parent / "items.parquet").write_bytes(_LOCAL_BYTES)
    return graph, item


def _streaming_validator(consumed: dict[str, int | None]) -> Validator:
    """Stream every asset the reader will hand over, recording the byte count.

    ``None`` records an href the reader refused, so a skipped asset differs from an empty one.
    """

    def check(node: Node, reader: AssetReader) -> list[DataDefect]:
        if node.kind != "item":
            return []  # the builder's collection assets are placeholders, not the mirror
        for asset in node.data.get("assets", {}).values():
            href = asset["href"]
            stream = reader.stream(node, href)
            consumed[href] = None if stream is None else sum(len(chunk) for chunk in stream)
        return []

    return check


def _stub_server(payload: bytes) -> Any:
    """A stand-in for the reader's remote stream that answers every URL with ``payload``."""

    def fake_stream(url: str) -> Iterator[bytes]:  # noqa: ARG001 - replacement HTTP stream accepts a URL
        yield payload

    return fake_stream


def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any outgoing request fail the test rather than merely be slow."""

    def refuse(url: str) -> None:
        raise AssertionError(f"the reader reached the network: {url}")

    # Every remote read resolves its URL through _store._locate first.
    monkeypatch.setattr(_store, "_locate", refuse)


# --- LocalOnlyReader --------------------------------------------------------


def test_local_only_reader_resolves_assets_in_the_tree(catalog: CatalogBuilder) -> None:
    graph, item = _mirror_graph(catalog)

    located = LocalOnlyReader(graph).locate(item, _LOCAL_HREF)

    assert located == FilesystemHttpReader(graph).locate(item, _LOCAL_HREF)
    assert located == Locator(is_remote=False, source=str(item.abs_path.parent / "items.parquet"))


def test_local_only_reader_streams_local_bytes(catalog: CatalogBuilder) -> None:
    graph, item = _mirror_graph(catalog)

    stream = LocalOnlyReader(graph).stream(item, _LOCAL_HREF)

    assert stream is not None
    assert b"".join(stream) == _LOCAL_BYTES


def test_local_only_reader_drops_remote_hrefs(catalog: CatalogBuilder) -> None:
    graph, item = _mirror_graph(catalog)
    # The default reader locates it, so None here is the scope, not the href.
    assert FilesystemHttpReader(graph).locate(item, _REMOTE_HREF) is not None

    reader = LocalOnlyReader(graph)

    assert reader.locate(item, _REMOTE_HREF) is None
    assert reader.stream(item, _REMOTE_HREF) is None


@pytest.mark.parametrize(
    "href", ["s3://bucket/x.parquet", "http://insecure/x.parquet", "", "../escape.parquet"]
)
def test_local_only_reader_refuses_what_the_default_refuses(
    catalog: CatalogBuilder, href: str
) -> None:
    graph, item = _mirror_graph(catalog)
    reader = LocalOnlyReader(graph)

    assert reader.locate(item, href) is None
    assert reader.stream(item, href) is None


def test_local_only_reader_is_an_asset_reader(catalog: CatalogBuilder) -> None:
    """The protocol is what the validators are typed against."""
    graph, _item = _mirror_graph(catalog)
    reader: AssetReader = LocalOnlyReader(graph)
    assert reader is not None


# --- validate_data(reader_factory=...) --------------------------------------


def test_local_scope_consumes_zero_remote_bytes(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, _item = _mirror_graph(catalog)
    _no_network(monkeypatch)
    consumed: dict[str, int | None] = {}

    findings = validate_data(graph, _streaming_validator(consumed), reader_factory=LocalOnlyReader)

    assert findings == []
    assert consumed == {_LOCAL_HREF: len(_LOCAL_BYTES), _REMOTE_HREF: None}


def test_default_scope_still_reads_remote_assets(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, _item = _mirror_graph(catalog)
    monkeypatch.setattr(reader_mod, "_http_stream", _stub_server(_REMOTE_BYTES))
    consumed: dict[str, int | None] = {}

    validate_data(graph, _streaming_validator(consumed))

    assert consumed == {_LOCAL_HREF: len(_LOCAL_BYTES), _REMOTE_HREF: len(_REMOTE_BYTES)}


def test_explicit_default_factory_matches_the_default(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph, _item = _mirror_graph(catalog)
    monkeypatch.setattr(reader_mod, "_http_stream", _stub_server(_REMOTE_BYTES))
    passed: dict[str, int | None] = {}
    omitted: dict[str, int | None] = {}

    validate_data(graph, _streaming_validator(passed), reader_factory=FilesystemHttpReader)
    validate_data(graph, _streaming_validator(omitted))

    assert passed == omitted


# --- runner threading -------------------------------------------------------


def _reader_recorder(seen: list[str]) -> Validator:
    """Record whether the reader the validator gets would read a remote asset.

    The reader arrives behind a wrapper, so its answer, not its class, shows which factory built it.
    """

    def check(node: Node, reader: AssetReader) -> list[DataDefect]:
        located = reader.locate(node, _REMOTE_HREF)
        seen.append("remote" if located is not None else "local only")
        return []

    return check


def test_runner_threads_the_factory_through(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("seg1")
    root = catalog.write()
    seen: list[str] = []

    validate(
        root,
        options=ValidationOptions(
            structural=False,
            data_validator=_reader_recorder(seen),
            data_reader_factory=LocalOnlyReader,
        ),
    )

    assert set(seen) == {"local only"}


def test_runner_defaults_to_the_filesystem_http_reader(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("seg1")
    root = catalog.write()
    seen: list[str] = []

    validate(
        root, options=ValidationOptions(structural=False, data_validator=_reader_recorder(seen))
    )

    assert set(seen) == {"remote"}


# --- the CLI option ---------------------------------------------------------


def _capture_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record what the CLI asks the runner for, without running a pass."""
    captured: dict[str, Any] = {}

    def fake_validate(catalog_path: Path | str, *, options: ValidationOptions) -> Report:  # noqa: ARG001 - CLI runner callback accepts a catalog path and options
        captured.update(vars(options))
        return Report(findings=[])

    monkeypatch.setattr(cli_mod, "validate", fake_validate)
    return captured


def test_cli_local_scope_asks_for_the_local_only_reader(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    captured = _capture_kwargs(monkeypatch)

    result = CliRunner().invoke(main, ["check", "--data-scope", "local", str(root)])

    assert result.exit_code == 0
    assert captured["data_reader_factory"] is LocalOnlyReader
    assert captured["data"] is True


def test_cli_default_scope_changes_nothing(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    captured = _capture_kwargs(monkeypatch)

    CliRunner().invoke(main, ["check", str(root)])
    default = dict(captured)
    captured.clear()
    CliRunner().invoke(main, ["check", "--data-scope", "all", str(root)])

    assert captured == default
    assert default["data_reader_factory"] is None


def test_cli_local_scope_conflicts_with_no_data(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    result = CliRunner().invoke(main, ["check", "--data-scope", "local", "--no-data", str(root)])

    assert result.exit_code == 2
    assert "opposite things" in result.output


def test_cli_rejects_an_unknown_scope(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    result = CliRunner().invoke(main, ["check", "--data-scope", "mirror", str(root)])

    assert result.exit_code == 2


# --- what the report says about files that were left out --------------------

_UNVERIFIED = "so their sizes, checksums, and formats are not verified"
_SIZES = "COG, Parquet, PMTiles, and COPC assets on the publish host"
_ADD_LIVE = f"{_UNVERIFIED}. Add --live to compare the sizes of {_SIZES} without a download."
_WITH_LIVE = f"{_UNVERIFIED}, except the sizes that --live compares: those of {_SIZES}."
_NO_DATA = "Not checked: --no-data skipped the files, "
_LOCAL = "Not checked: 2 remote asset(s) were not read, "
_GLOBS = "the files of 1 remote partition:glob value(s)"


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(
    ("data", "line"),
    [
        (DataCoverage(), _NO_DATA),
        (DataCoverage("local", 2), _LOCAL),
        (
            DataCoverage("local", 2, 1),
            f"Not checked: 2 remote asset(s) and {_GLOBS} were not read, ",
        ),
        (DataCoverage("local", 0, 1), f"Not checked: {_GLOBS} were not read, "),
        (DataCoverage("local", 0), None),
        (DataCoverage("all", 0), None),
    ],
)
def test_the_text_report_says_what_was_not_checked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    data: DataCoverage,
    line: str | None,
    live: bool,
) -> None:
    coverage = LiveCoverage() if live else None
    for findings in ([], [Finding("PTL-AST-003", Severity.INFO, "x", "catalog.json")]):
        report = Report(findings, 2, passes=("metadata",), live=coverage, data=data)
        monkeypatch.setattr(cli_mod, "validate", lambda *_args, found=report, **_options: found)
        lines = CliRunner().invoke(main, ["check", str(tmp_path)]).output.splitlines()
        shown = [text for text in lines if text.startswith("Not checked:")]
        assert shown == ([] if line is None else [line + (_WITH_LIVE if live else _ADD_LIVE)])
        if shown:
            above = lines[lines.index(shown[0]) - 1]
            assert above.startswith("0 error(s)" if findings else "OK: 2 files checked")


def test_a_catalog_that_rashid_cannot_read_gets_no_line(tmp_path: Path) -> None:
    result = CliRunner().invoke(main, ["check", "--no-data", str(tmp_path)])
    assert "PTL-GEN-000" in result.output
    assert "Not checked:" not in result.output


def _with_remote_data(catalog: CatalogBuilder) -> Path:
    """Two remote assets, one of them in a bucket, a local file, and two partition globs."""
    hosted = {"roles": ["data"], "type": "text/csv"}
    assets = {
        "https": {**hosted, "href": "https://example.com/a.csv"},
        "bucket": {
            **hosted,
            "href": "s3://bucket/b.csv",
            "alternate": {"https": {"href": "https://example.com/b.csv"}},
        },
        "local": {**hosted, "href": "./local.csv"},
    }
    catalog.collection("roads", assets=assets, **{"partition:glob": "s3://bucket/data/*.parquet"})
    catalog.collection("rivers", assets={}, **{"partition:glob": "./data/*.parquet"})
    return catalog.write()


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"data": False}, DataCoverage("none", None)),
        ({"data_reader_factory": LocalOnlyReader}, DataCoverage("local", 2, 1)),
        ({"data_validator": lambda _node, _reader: []}, DataCoverage(None, None)),
        ({"data_reader_factory": partial(LocalOnlyReader)}, DataCoverage(None, None)),
        (
            {"data_validator": lambda _n, _r: [], "data_reader_factory": LocalOnlyReader},
            DataCoverage(None, None),
        ),
    ],
)
def test_the_report_states_the_scope_that_is_known(
    catalog: CatalogBuilder, options: dict[str, Any], expected: DataCoverage
) -> None:
    report = validate(_with_remote_data(catalog), options=ValidationOptions(**options))
    assert report.data == expected


def test_a_full_run_left_nothing_unread(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    assert validate(root).data == DataCoverage("all", 0)
    disabled = RulesConfig(disabled=check_ids("data"))
    assert validate(root, options=ValidationOptions(config=disabled)).data == DataCoverage()


def test_what_was_not_checked_does_not_change_the_result(catalog: CatalogBuilder) -> None:
    root = str(_with_remote_data(catalog))
    result = CliRunner().invoke(main, ["check", "--json", "--data-scope", "local", root])
    report = json.loads(result.stdout)
    assert report["data"] == {"scope": "local", "unread_remote_assets": 2}
    assert report["passed"] is (report["error_count"] == 0)
    assert result.exit_code == (0 if report["passed"] else 1)


def test_help_gives_the_reason_for_no_partial_check() -> None:
    text = " ".join(CliRunner().invoke(main, ["check", "--help"]).output.split())
    assert "There is no partial check, because a checksum needs every byte of the file." in text
    assert "use local with --live" in text
