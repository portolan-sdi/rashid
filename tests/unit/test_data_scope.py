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
from rashid_core.report import LiveCoverage, NotChecked, Report
from rashid_core.rule import Rule
from rashid_core.runner import validate
from tests.conftest import VALID_MULTIHASH, CatalogBuilder, mutate_json
from tests.unit.test_remote import DirFetcher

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

_SIZES = "the sizes of the COG, Parquet, PMTiles, and COPC assets on the publish host"
_ADD_LIVE = f" Add --live to compare {_SIZES} without a download."
_WITH_LIVE = f" --live compares only {_SIZES}."


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(
    ("left_out", "expected"),
    [
        ([], []),
        (
            [NotChecked("assets", 3, "no_data")],
            [("the files of 3 assets, because --no-data skips them.", True)],
        ),
        (
            [
                NotChecked("remote_assets", 1, "local_scope"),
                NotChecked("remote_partition_globs", 2, "local_scope"),
                NotChecked("files", 1, "absent"),
            ],
            [
                (
                    "1 remote asset and the files of 2 remote partition:glob values,"
                    " because --data-scope local reads only local files.",
                    True,
                ),
                ("1 file that the catalog directory does not have.", False),
            ],
        ),
        (
            [NotChecked("rules", 2, "disabled", ("PTL-AST-010", "PTL-TTL-002"))],
            [
                (
                    "2 rules (PTL-AST-010, PTL-TTL-002), because the configuration disables"
                    " the checks.",
                    False,
                )
            ],
        ),
    ],
)
def test_the_text_report_says_what_was_not_checked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    left_out: list[NotChecked],
    expected: list[tuple[str, bool]],
    live: bool,
) -> None:
    """One line for each reason, below the totals, and a word on --live for files on a host."""
    coverage = LiveCoverage() if live else None
    for findings in ([], [Finding("PTL-AST-003", Severity.INFO, "x", "catalog.json")]):
        report = Report(findings, 2, passes=("metadata",), live=coverage, not_checked=left_out)
        monkeypatch.setattr(cli_mod, "validate", lambda *_args, found=report, **_options: found)
        lines = CliRunner().invoke(main, ["check", str(tmp_path)]).output.splitlines()
        shown = [text for text in lines if text.startswith("Not checked:")]
        ends = {True: _WITH_LIVE if live else _ADD_LIVE, False: ""}
        assert shown == [f"Not checked: {text}{ends[hosted]}" for text, hosted in expected]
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


_ABSENT = ("files", 1, "absent")


@pytest.mark.parametrize(
    ("options", "scope", "left_out"),
    [
        (
            {"data": False},
            "none",
            [("assets", 3, "no_data"), ("partition_globs", 2, "no_data"), _ABSENT],
        ),
        (
            {"data_reader_factory": LocalOnlyReader},
            "local",
            [
                ("remote_assets", 2, "local_scope"),
                ("remote_partition_globs", 1, "local_scope"),
                _ABSENT,
            ],
        ),
        ({"data_validator": lambda _node, _reader: []}, None, [_ABSENT]),
        ({"data_reader_factory": partial(LocalOnlyReader)}, None, [_ABSENT]),
        (
            {"data_validator": lambda _n, _r: [], "data_reader_factory": LocalOnlyReader},
            None,
            [_ABSENT],
        ),
    ],
)
def test_the_report_states_the_scope_that_is_known(
    catalog: CatalogBuilder,
    options: dict[str, Any],
    scope: str | None,
    left_out: list[tuple[str, int, str]],
) -> None:
    report = validate(_with_remote_data(catalog), options=ValidationOptions(**options))
    assert report.data == DataCoverage(scope)
    assert report.not_checked == [NotChecked(*entry) for entry in left_out]


def test_a_full_run_left_nothing_unread(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={})
    report = validate(catalog.write())
    assert report.data == DataCoverage("all")
    assert report.not_checked == []


def test_the_report_counts_the_schemas_that_an_option_skips(catalog: CatalogBuilder) -> None:
    extension = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
    for name in ("roads", "parks"):
        catalog.collection(name, assets={})
    root = catalog.write()
    for path in root.glob("*/collection.json"):
        mutate_json(path, lambda data: data["stac_extensions"].append(extension))
    arguments = ["check", str(root), "--no-structural", "--no-extensions"]
    output = CliRunner().invoke(main, arguments).output
    assert "Not checked: the STAC schemas of 3 objects, because --no-structural skips" in output
    assert "Not checked: 1 extension schema, because --no-extensions skips" in output
    entries = json.loads(CliRunner().invoke(main, [*arguments, "--json"]).output)["not_checked"]
    assert {(entry["what"], entry["count"], entry["reason"]) for entry in entries} == {
        ("objects", 3, "no_structural"),
        ("extension_schemas", 1, "no_extensions"),
    }


def test_the_report_names_the_rules_that_the_configuration_disables(
    catalog: CatalogBuilder,
) -> None:
    """An id that no check has leaves nothing out."""
    catalog.collection("roads", assets={"a": {"href": "./a.csv", "roles": ["data"]}})
    root = catalog.write()
    (root / "roads" / "a.csv").write_text("x", encoding="utf-8")
    some = RulesConfig(disabled=frozenset({"PTL-TTL-002", "PTL-AST-010", "RULE-0001"}))
    report = validate(root, options=ValidationOptions(config=some))
    assert report.not_checked == [
        NotChecked("rules", 2, "disabled", ("PTL-AST-010", "PTL-TTL-002"))
    ]
    data = check_ids("data")
    report = validate(root, options=ValidationOptions(config=RulesConfig(disabled=data)))
    assert report.data == DataCoverage("none")
    assert report.not_checked == [
        NotChecked("assets", 1, "disabled"),
        NotChecked("rules", len(data), "disabled", tuple(sorted(data))),
    ]


def test_a_rule_that_runs_although_it_is_disabled_is_not_left_out(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={})
    root = catalog.write()
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    config = RulesConfig(disabled=frozenset({"PTL-GEN-001", "PTL-STR-000", "PTL-TTL-002"}))
    report = validate(root, options=ValidationOptions(config=config))
    assert "PTL-GEN-001" in {finding.rule_id for finding in report.findings}
    assert report.not_checked == [NotChecked("rules", 1, "disabled", ("PTL-TTL-002",))]


def test_a_disabled_rule_of_the_caller_is_left_out(catalog: CatalogBuilder) -> None:
    class Custom(Rule):
        id = "ACME-001"
        kinds = ("catalog",)

    config = RulesConfig(disabled=frozenset({"ACME-001", "ACME-002"}))
    report = validate(catalog.write(), options=ValidationOptions(config=config, rules=[Custom()]))
    assert report.not_checked == [NotChecked("rules", 1, "disabled", ("ACME-001",))]


@pytest.mark.parametrize(
    ("hrefs", "count"),
    [
        (["./.hidden/a.csv"], 0),
        (["./gone.csv", "./gone.csv", "../roads/gone.csv"], 1),
        (["../../outside.csv", "../x/../../outside.csv"], 1),
        (["./collection.json", "", "./a b.csv", "https://example.com/a.csv"], 0),
    ],
)
def test_each_absent_file_counts_once(
    catalog: CatalogBuilder, hrefs: list[str], count: int
) -> None:
    assets = {f"a{i}": {"href": href, "roles": ["data"]} for i, href in enumerate(hrefs)}
    catalog.collection("roads", assets=assets)
    root = catalog.write()
    (root / "roads" / ".hidden").mkdir()
    (root / "roads" / ".hidden" / "a.csv").write_text("x", encoding="utf-8")
    options = ValidationOptions(data_validator=lambda _node, _reader: [])
    found = validate(root, options=options).not_checked
    assert found == ([NotChecked("files", count, "absent")] if count else [])


def test_a_crawl_has_no_absent_local_files(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"a": {"href": "./gone.csv", "roles": ["data"]}})
    options = ValidationOptions(data=False, live=False, fetcher=DirFetcher(catalog.write()))
    report = validate("https://data.example.org/cat/catalog.json", options=options)
    assert report.not_checked == [NotChecked("assets", 1, "no_data")]


def test_what_was_not_checked_does_not_change_the_result(catalog: CatalogBuilder) -> None:
    root = str(_with_remote_data(catalog))
    result = CliRunner().invoke(main, ["check", "--json", "--data-scope", "local", root])
    report = json.loads(result.stdout)
    assert report["data"] == {"scope": "local"}
    assert report["not_checked"][0] == {
        "what": "remote_assets",
        "count": 2,
        "reason": "local_scope",
        "names": [],
        "total": None,
    }
    assert report["passed"] is (report["error_count"] == 0)
    assert result.exit_code == (0 if report["passed"] else 1)


def test_help_gives_the_reason_for_no_partial_check() -> None:
    text = " ".join(CliRunner().invoke(main, ["check", "--help"]).output.split())
    assert "There is no partial check, because a checksum needs every byte of the file." in text
    assert "use local with --live" in text
