"""An asset whose local file is absent is named once, and changes no verdict."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import validate_data
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import FilesystemHttpReader, LocalOnlyReader, Locator
from rashid_core.ids import DAT_CHECKSUM, DAT_SIZE, DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, mutate_json
from tests.property.data_live import Spec, write_catalog

_ROLES = st.lists(st.sampled_from(["data", "visual", "thumbnail", "", " "]), max_size=2)


def _absent_notes(findings: list[Finding]) -> list[Finding]:
    return [
        f
        for f in findings
        if f.rule_id == DAT_UNAVAILABLE and "names no file in the catalog directory" in f.message
    ]


def _write(root: Path, assets: dict[str, Any]) -> Path:
    catalog = CatalogBuilder(root)
    catalog.collection("roads", assets=assets)
    return catalog.write()


@given(files=st.lists(st.tuples(st.booleans(), _ROLES), min_size=1, max_size=15))
@example(files=[(False, ["data"])] * 15)
@example(files=[(False, ["data"])] * 10)
@example(files=[(True, ["data"])])
@example(files=[(False, [""]), (False, ["data", " "])])
def test_each_absent_file_is_counted_by_role(files: list[tuple[bool, list[str]]]) -> None:
    assets = {
        f"a{i:02d}": {"href": f"./a{i:02d}.bin", "roles": roles}
        for i, (_, roles) in enumerate(files)
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(Path(tmp) / "catalog", assets)
        for name, (present, _) in zip(assets, files, strict=True):
            if present:
                (root / "roads" / f"{name}.bin").write_bytes(b"x")
        notes = _absent_notes(validate_data(CatalogGraph.load(root)))
    absent = {
        name: roles for name, (present, roles) in zip(assets, files, strict=True) if not present
    }
    if not absent:
        assert notes == []
        return
    (note,) = notes
    assert note.severity is Severity.INFO
    assert note.message.startswith(f"{len(absent)} asset(s) not read")
    for role in ("data", "visual", "thumbnail"):
        count = sum(role in roles for roles in absent.values())
        assert (f"{role}: {count}" in note.message) is bool(count)
    bare = sum(not "".join(roles).strip() for roles in absent.values())
    assert (f"no role: {bare}" in note.message) is bool(bare)
    assert not re.search(r"(role|\d), *:", note.message)
    named = [name for name in absent if f"/assets/{name}" in note.message]
    assert named == list(absent)[:10]
    assert (f"and {len(absent) - 10} more" in note.message) is (len(absent) > 10)


def test_an_absent_file_does_not_fail_the_catalog(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "catalog", [Spec("vector", "a", items=0)])
    data_pass = ValidationOptions(rules=(), structural=False, extensions=False)
    before = validate(root, options=data_pass)
    (root / "vector-a" / "data.parquet").unlink()
    after = validate(root, options=data_pass)
    assert before.passed
    assert after.passed
    assert _absent_notes(before.findings) == []
    assert len(_absent_notes(after.findings)) == 1


@pytest.mark.parametrize(
    "asset",
    [
        {"href": "https://data.example.com/a.bin", "roles": ["data"]},
        {"href": "s3://bucket/a.bin", "roles": ["data"]},
        {"href": "./collection.json", "roles": ["metadata"]},
        {"href": "./absent.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]},
        {"href": "", "roles": ["data"]},
        {"href": " ", "roles": ["data"]},
        {"roles": ["data"]},
    ],
)
def test_an_asset_that_another_finding_covers_is_not_absent(
    tmp_path: Path, asset: dict[str, Any]
) -> None:
    """A remote file, a store, the object itself, and a bad href each have their own owner."""
    root = _write(tmp_path / "catalog", {"data": asset})
    graph = CatalogGraph.load(root)
    assert _absent_notes(validate_data(graph, reader_factory=LocalOnlyReader)) == []


def test_a_reader_that_raises_does_not_end_the_pass(tmp_path: Path) -> None:
    root = _write(tmp_path / "catalog", {"data": {"href": "./a.bin", "roles": ["data"]}})

    class Reader(LocalOnlyReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            raise OSError("no such volume")

    assert _absent_notes(validate_data(CatalogGraph.load(root), reader_factory=Reader)) == []


def test_a_catalog_url_has_no_absent_local_files(tmp_path: Path) -> None:
    """The published files are on the host, so the crawl's directory holds none of them."""
    root = _write(tmp_path / "catalog", {"data": {"href": "./a.bin", "roles": ["data"]}})
    graph = CatalogGraph.load(root)
    graph.base_url = "https://data.example.com/"
    assert _absent_notes(validate_data(graph, reader_factory=LocalOnlyReader)) == []


def test_a_validator_of_the_caller_reads_what_it_wants(tmp_path: Path) -> None:
    root = _write(tmp_path / "catalog", {"data": {"href": "./a.bin", "roles": ["data"]}})
    assert validate_data(CatalogGraph.load(root), lambda _node, _reader: []) == []


def test_a_stale_local_file_gets_the_command_that_records_it_again(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "catalog", [Spec("vector", "a", items=0)])
    stale = {"file:size": 1, "file:checksum": "1220" + "00" * 32}
    mutate_json(root / "vector-a" / "collection.json", lambda d: d["assets"]["data"].update(stale))
    hints = {f.rule_id: f.fix_hint or "" for f in validate(root).findings}
    assert "portolan check --fix" in hints[DAT_SIZE]
    assert "portolan check --fix" in hints[DAT_CHECKSUM]


@pytest.mark.parametrize("base_url", [None, "https://data.example.com/"])
@pytest.mark.parametrize(
    ("href", "remote", "hinted"),
    [
        ("./a.bin", False, True),
        ("./a.bin", True, False),
        ("./a.bin", None, False),
        ("https://mirror.example.com/a.bin", False, False),
    ],
)
def test_only_a_file_of_a_local_catalog_gets_the_command(
    tmp_path: Path, href: str, remote: bool | None, hinted: bool, base_url: str | None
) -> None:
    """The command cannot refresh the metadata of a file on a host."""
    graph = CatalogGraph.load(
        _write(tmp_path / "catalog", {"a": {"href": href, "roles": ["data"], "file:size": 1}})
    )
    graph.base_url = base_url

    class Reader(LocalOnlyReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            if remote is None:
                raise OSError("no such host")
            return Locator(is_remote=remote, source="a.bin")

        def stream(self, node: Node, href: str) -> Iterator[bytes]:
            return iter([b"xyz"])

    (finding,) = [f for f in validate_data(graph, reader_factory=Reader) if f.rule_id == DAT_SIZE]
    assert ("portolan check --fix" in (finding.fix_hint or "")) is (hinted and base_url is None)


def test_bytes_that_only_a_stream_gives_are_not_absent(tmp_path: Path) -> None:
    """A reader can hold bytes that have no file and no URL."""
    graph = CatalogGraph.load(
        _write(tmp_path / "catalog", {"a": {"href": "./a.bin", "roles": ["data"], "file:size": 1}})
    )

    class Reader(LocalOnlyReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            return None

        def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
            return streams.pop() if streams else None

    streams = [iter([b"xyz"])]  # a second request gets no bytes
    findings = validate_data(graph, reader_factory=Reader)
    assert [(f.rule_id, f.actual) for f in findings] == [(DAT_SIZE, 1)]


def test_a_file_that_the_reader_leaves_out_is_not_absent(tmp_path: Path) -> None:
    root = _write(tmp_path / "catalog", {"a": {"href": "./a.bin", "roles": ["data"]}})
    (root / "roads" / "a.bin").write_bytes(b"x")

    class Reader(LocalOnlyReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            return None

    assert _absent_notes(validate_data(CatalogGraph.load(root), reader_factory=Reader)) == []


def test_a_path_that_the_system_refuses_does_not_end_the_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Older Python versions raise for a name that is too long."""
    root = _write(tmp_path / "catalog", {"a": {"href": "./a.bin", "roles": ["data"]}})
    graph = CatalogGraph.load(root)

    class Reader(LocalOnlyReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            return None

    monkeypatch.setattr(FilesystemHttpReader, "locate", mock.Mock(side_effect=OSError("too long")))
    assert _absent_notes(validate_data(graph, reader_factory=Reader)) == []


def test_a_custom_validator_keeps_its_own_hint_on_a_hosted_catalog(tmp_path: Path) -> None:
    graph = CatalogGraph.load(_write(tmp_path / "catalog", {"a": {"href": "./a.bin"}}))
    graph.base_url = "https://data.example.com/"
    defect = DataDefect(DAT_SIZE, Severity.ERROR, "wrong size", "a", fix_hint="upload it again")
    (finding,) = [
        f for f in validate_data(graph, lambda _node, _reader: [defect]) if f.rule_id == DAT_SIZE
    ]
    assert finding.fix_hint == "upload it again"


def test_a_checksum_that_rashid_cannot_compute_gets_no_command(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "catalog", [Spec("vector", "a", items=0)])
    sha3 = {"file:checksum": "1820" + "00" * 32}
    mutate_json(root / "vector-a" / "collection.json", lambda d: d["assets"]["data"].update(sha3))
    (finding,) = [f for f in validate(root).findings if f.rule_id == DAT_CHECKSUM]
    assert finding.severity is Severity.INFO
    assert finding.fix_hint is None
