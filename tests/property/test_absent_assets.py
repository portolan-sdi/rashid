"""An absent local file is an error unless git ignores it, and its asset gives no data finding."""

from __future__ import annotations

import tempfile
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import validate_data
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import LocalOnlyReader, Locator
from rashid_core.ids import DAT_CHECKSUM, DAT_SIZE
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, keep_data_out_of_git, mutate_json
from tests.property.data_live import Spec, write_catalog

_KEYS = st.sets(st.integers(0, 7))


def _write(root: Path, assets: dict[str, Any]) -> Path:
    catalog = CatalogBuilder(root)
    catalog.in_git = False
    catalog.collection("roads", assets=assets)
    return catalog.write()


@given(present=_KEYS, ignored=_KEYS, linked=_KEYS, no_data=st.booleans())
@example(present=set(), ignored=set(range(8)), linked=set(range(8)), no_data=True)
def test_a_file_is_an_error_when_it_is_absent_and_not_ignored(
    present: set[int], ignored: set[int], linked: set[int], no_data: bool
) -> None:
    """One finding for each asset and each link, and one count for each file."""
    names = [f"f{i}.{suffix}" for i, suffix in enumerate(["csv", "parquet", "zip", "pdf"] * 2)]
    assets = {name: {"href": f"./{name}", "roles": ["data"]} for name in names[:6]}
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(Path(tmp) / "catalog", assets)
        keep_data_out_of_git(root)
        lines = "".join(f"/roads/{names[i]}\n" for i in sorted(ignored))
        (root / ".gitignore").write_text(lines, encoding="utf-8")
        for i in present:
            (root / "roads" / names[i]).write_bytes(b"x")
        links = [{"rel": "about", "href": f"./{names[i]}"} for i in sorted(linked)]
        mutate_json(root / "roads" / "collection.json", lambda d: d["links"].extend(links))
        options = ValidationOptions(
            structural=False, extensions=False, data_validator=None if no_data else lambda *_: []
        )
        report = validate(root, options=replace(options, data=not no_data))
    lost = {i for i in range(8) if i not in present and i not in ignored}
    found = Counter(f.rule_id for f in report.errors)
    assert found["PTL-AST-015"] == len(lost & set(range(6)))
    assert found["PTL-LNK-006"] == len(lost & linked)
    named = set(range(6)) | linked
    counts = {n.reason: n.count for n in report.not_checked if n.what == "files"}
    wanted = {"gitignore": len((named & ignored) - present), "absent": len(named & lost)}
    assert counts == {reason: count for reason, count in wanted.items() if count}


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
