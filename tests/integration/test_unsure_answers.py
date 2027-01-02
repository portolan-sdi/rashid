"""An answer that can differ from the file: compressed, cut short, or with a status other than 200."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from rashid_core import Severity, validate_data
from rashid_core.catalog import CatalogGraph
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.integration

_FILE = b"a,b\n" + b"1,2\n" * 100
_STORED = gzip.compress(_FILE, mtime=0)


def _graph(root: Path, url: str, body: bytes, size: int) -> CatalogGraph:
    builder = CatalogBuilder(root)
    asset = {"href": url, "type": "text/csv", "roles": ["data"], "file:size": size}
    asset["file:checksum"] = "1220" + hashlib.sha256(body).hexdigest()
    builder.collection("t", assets={"x": asset})
    return CatalogGraph.load(builder.write())


@pytest.mark.parametrize("query", ["", "?q=1"], ids=["obstore", "urllib"])
@pytest.mark.parametrize("described", [_FILE, _STORED], ids=["inner", "stored"])
def test_a_compressed_answer_can_prove_the_fields_right_but_not_wrong(
    https_server: HttpsServer, tmp_path: Path, described: bytes, query: str
) -> None:
    """Some hosts send gzip that nobody asked for, and only the GET says so."""
    path = f"/x.csv{query}"
    https_server.routes[path] = Route(body=_STORED, headers={"Content-Encoding": "gzip"})
    https_server.routes[f"HEAD {path}"] = Route(405)
    graph = _graph(tmp_path, https_server.url(path), described, len(described))

    findings = validate_data(graph)

    if described is _STORED:
        assert findings == []
        return
    (found,) = findings
    assert (found.rule_id, found.severity) == ("PTL-DAT-001", Severity.INFO)
    assert "could not be compared" in found.message
    assert "the host compressed it" in found.message


def test_a_matching_checksum_still_proves_the_size_wrong(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    https_server.routes["/x.csv"] = Route(body=_STORED, headers={"Content-Encoding": "gzip"})
    graph = _graph(tmp_path, https_server.url("x.csv"), _STORED, len(_FILE))
    assert [(f.rule_id, f.severity) for f in validate_data(graph)] == [
        ("PTL-DAT-002", Severity.ERROR)
    ]


@pytest.mark.parametrize("coding", ["identity", "utf-8", "binary", "aws-chunked"])
def test_an_uncompressed_answer_still_proves_the_fields_wrong(
    https_server: HttpsServer, tmp_path: Path, coding: str
) -> None:
    https_server.routes["/x.csv"] = Route(body=_FILE, headers={"Content-Encoding": coding})
    graph = _graph(tmp_path, https_server.url("x.csv"), b"other", 5)
    assert {f.rule_id for f in validate_data(graph) if f.severity is Severity.ERROR} == {
        "PTL-DAT-001",
        "PTL-DAT-002",
    }


@pytest.mark.parametrize("status", [203, 206])
@pytest.mark.parametrize("right", [True, False])
def test_another_success_can_prove_the_fields_right_but_not_wrong(
    https_server: HttpsServer, tmp_path: Path, status: int, right: bool
) -> None:
    https_server.routes["/x.csv?q=1"] = Route(status, body=_FILE if right else _FILE[:9])
    graph = _graph(tmp_path, https_server.url("x.csv?q=1"), _FILE, len(_FILE))
    assert [(f.rule_id, f.severity) for f in validate_data(graph)] == (
        [] if right else [("PTL-DAT-001", Severity.INFO)]
    )


def test_a_body_that_ends_early_does_not_prove_the_fields_wrong(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    headers = {"Content-Length": str(len(_FILE)), "Connection": "close"}
    https_server.routes["/x.csv?q=1"] = Route(body=_FILE[:9], headers=headers, length=False)
    graph = _graph(tmp_path, https_server.url("x.csv?q=1"), _FILE, len(_FILE))
    (found,) = validate_data(graph)
    assert (found.rule_id, found.severity) == ("PTL-DAT-001", Severity.INFO)
    assert f"ended after 9 of {len(_FILE)} bytes" in found.message
