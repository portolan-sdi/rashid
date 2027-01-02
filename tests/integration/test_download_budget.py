"""``--download-budget``: full reads of remote assets stay within one total for the run."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import threading
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from click.testing import CliRunner

from rashid_core import Finding, Severity, ValidationOptions, _store, validate, validate_data
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.cli import main
from rashid_core.data import _EndableReader
from rashid_core.data.budget import check_within_budget, make_plan
from rashid_core.data.reader import BUCKET_PROBE, FilesystemHttpReader, LocalOnlyReader, Locator
from rashid_core.report import AssetIntegrity, IntegrityCoverage
from tests import scenarios
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.integration

_MB = 1_000_000
_REPORT_SCHEMA = Path(_store.__file__).parent / "_schemas" / "report" / "v1.1.0" / "schema.json"


class StreamOnly(FilesystemHttpReader):
    """A reader that gives no location for what it reads."""

    def locate(self, node: Node, href: str) -> Locator | None:
        return None

    def stream(self, _node: Node, href: str) -> Iterator[bytes] | None:
        return _store.stream(href, 10)


def _png(size: int) -> bytes:
    return b"\x89PNG\r\n\x1a\n".ljust(size, b"x")[:size]


def _asset(server: HttpsServer, name: str, body: bytes, **fields: Any) -> dict[str, Any]:
    """An asset whose file fields describe ``body``, which the server holds."""
    server.routes[f"/{name}"] = Route(body=body)
    return {
        "href": server.url(name),
        "type": "image/png",
        "roles": ["thumbnail"],
        "file:size": len(body),
        "file:checksum": "1220" + hashlib.sha256(body).hexdigest(),
        **fields,
    }


def _graph(root: Path, assets: dict[str, Any], **overrides: Any) -> CatalogGraph:
    builder = CatalogBuilder(root)
    builder.collection("t", assets=assets, **overrides)
    return CatalogGraph.load(builder.write())


def _whole_gets(server: HttpsServer) -> list[str]:
    return [s.path for s in server.seen if s.method == "GET" and "range" not in s.headers]


def _note(findings: list[Finding]) -> str:
    """The one information finding about the budget; it is not an error."""
    found = [f for f in findings if "download budget" in f.message and f.path == "."]
    assert [(f.rule_id, f.severity) for f in found] == [("PTL-DAT-000", Severity.INFO)]
    return found[0].message


@pytest.mark.parametrize("length", [True, False])
@pytest.mark.parametrize("field", ["file:size", "HEAD"])
def test_a_file_larger_than_its_reservation_does_not_blame_the_budget(
    https_server: HttpsServer, tmp_path: Path, field: str, length: bool
) -> None:
    asset = _asset(https_server, "a.csv", b"a" * 5001, type="text/csv")
    https_server.routes["/a.csv"].length = length
    if field == "HEAD":
        del asset["file:size"]
        https_server.routes["HEAD /a.csv"] = Route(body=b"a" * 5000)
    else:
        asset["file:size"] = 5000
    note = _note(validate_data(_graph(tmp_path, {"a": asset}), download_budget=10**10))
    assert "the file is larger than its file:size" in note
    assert "would pass" not in note


def test_a_reader_that_maps_an_s3_href_to_a_host_gets_its_reads(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    class BucketReader(FilesystemHttpReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            return super().locate(node, href.replace("s3://bucket/", https_server.url("")))

    asset = {**_asset(https_server, "a.png", _png(100)), "href": "s3://bucket/a.png"}
    graph = _graph(tmp_path, {"a": asset})
    validate_data(graph, reader_factory=BucketReader, download_budget=100)
    assert _whole_gets(https_server) == ["/a.png"]


def test_a_long_parquet_footer_stays_outside_the_budget(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    with io.BytesIO() as file:
        pq.write_table(pa.table({f"column_{i:04}": [i] for i in range(1000)}), file)
        body = file.getvalue()
    footer = int.from_bytes(body[-8:-4], "little")
    assert footer > 1 << 16  # pyarrow reads it in two blocks
    asset = _asset(https_server, "a.parquet", body, type="application/vnd.apache.parquet")
    graph = _graph(tmp_path, {"a": asset})

    def ranges(budget: int | None) -> Counter[str]:
        https_server.seen.clear()
        validate_data(graph, download_budget=budget)
        found = Counter(s.headers["range"] for s in https_server.seen if "range" in s.headers)
        del found["bytes=0-15"]  # the signature of an asset past the budget
        return found

    plain = ranges(None)
    assert plain
    assert ranges(0) == plain
    assert _whole_gets(https_server) == []
    assert ranges(len(body)) == plain


def test_an_asset_past_the_budget_is_not_downloaded(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    graph = _graph(tmp_path, {"big": _asset(https_server, "big.png", _png(10 * _MB))})

    findings = validate_data(graph, download_budget=_MB)

    assert _whole_gets(https_server) == []
    assert "1 asset(s) not fully checked" in _note(findings)
    assert "t/collection.json#/assets/big" in _note(findings)


@pytest.mark.parametrize("query", ["", "?token=secret"], ids=["obstore", "urllib"])
def test_the_size_past_the_budget_comes_from_the_headers(
    https_server: HttpsServer, tmp_path: Path, query: str
) -> None:
    right = _asset(https_server, f"right.png{query}", _png(10 * _MB))
    wrong = _asset(https_server, f"wrong.png{query}", _png(10 * _MB), **{"file:size": 9 * _MB})
    graph = _graph(tmp_path, {"right": right, "wrong": wrong})

    findings = validate_data(graph, download_budget=_MB)

    sizes = [f for f in findings if f.rule_id == "PTL-DAT-002"]
    assert [(f.severity, f.json_pointer) for f in sizes] == [
        (Severity.ERROR, "/assets/wrong/file:size")
    ]
    assert (sizes[0].expected, sizes[0].actual) == (10 * _MB, 9 * _MB)
    assert "2 asset(s) not fully checked" in _note(findings)
    assert _whole_gets(https_server) == []
    assert sum(s.sent for s in https_server.seen) == 32


def test_the_format_past_the_budget_takes_one_small_range(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", b"PAR1".ljust(_MB))

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=10)

    assert {f.rule_id for f in findings} == {"PTL-DAT-000", "PTL-DAT-003"}
    assert [(s.method, s.sent) for s in https_server.seen] == [("HEAD", 0), ("GET", 16)]


@pytest.mark.parametrize("media_type", ["image/png", "text/csv"])
def test_an_asset_past_the_budget_that_is_gone_is_reported(
    https_server: HttpsServer, tmp_path: Path, media_type: str
) -> None:
    asset = _asset(https_server, "x.png", _png(100), type=media_type)
    https_server.routes.clear()
    graph = _graph(tmp_path, {"x": asset})

    def unread(budget: int) -> list[Finding]:
        found = validate_data(graph, download_budget=budget)
        return [f for f in found if "could not be read" in f.message]

    assert [(f.rule_id, f.severity) for f in unread(0)] == [("PTL-DAT-001", Severity.INFO)]
    assert not [f for f in validate_data(graph, download_budget=0) if f.path == "."]
    assert unread(0) == unread(1000)


def test_an_empty_file_past_the_budget_has_its_size_judged(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", b"", **{"file:size": 10})

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)

    assert [f.rule_id for f in findings if f.severity is Severity.ERROR] == ["PTL-DAT-002"]
    assert [s.method for s in https_server.seen] == ["HEAD", "GET"]


@pytest.mark.parametrize("query", ["", "?q=1"], ids=["obstore", "urllib"])
@pytest.mark.parametrize(
    "case",
    [
        (Route(405), 100, set()),
        (Route(405), 90, {"PTL-DAT-002"}),
        (Route(body=b"x" * 50), 100, {"PTL-DAT-000"}),
        (Route(), 100, {"PTL-DAT-000"}),
    ],
    ids=["refused-right", "refused-wrong", "short", "zero"],
)
def test_the_range_gives_the_size_that_the_head_does_not(
    https_server: HttpsServer, tmp_path: Path, query: str, case: tuple[Route, int, set[str]]
) -> None:
    """Two sizes for one file settle nothing."""
    head, claim, found = case
    asset = _asset(https_server, f"x.png{query}", _png(100), **{"file:size": claim})
    del asset["file:checksum"]
    https_server.routes[f"HEAD /x.png{query}"] = head

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)

    assert {f.rule_id for f in findings} == found


@pytest.mark.parametrize(("coding", "judged"), [("gzip", False), ("identity", True)])
def test_the_length_of_a_compressed_answer_is_not_the_size(
    https_server: HttpsServer, tmp_path: Path, coding: str, judged: bool
) -> None:
    asset = _asset(https_server, "x.png", _png(100), **{"file:size": 400})
    https_server.routes["/x.png"].headers["Content-Encoding"] = coding
    del asset["file:checksum"]

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)

    assert ("PTL-DAT-002" in {f.rule_id for f in findings}) is judged
    assert ("PTL-DAT-000" in {f.rule_id for f in findings}) is not judged


def test_two_sizes_for_a_file_of_no_known_format_settle_nothing(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.csv", b"x" * 100, type="text/csv")
    https_server.routes["HEAD /x.csv"] = Route(body=b"x" * 50)
    (note,) = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)
    assert "1 asset(s) not fully checked" in note.message


@pytest.mark.parametrize("stated", [True, False])
def test_the_length_of_a_compressed_get_is_not_the_size(
    https_server: HttpsServer, tmp_path: Path, stated: bool
) -> None:
    asset = _asset(https_server, "x.csv", b"x" * 10, type="text/csv")
    compressed = Route(body=b"z" * 30, length=stated, headers={"Content-Encoding": "gzip"})
    https_server.routes["/x.csv"] = compressed
    (note,) = validate_data(_graph(tmp_path, {"x": asset}), download_budget=20)
    assert "1 asset(s) not fully checked" in note.message


def test_a_file_longer_than_a_negative_size_has_the_wrong_size(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", _png(100), **{"file:size": -5})
    https_server.routes["/x.png"].length = https_server.routes["/x.png"].honor_range = False
    https_server.routes["HEAD /x.png"] = Route(body=b"x" * 20)
    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=50)
    assert [f.rule_id for f in findings if f.severity is Severity.ERROR] == ["PTL-DAT-002"]


@pytest.mark.parametrize("query", ["", "?q=1"], ids=["obstore", "urllib"])
@pytest.mark.parametrize("head", [Route(), Route(body=b"x" * 50), Route(405), Route(404)])
@pytest.mark.parametrize("media_type", ["image/png", "text/csv"])
def test_a_host_that_ignores_ranges_gives_no_false_error(
    https_server: HttpsServer, tmp_path: Path, query: str, head: Route, media_type: str
) -> None:
    """Socrata answers a HEAD with a length of 0, and a range with the whole file."""
    asset = _asset(https_server, f"x{query}", _png(100), type=media_type)
    https_server.routes[f"/x{query}"].honor_range = False
    https_server.routes[f"HEAD /x{query}"] = head
    integrity = IntegrityCoverage()
    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5, integrity=integrity)
    assert len(findings) == 1
    assert "1 asset(s) not fully checked: a full read would pass" in _note(findings)
    assert [(a.status, a.size_verified) for a in integrity.assets] == [("deferred", False)]


def test_an_asset_of_no_known_size_has_its_own_note(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    bare = _asset(https_server, "bare.png", _png(100))
    del bare["file:size"]
    https_server.routes["/bare.png"].length = False
    assets = {"bare": bare, "big": _asset(https_server, "big.png", _png(100))}
    findings = validate_data(_graph(tmp_path, assets), download_budget=5)
    notes = [f.message for f in findings if f.path == "."]
    assert [("would pass" in note, "no size is known" in note) for note in notes] == [
        (True, False),
        (False, True),
    ]
    assert notes[0].endswith("#/assets/big")
    assert notes[1].endswith("#/assets/bare")


@pytest.mark.parametrize("length", [True, False])
def test_a_stopped_read_of_another_success_gives_no_false_size(
    https_server: HttpsServer, tmp_path: Path, length: bool
) -> None:
    """A host can answer 202 with a longer notice, and not with the file."""
    asset = _asset(https_server, "x.png?v=1", _png(100))
    https_server.routes["/x.png?v=1"] = Route(202, body=b"a" * 500, length=length)
    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=200)
    assert [f.rule_id for f in findings] == ["PTL-DAT-000"]


def test_an_asset_with_nothing_to_check_gets_no_request(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "a.csv", b"a", type="text/csv")
    del asset["file:size"], asset["file:checksum"]
    https_server.routes.clear()
    assert validate_data(_graph(tmp_path, {"a": asset}), download_budget=0) == []
    assert https_server.seen == []


def test_a_raster_of_known_size_is_over_the_budget(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "a.tif", b"II*\x00".ljust(900), type="image/tiff")
    del asset["file:size"], asset["file:checksum"]
    graph = _graph(tmp_path, {"a": asset})
    note = _note(validate_data(graph, deep_raster=True, download_budget=100))
    assert "1 asset(s) not fully checked: a full read would pass" in note


def test_a_range_longer_than_the_head_said_refutes_the_size(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png?v=1", _png(8))
    del asset["file:checksum"]
    https_server.routes["GET /x.png?v=1"] = Route(
        206, body=_png(16), headers={"Content-Range": "bytes 0-15/*"}
    )
    graph, integrity = _graph(tmp_path, {"x": asset}), IntegrityCoverage()
    (note,) = validate_data(graph, download_budget=0, integrity=integrity)
    assert note.rule_id == "PTL-DAT-000"
    assert [a.size_verified for a in integrity.assets] == [False]


def test_a_refused_range_leaves_the_format_unverified(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", _png(100))
    del asset["file:checksum"]
    https_server.routes["GET /x.png"] = Route(416)
    assert "would pass" in _note(validate_data(_graph(tmp_path, {"x": asset}), download_budget=5))


def test_a_short_head_does_not_hide_the_format(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "x.png", b"PAR1".ljust(100))
    https_server.routes["HEAD /x.png"] = Route(body=b"xx")
    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)
    assert {f.rule_id for f in findings} == {"PTL-DAT-000", "PTL-DAT-003"}


def test_a_refused_range_is_not_an_empty_file(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "x.csv", b"x" * 100, type="text/csv")
    https_server.routes["HEAD /x.csv"] = Route(405)
    https_server.routes["/x.csv"] = Route(416, headers={"Content-Range": "bytes */100"})
    (note,) = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)
    assert "1 asset(s) not fully checked" in note.message


def test_a_size_alone_is_settled_by_the_headers(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "x.png", _png(100))
    del asset["file:checksum"]
    assert validate_data(_graph(tmp_path, {"x": asset}), download_budget=5) == []


def test_an_unknown_hash_function_is_still_named(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "x.png", _png(100), **{"file:checksum": "1e20" + "0" * 64})

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)

    assert [(f.rule_id, f.severity) for f in findings] == [("PTL-DAT-001", Severity.INFO)]


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


_BODY = _png(200)
_SHA = hashlib.sha256(_BODY).digest()
_SHA512 = hashlib.sha512(_BODY).digest()
_OTHER = hashlib.sha256(b"other").digest()


@pytest.mark.parametrize(
    "headers",
    [
        {"x-amz-checksum-sha256": _b64(_SHA)},
        {"x-amz-checksum-sha256": _b64(_SHA), "x-amz-checksum-type": "FULL_OBJECT"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:"},
        {"Repr-Digest": f"sha-512=:{_b64(_SHA512)}:, sha-256=:{_b64(_SHA)}:"},
        {"x-amz-checksum-sha256": _b64(_SHA), "Repr-Digest": f"sha-256=:{_b64(_SHA)}:"},
        {"x-amz-checksum-sha256": _b64(_SHA), "Content-Encoding": "aws-chunked"},
    ],
)
def test_a_digest_from_the_host_settles_the_checksum_with_no_get(
    https_server: HttpsServer, tmp_path: Path, headers: dict[str, str]
) -> None:
    """A mismatch is the error that a download gives; only the reason in the message differs."""
    right = _asset(https_server, "a.csv", _BODY, type="text/csv")
    wrong = {**right, "file:checksum": "1220" + _OTHER.hex()}
    https_server.routes["/a.csv"].headers.update(headers)
    graph = _graph(tmp_path, {"right": right, "wrong": wrong})

    (found,) = validate_data(graph, download_budget=0)

    assert {s.method for s in https_server.seen} == {"HEAD"}
    assert https_server.seen[0].headers["x-amz-checksum-mode"] == "ENABLED"
    assert "sha-256" in https_server.seen[0].headers["want-repr-digest"]
    (downloaded,) = validate_data(graph)
    assert replace(found, message="") == replace(downloaded, message="")
    assert found.rule_id == "PTL-DAT-001"
    assert found.severity is Severity.ERROR


@pytest.mark.parametrize(
    "headers",
    [
        {"ETag": f'"{_SHA.hex()}"'},
        {"ETag": _b64(_SHA)},
        {"x-amz-checksum-sha256": _b64(_SHA), "x-amz-checksum-type": "COMPOSITE"},
        {"x-amz-checksum-sha256": f"{_b64(_SHA)}-3"},
        {"x-amz-checksum-sha256": _b64(_SHA), "Content-Encoding": "gzip"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:", "Content-Encoding": "br"},
        {"x-amz-checksum-sha256": _b64(_SHA), "Repr-Digest": f"sha-256=:{_b64(_OTHER)}:"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:, sha-512"},
        {"Repr-Digest": f"sha-256={_b64(_SHA)}"},
        {"Repr-Digest": f'sha-512=:{_b64(_SHA512)}:;x=", sha-256=:{_b64(_SHA)}:;y"'},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA[:20])}:"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:, md5=:A=:"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:,"},
        {"Repr-Digest": f"sha-256=:{_b64(_SHA)}:;q=1"},
        {
            "x-amz-checksum-sha256": _b64(_SHA),
            "Repr-Digest": f'sha-256=:{_b64(_OTHER)}:;note="a, b"',
        },
        {"Content-Digest": f"sha-256=:{_b64(_SHA)}:"},
        {"x-amz-checksum-sha256": _b64(_SHA), "Content-Range": "bytes 0-9/200"},
        {"x-amz-checksum-crc64nvme": "AAAAAAAAAAA="},
        {"Repr-Digest": f"sha-512=:{_b64(_SHA512)}:"},
    ],
)
def test_a_header_that_is_no_digest_of_the_object_leaves_the_checksum_deferred(
    https_server: HttpsServer, tmp_path: Path, headers: dict[str, str]
) -> None:
    for checksum in (_SHA, _OTHER):
        asset = _asset(https_server, "a.csv", _BODY, type="text/csv")
        asset["file:checksum"] = "1220" + checksum.hex()
        https_server.routes["/a.csv"].headers.update(headers)

        (note,) = validate_data(_graph(tmp_path, {"a": asset}), download_budget=0)

        assert "1 asset(s) not fully checked" in note.message


def test_only_the_last_answer_of_a_redirect_gives_the_digest(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "a.csv", _BODY, type="text/csv")
    stated = {"x-amz-checksum-sha256": _b64(_SHA)}
    for name, here, there in (("first", stated, {}), ("last", {}, stated)):
        moved = {"Location": https_server.url(f"{name}-b"), **here}
        https_server.routes[f"/{name}-a"] = Route(302, headers=moved)
        https_server.routes[f"/{name}-b"] = Route(body=_BODY, headers=there)
    assets = {n: {**asset, "href": https_server.url(f"{n}-a")} for n in ("first", "last")}

    (note,) = validate_data(_graph(tmp_path, assets), download_budget=0)

    assert "#/assets/first" in note.message
    assert "#/assets/last" not in note.message


def test_a_signed_url_that_refuses_the_digest_headers_is_asked_without_them(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3 answers 403 to an x-amz header that the signature does not cover."""
    asset = _asset(https_server, "a.csv?X-Amz-Signature=secret", _BODY, type="text/csv")
    asset["file:size"] += 1
    real = _store.head

    def signed(url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
        if extra:
            raise _store.StoreError("HEAD returned 403", 403)
        return real(url, extra)

    monkeypatch.setattr(_store, "head", signed)
    findings = validate_data(_graph(tmp_path, {"a": asset}), download_budget=0)

    assert [f.rule_id for f in findings] == ["PTL-DAT-002", "PTL-DAT-000"]
    assert "secret" not in "".join(f.message for f in findings)


def test_a_settled_checksum_needs_no_range(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "a.csv", _BODY, type="text/csv")
    del asset["file:size"]
    https_server.routes["/a.csv"].headers["x-amz-checksum-sha256"] = _b64(_SHA)
    https_server.routes["/a.csv"].length = https_server.routes["/a.csv"].honor_range = False
    assert validate_data(_graph(tmp_path, {"a": asset}), download_budget=0) == []
    assert {s.method for s in https_server.seen} == {"HEAD"}


def test_a_read_past_the_budget_keeps_the_digest_of_a_head_with_no_length(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "a.csv", _BODY, **{"type": "text/csv", "file:size": 50})
    asset["file:checksum"] = "1220" + _OTHER.hex()
    https_server.routes["/a.csv"].headers["x-amz-checksum-sha256"] = _b64(_SHA)
    https_server.routes["/a.csv"].length = False
    for budget in (0, 60):
        findings = validate_data(_graph(tmp_path, {"a": asset}), download_budget=budget)
        assert [f.rule_id for f in findings] == ["PTL-DAT-001", "PTL-DAT-002"]


@pytest.mark.parametrize("budget", [0, 250])
def test_a_compressed_get_refutes_the_digest_of_the_head(
    https_server: HttpsServer, tmp_path: Path, budget: int
) -> None:
    asset = _asset(https_server, "a.csv", _BODY, type="text/csv")
    stated = {"x-amz-checksum-sha256": _b64(_OTHER)}
    https_server.routes["HEAD /a.csv"] = Route(headers=stated, length=False)
    compressed = Route(body=b"z" * 300, headers={"Content-Encoding": "gzip"})
    https_server.routes["/a.csv"] = compressed
    (note,) = validate_data(_graph(tmp_path, {"a": asset}), download_budget=budget)
    assert note.rule_id == "PTL-DAT-000"


def test_a_digest_does_not_hide_an_unread_format(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "a.png", _BODY)
    del asset["file:size"]
    stated = {"x-amz-checksum-sha256": _b64(_SHA)}
    https_server.routes["HEAD /a.png"] = Route(headers=stated, length=False)
    https_server.routes["GET /a.png"] = Route(416)
    assert "#/assets/a" in _note(validate_data(_graph(tmp_path, {"a": asset}), download_budget=0))


def test_a_digest_does_not_hide_an_unknown_size(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "a.csv", _BODY, type="text/csv")
    https_server.routes["/a.csv"].headers["x-amz-checksum-sha256"] = _b64(_SHA)
    https_server.routes["/a.csv"].length = https_server.routes["/a.csv"].honor_range = False
    assert "1 asset(s)" in _note(validate_data(_graph(tmp_path, {"a": asset}), download_budget=0))


def test_reads_are_chosen_in_path_order_and_a_later_small_one_still_fits(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    sizes = {"d": 10, "c": 60, "b": 500, "a": 50}  # declared out of order
    graph = _graph(
        tmp_path, {key: _asset(https_server, f"{key}.png", _png(n)) for key, n in sizes.items()}
    )

    findings = validate_data(graph, download_budget=100)

    assert sorted(_whole_gets(https_server)) == ["/a.png", "/d.png"]
    assert _note(findings).endswith("t/collection.json#/assets/b, t/collection.json#/assets/c")


def test_no_budget_reads_every_asset_as_before(https_server: HttpsServer, tmp_path: Path) -> None:
    graph = _graph(tmp_path, {"big": _asset(https_server, "big.png", _png(_MB))})

    assert validate_data(graph) == []
    assert [(s.method, s.path) for s in https_server.seen] == [("GET", "/big.png")]


def test_a_local_file_is_not_counted(https_server: HttpsServer, tmp_path: Path) -> None:
    body = _png(5000)
    graph = _graph(tmp_path, {"near": _asset(https_server, "x.png", body, href="./near.png")})
    (tmp_path / "t" / "near.png").write_bytes(body + b"!")

    findings = validate_data(graph, download_budget=0)

    assert {f.rule_id for f in findings} == {"PTL-DAT-001", "PTL-DAT-002"}
    assert https_server.seen == []


def test_an_asset_without_a_size_costs_the_length_its_host_states(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    assets = {key: _asset(https_server, f"{key}.png", _png(60)) for key in ("a", "b")}
    for asset in assets.values():
        del asset["file:size"]
    graph = _graph(tmp_path, assets)

    findings = validate_data(graph, download_budget=100)

    assert _whole_gets(https_server) == ["/a.png"]
    assert "#/assets/b" in _note(findings)
    assert "#/assets/a" not in _note(findings)


def test_each_read_of_one_url_is_counted(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "x.png", _png(60))
    graph = _graph(tmp_path, {"a": asset, "b": dict(asset)})

    validate_data(graph, download_budget=100)

    assert _whole_gets(https_server) == ["/x.png"]


@pytest.mark.parametrize("stated", [True, False], ids=["length", "no-length"])
@pytest.mark.parametrize("query", ["", "?token=secret"], ids=["obstore", "urllib"])
def test_a_file_larger_than_its_claim_stops_at_the_claim(
    https_server: HttpsServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stated: bool,
    query: str,
) -> None:
    """Also when only the GET shows it: the HEAD of this host answers 405."""
    body = _png(3 * _MB)
    asset = _asset(https_server, f"x.png{query}", body)
    asset["file:size"] = 1000
    https_server.routes[f"/x.png{query}"].length = stated
    https_server.routes[f"/x.png{query}"].honor_range = stated
    https_server.routes[f"HEAD /x.png{query}"] = Route(status=405)
    pulled: list[int] = []
    real = _store.stream

    def counted(url: str, chunk_size: int, limit: int | None = None) -> Any:
        for chunk in real(url, chunk_size, limit):
            pulled.append(len(chunk))
            yield chunk

    monkeypatch.setattr(_store, "stream", counted)

    graph, integrity = _graph(tmp_path, {"x": asset}), IntegrityCoverage()
    findings = validate_data(graph, download_budget=2000, integrity=integrity)

    assert sum(pulled) <= 1000
    errors = {f.rule_id for f in findings if f.severity is Severity.ERROR}
    assert errors == {"PTL-DAT-002"}
    assert "secret" not in json.dumps([f.to_dict() for f in findings])
    (size,) = [f for f in findings if f.rule_id == "PTL-DAT-002"]
    assert (size.severity, size.actual) == (Severity.ERROR, 1000)
    assert size.expected == (len(body) if stated else None)  # the host ignores Range
    (result,) = integrity.assets
    method = "headers" if stated else "partial_read"
    assert (result.status, result.method) == ("size_mismatch", method)


def test_a_claim_that_the_head_refutes_sends_no_get(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", _png(3 * _MB), **{"file:size": 10})

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=_MB)

    assert _whole_gets(https_server) == []
    assert [f.expected for f in findings if f.rule_id == "PTL-DAT-002"] == [3 * _MB]


def test_an_asset_with_no_file_fields_costs_one_small_range(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", b"PAR1".ljust(_MB))
    del asset["file:size"], asset["file:checksum"]

    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=0)

    assert [f.rule_id for f in findings] == ["PTL-DAT-003"]
    assert [(s.method, s.sent) for s in https_server.seen] == [("GET", 16)]


def test_a_host_that_ignores_ranges_does_not_send_the_whole_file_for_a_footer(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """Without a budget each range read then downloads the object again."""
    asset = _asset(https_server, "x.pmtiles", b"PMTiles".ljust(_MB))
    asset["type"] = "application/vnd.pmtiles"
    https_server.routes["/x.pmtiles"].honor_range = False
    graph = _graph(tmp_path, {"x": asset})
    validate_data(graph)
    assert sum("range" not in s.headers for s in https_server.seen if s.method == "GET") > 1
    https_server.seen.clear()

    findings = validate_data(graph, download_budget=0)

    assert _whole_gets(https_server) == []
    assert not [f for f in findings if f.severity is Severity.ERROR]
    assert [f.severity for f in findings if f.rule_id == "PTL-DAT-005"] == [Severity.INFO]


def _zarr_store(server: HttpsServer, name: str, children: int) -> dict[str, Any]:
    attributes = {"multiscales": {"layout": [{"asset": str(i)} for i in range(children)]}}
    root = {"zarr_format": 3, "node_type": "group", "attributes": attributes}
    server.routes[f"/{name}/zarr.json"] = Route(body=json.dumps(root).encode())
    group = json.dumps({"zarr_format": 3, "node_type": "group"}).encode()
    for i in range(children):
        server.routes[f"/{name}/{i}/zarr.json"] = Route(body=group)
    return {"href": server.url(name), "type": "application/vnd.zarr; version=3", "roles": ["data"]}


@pytest.mark.parametrize("budget", [0, 1, 400, 700, 10_000])
def test_zarr_metadata_stays_within_what_the_assets_leave(
    https_server: HttpsServer, tmp_path: Path, budget: int
) -> None:
    assets = {
        "a": _asset(https_server, "a.png", _png(300)),
        "s": _zarr_store(https_server, "s.zarr", 6),
    }
    graph = _graph(tmp_path, assets)

    findings = validate_data(graph, download_budget=budget)

    assert sum(s.sent for s in https_server.seen if "range" not in s.headers) <= budget
    cut = "#/assets/s" in "".join(f.message for f in findings if f.path == ".")
    assert cut is (budget < 10_000)
    about_store = [f.message for f in findings if f.rule_id == "PTL-ZAR-001"]
    assert any("the download budget" in message for message in about_store) is cut
    assert not [f for f in findings if f.severity is Severity.ERROR]
    if 0 < budget < 10_000:
        # A document that rashid did not ask for says nothing about the store.
        full = {(f.rule_id, f.severity, f.message) for f in validate_data(graph)}
        judged = [f for f in findings if f.severity is not Severity.INFO]
        assert {(f.rule_id, f.severity, f.message) for f in judged} <= full


def test_a_store_cut_by_the_budget_reads_no_more_documents(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """Its later documents would take bytes that another store of the object can use."""
    assets = {"s": _zarr_store(https_server, "s.zarr", 6)}
    root = https_server.routes["/s.zarr/zarr.json"].body
    https_server.routes["/s.zarr/0/zarr.json"] = Route(body=b"{" + b" " * 5000)

    validate_data(_graph(tmp_path, assets), download_budget=len(root) + 1000)

    assert _whole_gets(https_server) == ["/s.zarr/zarr.json"]


def test_a_local_zarr_store_is_not_counted(tmp_path: Path) -> None:
    asset = {"href": "./s.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    graph = _graph(tmp_path, {"s": asset})
    (tmp_path / "t" / "s.zarr").mkdir()
    (tmp_path / "t" / "s.zarr" / "zarr.json").write_text(
        '{"zarr_format": 3, "node_type": "group"}', encoding="utf-8"
    )
    assert validate_data(graph, download_budget=0) == validate_data(graph)


def test_a_reader_without_a_limit_of_its_own_stops_as_well(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """A caller's reader needs ``locate`` and ``stream`` only, and a chunk can be the whole file."""

    class Plain:
        def __init__(self, graph: CatalogGraph) -> None:
            inner = FilesystemHttpReader(graph)
            self.locate, self.stream = inner.locate, inner.stream

    asset = _asset(https_server, "x.png", _png(_MB), **{"file:size": 10})
    https_server.routes["HEAD /x.png"] = Route(status=405)
    graph = _graph(tmp_path, {"x": asset})

    findings = validate_data(graph, reader_factory=Plain, download_budget=_MB)

    assert _whole_gets(https_server) == []
    assert "the reader has no stream_limited method" in _note(findings)


def test_a_reader_that_gives_no_location_reads_nothing_over_https(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "x.png", _png(100))
    graph = _graph(tmp_path, {"x": asset})
    relative = _graph(tmp_path / "hosted", {"x": {**asset, "href": "./x.png"}})
    relative.base_url = https_server.url("")

    unchecked = _graph(tmp_path / "bare", {"x": {**asset, "file:checksum": None}})

    for case in (graph, relative, unchecked):
        integrity = IntegrityCoverage()
        findings = validate_data(
            case, reader_factory=StreamOnly, download_budget=1000, integrity=integrity
        )
        assert "#/assets/x" in _note(findings)
        status = "digest_unavailable" if case is unchecked else "deferred"
        assert [a.status for a in integrity.assets] == [status]
    assert https_server.seen == []


@pytest.mark.parametrize("stated", [True, False])
def test_a_read_within_the_budget_is_sent_once(
    https_server: HttpsServer, tmp_path: Path, stated: bool
) -> None:
    graph = _graph(tmp_path, {"x": _asset(https_server, "x.png", _png(100))})
    https_server.routes["/x.png"].length = stated

    assert validate_data(graph, download_budget=100) == []

    assert _whole_gets(https_server) == ["/x.png"]


def test_a_file_of_a_hosted_catalog_that_is_on_disk_is_read(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """The crawl fetches README.md, and an asset can name it."""
    asset = _asset(https_server, "README.md", _png(100), type="text/markdown", href="./README.md")
    asset["file:size"] = 7
    graph = _graph(tmp_path, {"x": asset})
    graph.base_url = https_server.url("")
    (tmp_path / "t" / "README.md").write_bytes(_png(100))
    assert validate_data(graph, download_budget=0) == validate_data(graph) != []


@pytest.mark.parametrize("size", [0, 100])
def test_a_refused_range_of_an_asset_with_no_file_fields(
    https_server: HttpsServer, tmp_path: Path, size: int
) -> None:
    """A 416 is the answer for an empty file, and some hosts give it for any file."""
    asset = _asset(https_server, "x.png", _png(size) if size else b"")
    del asset["file:checksum"], asset["file:size"]
    https_server.routes["GET /x.png"] = Route(416)
    findings = validate_data(_graph(tmp_path, {"x": asset}), download_budget=5)
    assert [(f.rule_id, f.severity) for f in findings] == (
        [("PTL-DAT-000", Severity.INFO)] if size else []
    )


def test_an_asset_that_the_reader_declines_is_not_counted(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """``--data-scope local`` declines every remote asset, whatever the budget."""
    graph = _graph(tmp_path, {"x": _asset(https_server, "x.png", _png(100))})
    findings = validate_data(graph, reader_factory=LocalOnlyReader, download_budget=5)
    assert findings == validate_data(graph, reader_factory=LocalOnlyReader)
    assert https_server.seen == []


def test_a_store_that_the_reader_cannot_place_is_counted(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    graph = _graph(tmp_path, {"s": _zarr_store(https_server, "s.zarr", 1)})
    findings = validate_data(graph, reader_factory=StreamOnly, download_budget=10_000)
    assert "#/assets/s" in _note(findings)
    assert https_server.seen == []


def test_a_url_that_names_no_host_is_reported_not_raised(tmp_path: Path) -> None:
    asset = {"href": "https:///x.png", "type": "image/png", "file:checksum": "1220" + "0" * 64}
    graph = _graph(tmp_path, {"x": asset})
    assert validate_data(graph, download_budget=5) == validate_data(graph)


def test_a_head_keeps_its_method_after_a_redirect(https_server: HttpsServer) -> None:
    """Python 3.11 follows it with a GET, which asks for the whole file."""
    https_server.routes["/old"] = Route(302, headers={"Location": https_server.url("new")})
    https_server.routes["/new"] = Route(body=_png(50))

    assert _store.head(https_server.url("old"), {})["content-length"] == "50"
    assert [s.method for s in https_server.seen] == ["HEAD", "HEAD"]


def test_the_budget_needs_the_default_validator(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {})
    with pytest.raises(ValueError, match="default validator"):
        validate_data(graph, lambda _node, _reader: [], download_budget=1)
    with pytest.raises(ValueError, match="negative"):
        validate_data(graph, download_budget=-1)


def test_the_option_reaches_the_pass_and_keeps_the_exit_code(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "big.png", _png(_MB), title="Big", description="A big picture.")
    graph = _graph(tmp_path, {"big": asset})
    root = str(graph.root_path)

    plain = CliRunner().invoke(main, ["check", root])
    limited = CliRunner().invoke(main, ["check", "--download-budget", "1000", root])

    assert limited.exit_code == plain.exit_code
    assert "download budget of 1000 bytes" in limited.output
    assert "download budget" not in plain.output
    report = validate(root, options=ValidationOptions(download_budget=1000))
    assert "1000 bytes" in _note(report.findings)


@pytest.mark.parametrize("extra", [["--no-data"], []])
def test_bad_uses_of_the_option_are_usage_errors(tmp_path: Path, extra: list[str]) -> None:
    root = str(_graph(tmp_path, {}).root_path)
    value = "10" if extra else "-1"
    result = CliRunner().invoke(main, ["check", "--download-budget", value, *extra, root])
    assert result.exit_code == 2


_NEEDS_GDAL = pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)


def _write_noise(path: Path) -> bytes:
    """A COG whose blocks do not compress, so a read of them all takes most of the file."""
    np, rasterio = pytest.importorskip("numpy"), pytest.importorskip("rasterio")
    shape: dict[str, Any] = {"height": 1024, "width": 1024, "count": 1, "dtype": "uint8"}
    with rasterio.open(path, "w", driver="COG", compress="deflate", **shape) as out:
        out.write(np.random.default_rng(0).integers(0, 255, (1, 1024, 1024), "uint8"))
    return path.read_bytes()


@pytest.mark.parametrize("fields", [["file:checksum"], []])
def test_a_file_longer_than_its_head_gets_no_pixel_read(
    https_server: HttpsServer, tmp_path: Path, fields: list[str]
) -> None:
    """GDAL has no byte limit, so a length that another answer refutes cannot allow it."""
    asset = _asset(https_server, "a.tif", b"II*\x00".ljust(9000), type="image/tiff")
    for name in {"file:size", "file:checksum"} - set(fields):
        del asset[name]
    https_server.routes["HEAD /a.tif"] = Route(body=b"x" * 100)
    graph = _graph(tmp_path, {"a": asset})
    (node,) = graph.iter("collection")
    reader = FilesystemHttpReader(graph)
    plan = make_plan(5000, [node], graph, reader=reader, deep_raster=True)
    limited = _EndableReader(reader, threading.Event(), plan)
    located = limited.locate(node, asset["href"])
    assert located is not None
    assert plan.allows_pixels(node, "a", located)

    check_within_budget("a", asset=asset, expected="tiff", node=node, reader=limited)

    assert not plan.allows_pixels(node, "a", located)


@_NEEDS_GDAL
@pytest.mark.parametrize(
    ("copies", "short", "whole", "pixels"),
    [(2, 0, True, True), (2, 1, True, False), (1, 1, False, False)],
)
def test_deep_raster_pixels_are_counted(
    tmp_path: Path, copies: int, short: int, whole: bool, pixels: bool
) -> None:
    """``--deep-raster`` reads every block, so it costs the raster's size once more."""
    body = _write_noise(tmp_path / "a.tif")
    with scenarios._remote_data(tmp_path) as target:
        asset = {
            "href": target.server.url("a.tif"),
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data"],
            "file:size": len(body),
            "file:checksum": "1220" + hashlib.sha256(body).hexdigest(),
        }
        graph = _graph(tmp_path / "c", {"a": asset})
        budget = copies * len(body) - short
        findings = validate_data(graph, deep_raster=True, download_budget=budget)
        gets = [s for s in target.server.seen() if s.method == "GET"]

    assert sum(s.sent for s in gets if "range" not in s.headers) == (len(body) if whole else 0)
    assert (sum(s.sent for s in gets if "range" in s.headers) > len(body) // 2) is pixels
    assert pixels or "#/assets/a" in _note(findings)
    assert not pixels or not [f for f in findings if "download budget" in f.message]


def _integrity_catalog(server: HttpsServer, root: Path) -> str:
    """One asset for each status, an asset in the catalog tree, and a Zarr store."""
    big = _png(20_000)
    thumb = {"roles": ["thumbnail"], "title": "T", "description": "A picture."}
    stated = _asset(server, "a-digest.png", big, **thumb)
    server.routes["/a-digest.png"].headers["x-amz-checksum-sha256"] = _b64(
        hashlib.sha256(big).digest()
    )
    wrong = _asset(server, "b-wrong.png", big, **thumb)
    wrong["file:checksum"] = "1220" + _OTHER.hex()
    server.routes["/b-wrong.png"].headers.update(server.routes["/a-digest.png"].headers)
    bare = _asset(server, "e-bare.png", _png(50), **thumb)
    del bare["file:checksum"]
    assets = {
        "a-digest": stated,
        "b-wrong": wrong,
        "c-size": _asset(server, "c-size.png", big, **{"file:size": 19_000}, **thumb),
        "d-later": _asset(server, "d-later.png", big, **{**thumb, "roles": ["data", "visual"]}),
        "e-bare": bare,
        "f-read": _asset(server, "f-read.png", _png(40), **{**thumb, "roles": []}),
        "g-local": {
            **_asset(server, "g.png", _png(60), **thumb),
            "href": "./g.png",
        },
        "h-store": _zarr_store(server, "s.zarr", 0),
        "h-upstream": {**_zarr_store(server, "s.zarr", 0), "roles": ["source"]},
        "i-gone": {**_asset(server, "gone.png", big, **thumb), "href": server.url("gone")},
        "j-no-href": {**thumb, "type": "image/png"},
    }
    graph = _graph(root, assets)
    (root / "t" / "g.png").write_bytes(_png(60))
    return str(graph.root_path)


def test_the_report_gives_each_asset_a_status_and_a_method(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    root = _integrity_catalog(https_server, tmp_path)
    args = ["check", "--download-budget", "1000", "--json", root]
    report = json.loads(CliRunner().invoke(main, args).output)

    integrity = report["integrity"]
    assert integrity["download_budget"] == 1000
    assert {
        a["asset"]: (a["status"], a["method"], a["size_verified"]) for a in integrity["assets"]
    } == {
        "a-digest": ("verified", "server_digest", True),
        "b-wrong": ("digest_mismatch", "server_digest", True),
        "c-size": ("size_mismatch", "headers", False),
        "d-later": ("deferred", "headers", True),
        "e-bare": ("digest_unavailable", "full_read", True),
        "f-read": ("verified", "full_read", True),
        "g-local": ("verified", "full_read", True),
        "i-gone": ("digest_unavailable", "none", False),
        "j-no-href": ("digest_unavailable", "none", False),
    }
    thumbnails = {
        "role": "thumbnail",
        "assets": 7,
        "size_declared": 6,
        "size_verified": 4,
        "checksum_declared": 5,
        "checksum_verified": 2,
    }
    by_role = {row["role"]: row for row in integrity["coverage"]["by_role"]}
    assert list(by_role) == ["data", "thumbnail", "visual", None]
    assert by_role["thumbnail"] == thumbnails
    (subtree,) = integrity["coverage"]["by_subtree"]
    assert (subtree["subtree"], subtree["assets"]) == ("t", 9)
    jsonschema.validate(report, json.loads(_REPORT_SCHEMA.read_text(encoding="utf-8")))


def test_the_text_report_gives_one_coverage_line_for_each_role(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    root = _integrity_catalog(https_server, tmp_path)
    lines = (
        CliRunner().invoke(main, ["check", "--download-budget", "1000", root]).output.splitlines()
    )
    start = lines.index("Assets with each file field, by role:")
    assert lines[start + 1 : start + 5] == [
        "  data: size 100% (100% verified), checksum 100% (0% verified)",
        "  thumbnail: size 85% (57% verified), checksum 71% (28% verified)",
        "  visual: size 100% (100% verified), checksum 100% (0% verified)",
        "  no role: size 100% (100% verified), checksum 100% (100% verified)",
    ]


def test_without_the_option_the_report_has_no_integrity_block(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    root = _integrity_catalog(https_server, tmp_path)
    assert "integrity" not in json.loads(CliRunner().invoke(main, ["check", "--json", root]).output)
    assert "by role:" not in CliRunner().invoke(main, ["check", root]).output


def test_a_wrong_size_with_a_right_digest_comes_from_the_headers(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    asset = _asset(https_server, "a.csv", _BODY, **{"type": "text/csv", "file:size": 7})
    https_server.routes["/a.csv"].headers["x-amz-checksum-sha256"] = _b64(_SHA)
    integrity = IntegrityCoverage(99, [AssetIntegrity("old", "old", "verified", "none")])

    validate_data(_graph(tmp_path, {"a": asset}), download_budget=3, integrity=integrity)

    (found,) = integrity.assets
    assert (found.status, found.method) == ("size_mismatch", "headers")
    assert found.checksum_verified
    assert integrity.download_budget == 3


def test_a_failed_read_is_not_deferred_by_a_pixel_read(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    body = b"II*\x00".ljust(100)
    asset = _asset(https_server, "a.tif", body, type="image/tiff", roles=["data"])
    https_server.routes["GET /a.tif"] = Route(403)
    integrity = IntegrityCoverage()

    graph = _graph(tmp_path, {"a": asset})
    validate_data(graph, deep_raster=True, download_budget=150, integrity=integrity)

    assert [(a.status, a.method) for a in integrity.assets] == [("digest_unavailable", "none")]


def test_an_unreachable_raster_is_not_deferred(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "a.tif", b"II*\x00".ljust(100), type="image/tiff")
    https_server.routes.clear()
    integrity = IntegrityCoverage()
    graph = _graph(tmp_path, {"a": asset})
    validate_data(graph, deep_raster=True, download_budget=0, integrity=integrity)
    assert [a.status for a in integrity.assets] == ["digest_unavailable"]


def test_a_pass_that_fails_keeps_the_results_before_the_failure(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    class Broken(FilesystemHttpReader):
        def locate(self, node: Node, href: str) -> Locator | None:
            if href == BUCKET_PROBE:
                raise MemoryError
            return super().locate(node, href)

    builder = CatalogBuilder(tmp_path)
    builder.collection("a", assets={"x": _asset(https_server, "x.png", _png(50))})
    builder.collection("b", assets={}, **{"partition:glob": "s3://bucket/parts/*.parquet"})
    graph = CatalogGraph.load(builder.write())
    integrity = IntegrityCoverage()
    findings = validate_data(graph, reader_factory=Broken, download_budget=99, integrity=integrity)
    assert [f.message for f in findings] == ["data validation could not run: "]
    assert [(a.path, a.status) for a in integrity.assets] == [("a/collection.json", "verified")]


def test_a_role_with_a_line_break_takes_one_line(https_server: HttpsServer, tmp_path: Path) -> None:
    asset = _asset(https_server, "a.png", _png(9), roles=["data\n  fake: size 0%"])
    root = str(_graph(tmp_path, {"a": asset}).root_path)
    output = CliRunner().invoke(main, ["check", "--download-budget", "9", root]).output
    (line,) = [line for line in output.splitlines() if "fake" in line and "verified" in line]
    assert line.startswith("  data\\n  fake: size 0%: size 100% (100% verified)")


def test_an_asset_at_the_root_is_in_the_subtree_of_the_root() -> None:
    found = [
        AssetIntegrity(path, "a", "deferred", "none") for path in ("catalog.json", "x/y/i.json")
    ]
    rows = IntegrityCoverage(1, found).by_subtree()
    assert [(row["subtree"], row["assets"]) for row in rows] == [(".", 1), ("x", 1)]
