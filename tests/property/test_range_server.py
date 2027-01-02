"""The live pass against a host with correct HTTP range semantics, and with one fault at a time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Finding, LiveCoverage, Severity, validate_live
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_CORS_EXPOSE,
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_HTTP_VERSION,
    LIV_NOT_SERVED,
    LIV_RANGE,
    LIV_RANGE_CLIENTS,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse, _HeadCache, _note_http_version, _Target
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://pub.example/c/"
_POLICY = {
    "accept-ranges": "bytes",
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "*",
    "access-control-expose-headers": "*",
}
_ETAG = '"v1"'
_Edit = Callable[[str, dict[str, str], ProbeResponse], ProbeResponse]


def _correct(_method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
    return answer


class _Host:
    """A file of ``size`` bytes served as RFC 9110 says; ``edit`` changes each answer."""

    def __init__(self, size: int, edit: _Edit = _correct) -> None:
        self.size = size
        self.edit = edit

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        if url.endswith("no-such-file"):
            return self.edit("missing", headers, ProbeResponse(404, dict(_POLICY)))
        return self.edit(method, headers, self._answer(method, headers))

    def _answer(self, method: str, headers: dict[str, str]) -> ProbeResponse:
        policy = {**_POLICY, "etag": _ETAG}
        whole = ProbeResponse(200, {**policy, "content-length": str(self.size)})
        if headers.get("If-None-Match") == _ETAG:
            return ProbeResponse(304, policy)
        asked = headers.get("Range", "").removeprefix("bytes=")
        if not asked or method != "GET":
            return whole
        start, end = asked.split("-")
        first = int(start) if start else max(self.size - int(end), 0)
        last = min(int(end), self.size - 1) if start else self.size - 1
        if first > last:
            return ProbeResponse(416, {**policy, "content-range": f"bytes */{self.size}"})
        stated = {"content-range": f"Bytes {first}-{last}/{self.size}"}
        return ProbeResponse(206, {**policy, **stated, "content-length": str(last - first + 1)})

    def get_range(self, url: str) -> ProbeResponse:
        return self.request("GET", url, {"Range": "bytes=0-0"})

    def head(self, url: str) -> ProbeResponse:
        return self.request("HEAD", url, {})

    def preflight(self, url: str) -> ProbeResponse:
        return ProbeResponse(204, _POLICY)


def _check(
    host: _Host,
    *,
    based: bool = True,
    strict: bool = False,
    coverage: LiveCoverage | None = None,
    known: dict[str, int] | None = None,
) -> list[Finding]:
    asset: dict[str, Any] = {"href": f"{_BASE}x.parquet", "type": PARQUET_MEDIA_TYPE}
    base = _BASE if based else None
    builder = CatalogBuilder(Path("catalog"), self_base=base)
    builder.collection("t", assets={"x": asset})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    findings = validate_live(
        graph, host, base_url=base, strict=strict, coverage=coverage, known_statuses=known
    )
    return [f for f in findings if f.severity is not Severity.INFO]


_SIZES = st.integers(0, 40) | st.integers(0, 10**13)


@given(
    size=_SIZES,
    encoding=st.sampled_from([None, "identity", "aws-chunked", "Identity, aws-chunked"]),
)
def test_a_correct_host_has_no_finding(size: int, encoding: str | None) -> None:
    def edit(_method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        extra = {} if encoding is None else {"content-encoding": encoding}
        return replace(answer, headers={**answer.headers, **extra})

    found = _check(_Host(size, edit))

    # A ranged GET of an empty file cannot give a 206.
    assert [f.rule_id for f in found] == ([] if size else [LIV_RANGE])


def _mid(headers: dict[str, str]) -> bool:
    first, _, last = headers.get("Range", "bytes=0-0").removeprefix("bytes=").partition("-")
    return first != "" and 0 <= int(last) - int(first) < 16 and headers["Range"] != "bytes=0-0"


_MID_FAULTS: list[Callable[[ProbeResponse], ProbeResponse]] = [
    lambda answer: replace(answer, status=200),
    lambda answer: replace(answer, status=416),
    lambda answer: replace(answer, headers={**answer.headers, "content-length": "100"}),
    lambda answer: replace(answer, headers={**answer.headers, "content-range": "bytes 0-15/99"}),
    lambda answer: replace(answer, headers={**answer.headers, "content-range": "bytes 0-0"}),
    lambda answer: replace(answer, headers={**answer.headers, "content-encoding": "gzip"}),
]


@pytest.mark.parametrize("fault", _MID_FAULTS)
@given(size=st.integers(2, 10**12), based=st.booleans())
def test_a_host_that_fails_only_inside_the_file_is_reported(
    fault: Callable[[ProbeResponse], ProbeResponse], size: int, *, based: bool
) -> None:
    """One finding, an error only on a known publish host."""

    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        return fault(answer) if method == "GET" and _mid(headers) else answer

    (finding,) = _check(_Host(size, edit), based=based)

    assert finding.rule_id == LIV_RANGE
    assert finding.severity is (Severity.ERROR if based else Severity.WARNING)
    assert "middle" in finding.message or "gzip" in finding.message


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("status", "rule", "severity"),
    [
        (403, LIV_UNAVAILABLE, Severity.WARNING),
        (404, LIV_NOT_SERVED, Severity.ERROR),
        (429, LIV_UNAVAILABLE, None),
        (503, LIV_UNAVAILABLE, None),
    ],
)
def test_a_middle_that_gets_no_answer_says_so(
    status: int, rule: str, severity: Severity | None, strict: bool
) -> None:
    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        return replace(answer, status=status) if method == "GET" and _mid(headers) else answer

    (finding,) = _check(_Host(100, edit), strict=strict)

    by_mode = Severity.ERROR if strict else Severity.WARNING
    assert (finding.rule_id, finding.severity) == (rule, severity or by_mode)
    assert f" {status}" in finding.message


@pytest.mark.parametrize(
    ("status", "outcome"),
    [
        (403, "denied"),
        (404, "absent"),
        (503, "unreachable"),
        (None, "unreachable"),
        (416, "served"),
    ],
)
def test_the_middle_counts_in_the_coverage(status: int | None, outcome: str) -> None:
    """A file with no bytes past the first is not served, while a 416 is a fault of the ranges."""

    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if method != "GET" or not _mid(headers):
            return answer
        if status is None:
            raise OSError("connection reset")
        return replace(answer, status=status)

    coverage = LiveCoverage()
    _check(_Host(100, edit), coverage=coverage)
    assert (getattr(coverage, outcome), coverage.declared) == (1, 1)


def test_a_first_byte_from_elsewhere_is_reported() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if headers.get("Range") != "bytes=0-0":
            return answer
        return replace(answer, headers={**answer.headers, "content-range": "bytes 1-1/100"})

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_RANGE


@pytest.mark.parametrize(
    "stated", [{"content-range": "bytes 0/100"}, {"content-length": "100"}], ids=["bad", "long"]
)
def test_a_first_byte_with_a_wrong_header_is_reported(stated: dict[str, str]) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        first = headers.get("Range") == "bytes=0-0"
        return replace(answer, headers={**answer.headers, **stated}) if first else answer

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_RANGE
    assert "bytes=0-0 returned" in finding.message


def test_a_middle_that_hides_its_range_from_a_browser_is_reported() -> None:
    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        kept = {k: v for k, v in answer.headers.items() if "expose" not in k}
        return replace(answer, headers=kept) if method == "GET" and _mid(headers) else answer

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_CORS_EXPOSE
    assert "a GET of the middle" in finding.message


@pytest.mark.parametrize("status", [206, 302, 403, 404, 503])
@pytest.mark.parametrize("allowed", [False, True])
def test_a_redirect_that_blocks_the_middle_is_reported_whatever_follows(
    status: int, allowed: bool
) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if headers.get("Range") != "bytes=50-65":
            return answer
        hop = ProbeResponse(302, _POLICY if allowed else {}, url=f"{_BASE}x.parquet")
        failed = "https://cdn.example/y, which failed" if status == 302 else None
        if failed is not None:
            return replace(hop, failed=failed)
        return replace(answer, status=status, redirects=(hop,))

    rules = [f.rule_id for f in _check(_Host(100, edit))]
    assert rules.count(LIV_CORS_ORIGIN) == (not allowed)
    assert len(rules) == (not allowed) + (status != 206)


def test_a_middle_that_a_browser_cannot_read_is_a_cors_finding() -> None:
    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        kept = {k: v for k, v in answer.headers.items() if "allow-origin" not in k}
        return replace(answer, headers=kept) if method == "GET" and _mid(headers) else answer

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_CORS_ORIGIN


@pytest.mark.parametrize("total", [0, 1])
def test_a_range_that_states_another_size_than_the_head_is_reported(total: int) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        stated = {"content-range": f"bytes 0-0/{total}"} if "Range" in headers else {}
        return replace(answer, headers={**answer.headers, **stated})

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_RANGE
    assert "HEAD one of 100" in finding.message


def test_the_size_comes_from_the_head_when_the_range_does_not_state_it() -> None:
    asked: list[str] = []

    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        asked.append(headers.get("Range", ""))
        stated = answer.headers.get("content-range", "").rpartition("/")[0]
        return replace(answer, headers={**answer.headers, "content-range": f"{stated}/*"})

    assert _check(_Host(100, edit)) == []
    assert "bytes=50-65" in asked


def _recorder(sent: list[str]) -> _Edit:
    """Changes no answer, and keeps the Range of each request in ``sent``."""

    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        sent.append(headers.get("Range", ""))
        return answer

    return edit


def _without_cors(answer: ProbeResponse) -> ProbeResponse:
    kept = {k: v for k, v in answer.headers.items() if k != "access-control-allow-origin"}
    return replace(answer, headers=kept)


def _status(status: int) -> Callable[[ProbeResponse], ProbeResponse]:
    return lambda answer: replace(answer, status=status)


_Request = tuple[str, dict[str, str]]
_CLIENT_FAULTS: dict[
    str, tuple[Callable[[_Request], bool], Callable[[ProbeResponse], ProbeResponse]]
] = {
    "suffix range (bytes=-8) returned 200": (
        lambda r: r[1].get("Range", "").startswith("bytes=-"),
        _status(200),
    ),
    "suffix range (bytes=-8) returned Content-Range": (
        lambda r: r[1].get("Range", "").startswith("bytes=-"),
        lambda a: replace(a, headers={**a.headers, "content-range": "bytes 0-7/9"}),
    ),
    "revalidates its ETag returned 500": (lambda r: "If-None-Match" in r[1], _status(500)),
    "revalidates its ETag returned 200": (lambda r: "If-None-Match" in r[1], _status(200)),
    "usable Access-Control-Allow-Origin on its 304": (
        lambda r: "If-None-Match" in r[1],
        _without_cors,
    ),
    "usable Access-Control-Allow-Origin on its 404": (lambda r: r[0] == "missing", _without_cors),
    "suffix range (bytes=-8) hides Content-Range": (
        lambda r: r[1].get("Range", "").startswith("bytes=-"),
        lambda a: replace(a, headers={k: v for k, v in a.headers.items() if "expose" not in k}),
    ),
    "past the end of the file returned 400": (
        lambda r: r[1].get("Range") == "bytes=100-100",
        _status(400),
    ),
    "does not exist returned 302": (
        lambda r: r[0] == "missing",
        lambda a: replace(a, status=302, headers={**a.headers, "location": "http://pub.example/"}),
    ),
    "does not exist returned 500": (lambda r: r[0] == "missing", _status(500)),
    "usable Access-Control-Allow-Origin on its 416": (
        lambda r: r[1].get("Range") == "bytes=100-100",
        _without_cors,
    ),
    "suffix range (bytes=-8) returned Content-Encoding: gzip": (
        lambda r: r[1].get("Range", "").startswith("bytes=-"),
        lambda a: replace(a, headers={**a.headers, "content-encoding": "gzip"}),
    ),
    "past the end of the file returned 206": (
        lambda r: r[1].get("Range") == "bytes=100-100",
        _status(206),
    ),
    "past the end of the file returned 404": (
        lambda r: r[1].get("Range") == "bytes=100-100",
        _status(404),
    ),
    "past the end of the file returned 500": (
        lambda r: r[1].get("Range") == "bytes=100-100",
        _status(500),
    ),
    "HEAD with a Range header returned 416": (
        lambda r: r[0] == "HEAD" and "Range" in r[1],
        _status(416),
    ),
    "with Content-Length 1,": (
        lambda r: r[0] == "HEAD" and "Range" in r[1],
        lambda a: replace(a, headers={**a.headers, "content-length": "1"}),
    ),
}


@pytest.mark.parametrize("always", sorted(_CLIENT_FAULTS))
@given(faults=st.sets(st.sampled_from(sorted(_CLIENT_FAULTS)), max_size=3), based=st.booleans())
def test_each_request_that_a_client_cannot_use_is_in_the_one_warning(
    always: str, faults: set[str], *, based: bool
) -> None:
    """Never an error and never a second finding, however many requests fail."""
    applied: set[str] = set()

    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        for name in sorted({always, *faults}):
            matches, fault = _CLIENT_FAULTS[name]
            if matches((method, headers)):
                applied.add(name)
                return fault(answer)
        return answer

    (finding,) = _check(_Host(100, edit), based=based)

    assert (finding.rule_id, finding.severity) == (LIV_RANGE_CLIENTS, Severity.WARNING)
    assert all(name in finding.message for name in applied)


@pytest.mark.parametrize("status", [429, 503, None])
def test_a_host_that_stops_answering_gets_no_more_requests(status: int | None) -> None:
    """The requests for range readers go out last, and none of them can fail a strict run."""
    sent: list[str] = []

    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        sent.append(headers.get("Range", ""))
        if not sent[-1].startswith("bytes=-"):
            return answer
        if status is None:
            raise OSError("connection reset")
        return replace(answer, status=status)

    findings = _check(_Host(100, edit), strict=True)
    assert [f.severity for f in findings] == ([Severity.WARNING] if status is None else [])
    assert sent[-1] == "bytes=-8"


@pytest.mark.parametrize("status", [429, 503, None])
@pytest.mark.parametrize("crawled", [False, True])
def test_a_host_that_slows_down_on_a_link_gets_no_request_of_a_range_reader(
    status: int | None, crawled: bool
) -> None:
    sent: list[str] = []

    class _BusyLinks(_Host):
        def head(self, url: str) -> ProbeResponse:
            if url.endswith(".parquet"):
                return super().head(url)
            if status is None:
                raise OSError("connection reset")
            return ProbeResponse(200 if crawled else status, _POLICY)

    known = {f"{_BASE}catalog.json": status} if crawled and status is not None else {}
    _check(_BusyLinks(100, _recorder(sent)), known=known)
    assert "bytes=50-65" in sent
    assert not any(asked.startswith("bytes=-") for asked in sent)


def test_a_redirect_to_a_dead_host_ends_the_requests_of_a_range_reader() -> None:
    sent: list[str] = []

    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        asked = headers.get("Range", "")
        sent.append(asked)
        dead = "https://cdn.example/x, which failed: timed out"
        return replace(answer, status=302, failed=dead) if asked.startswith("bytes=-") else answer

    (finding,) = _check(_Host(100, edit))
    assert finding.rule_id == LIV_RANGE_CLIENTS
    assert "redirects to https://cdn.example/x, which failed" in finding.message
    assert sent[-1] == "bytes=-8"


@pytest.mark.parametrize("stopped", [None, "the redirect names a URL with credentials"])
def test_a_stopped_redirect_of_a_range_reader_says_why(stopped: str | None) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if not headers.get("Range", "").startswith("bytes=-"):
            return answer
        return ProbeResponse(302, _POLICY if stopped else {}, stopped=stopped)

    (finding,) = _check(_Host(100, edit))
    assert (str(stopped) in finding.message) is (stopped is not None)
    assert ("no usable Access-Control-Allow-Origin" in finding.message) is (stopped is None)


def _check_assets(host: _Host, assets: dict[str, Any]) -> list[Finding]:
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets=assets)
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    return validate_live(CatalogGraph.from_documents(Path("catalog"), documents), host)


@pytest.mark.parametrize("busy", ["asset", "store"])
def test_a_host_that_slows_down_late_gets_no_request_of_a_range_reader(busy: str) -> None:
    """Two publisher hosts lead to one CDN, and the CDN or a store on it asks to slow down."""
    sent: list[tuple[str, str]] = []

    class _Cdn(_Host):
        def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
            sent.append((url, headers.get("Range", "")))
            answer = super().request(method, url, headers)
            suffix = headers.get("Range", "").startswith("bytes=-")
            slow = suffix if busy == "asset" else url.endswith("zarr.json")
            return replace(
                answer, url="https://cdn.example/x", status=429 if slow else answer.status
            )

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    assets = {name: {**parquet, "href": f"https://{name}.example/x"} for name in "ab"}
    if busy == "store":
        store = {"href": "https://c.example/x.zarr", "type": "application/vnd.zarr; version=3"}
        assets["z"] = {**store, "roles": ["data"]}
    _check_assets(_Cdn(100), assets)

    suffixes = [url for url, asked in sent if asked.startswith("bytes=-")]
    assert suffixes == (["https://a.example/x"] if busy == "asset" else [])


@pytest.mark.parametrize(("sent", "stale"), [('W/"v1"', True), ('"v1"', True), ('W/"v2"', False)])
def test_a_weak_etag_names_the_same_version(sent: str, stale: bool) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if "If-None-Match" not in headers:
            return answer
        return ProbeResponse(200, {**_POLICY, "etag": sent})

    assert len(_check(_Host(100, edit))) == stale


def test_a_304_without_cors_headers_stops_only_a_script() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        return _without_cors(answer) if "If-None-Match" in headers else answer

    (finding,) = _check(_Host(100, edit))
    assert "a script that sets If-None-Match itself cannot read" in finding.message


def test_a_host_with_a_finding_gets_no_request_of_a_range_reader() -> None:
    sent: list[str] = []

    class _NoPreflight(_Host):
        def preflight(self, url: str) -> ProbeResponse:
            return ProbeResponse(403, {})

    (finding,) = _check(_NoPreflight(100, _recorder(sent)))
    assert finding.rule_id == LIV_CORS_PREFLIGHT
    assert not any(asked.startswith("bytes=-") for asked in sent)


def test_a_file_that_changed_since_its_etag_is_no_finding() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if "If-None-Match" not in headers:
            return answer
        return ProbeResponse(200, {**_POLICY, "etag": '"v2"'})

    assert _check(_Host(100, edit)) == []


@pytest.mark.parametrize(("based", "severity"), [(True, Severity.ERROR), (False, Severity.WARNING)])
def test_http_1_0_is_an_error_on_the_publish_host_only(based: bool, severity: Severity) -> None:
    sent: list[str] = []

    def old(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        sent.append(headers.get("Range", ""))
        return replace(answer, version=10)

    (finding,) = _check(_Host(100, old), based=based)

    assert (finding.rule_id, finding.severity) == (LIV_HTTP_VERSION, severity)
    assert not any(asked.startswith("bytes=-") for asked in sent)  # no request of a range reader


@pytest.mark.parametrize(
    ("href", "based", "severity"),
    [
        (None, True, Severity.ERROR),
        ("./x.zarr", True, Severity.ERROR),
        ("https://pub.example/x.zarr", False, Severity.WARNING),
        ("https://upstream.example/x.zarr", True, None),
    ],
    ids=["metadata", "store", "store-without-a-base", "upstream-store"],
)
def test_http_1_0_is_found_on_a_host_with_no_file_to_range(
    href: str | None, based: bool, severity: Severity | None
) -> None:
    class _Old(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            upstream = url.startswith("https://upstream.example/")
            old = upstream or href is None or url.endswith("zarr.json")
            return replace(super().get_range(url), version=10 if old else 11)

    builder = CatalogBuilder(Path("catalog"))
    store = {"href": href, "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    builder.collection("t", assets={} if href is None else {"x": store})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    findings = validate_live(graph, _Old(100), base_url=_BASE if based else None)
    found = [f.severity for f in findings if f.rule_id == LIV_HTTP_VERSION]
    assert found == ([] if severity is None else [severity])


def test_a_redirect_target_that_speaks_http_1_0_is_a_warning_once() -> None:
    def moved(_method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        hop = ProbeResponse(302, _POLICY, url=f"{_BASE}x.parquet", version=11)
        return replace(answer, url="https://cdn.example/x", redirects=(hop,), version=10)

    (finding,) = _check(_Host(100, moved))
    assert (finding.rule_id, finding.severity) == (LIV_HTTP_VERSION, Severity.WARNING)
    assert "cdn.example" in finding.message


@pytest.mark.parametrize("based", [False, True])
def test_a_host_of_an_asset_and_a_store_is_reported_once_for_http_1_0(based: bool) -> None:
    """Without a base, one note says why it is a warning, also when a store alone is old."""
    builder = CatalogBuilder(Path("catalog"))
    store = {"href": f"{_BASE}x.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    parquet = {"href": f"{_BASE}x.parquet", "type": PARQUET_MEDIA_TYPE}
    for name, assets in (("t", {"x": parquet, "z": store}), ("u", {"z": store})):
        builder.collections.clear()
        builder.collection(name, assets=assets)
        documents = {
            "catalog.json": builder.build(),
            f"{name}/collection.json": builder.collections[0].build(),
        }
        graph = CatalogGraph.from_documents(Path("catalog"), documents)
        host = _Host(100, lambda _method, _headers, answer: replace(answer, version=10))
        found = validate_live(graph, host, base_url=_BASE if based else None)
        assert sum(f.rule_id == LIV_HTTP_VERSION for f in found) == 1
        assert sum("hosting findings are warnings" in f.message for f in found) == (not based)


def test_a_middle_that_comes_from_an_http_1_0_host_is_found() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        middle = headers.get("Range") == "bytes=50-65"
        return replace(answer, url="https://cdn.example/x", version=10) if middle else answer

    (finding,) = _check(_Host(100, edit))
    assert (finding.rule_id, finding.severity) == (LIV_HTTP_VERSION, Severity.WARNING)


@pytest.mark.parametrize(("version", "checked"), [(None, "not_run"), (11, "sampled")])
def test_the_report_says_whether_a_version_was_seen(version: int | None, checked: str) -> None:
    coverage = LiveCoverage()
    edit = lambda _method, _headers, answer: replace(answer, version=version)  # noqa: E731
    _check(_Host(100, edit), coverage=coverage)
    assert coverage.checks["http_version"] == checked


def test_a_blocked_middle_is_reported_beside_hidden_headers() -> None:
    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if method == "GET" and _mid(headers):
            hidden = {"access-control-allow-origin": "https://other.example"}
        else:
            hidden = {"access-control-expose-headers": "ETag"}
        return replace(answer, headers={**answer.headers, **hidden})

    rules = sorted(f.rule_id for f in _check(_Host(100, edit)))
    assert rules == sorted([LIV_CORS_ORIGIN, LIV_CORS_EXPOSE])


@pytest.mark.parametrize("slow", ["GET", "HEAD", "OPTIONS", "drop"])
def test_a_required_request_that_slows_down_stops_the_others(slow: str) -> None:
    """The second host leads to the CDN of the first one, or its store drops the connection."""
    suffixes: list[str] = []

    class _Cdn(_Host):
        def _from(self, url: str, method: str, answer: ProbeResponse) -> ProbeResponse:
            busy = "//b." in url and method == slow
            return replace(
                answer, url="https://cdn.example/x", status=429 if busy else answer.status
            )

        def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
            suffixes.extend([url] if headers.get("Range", "").startswith("bytes=-") else [])
            answer = super().request(method, url, headers)
            return self._from(url, method, answer)

        def get_range(self, url: str) -> ProbeResponse:
            if url.endswith("zarr.json"):
                raise OSError("connection reset")
            return super().get_range(url)

        def head(self, url: str) -> ProbeResponse:
            return _Host.request(self, "HEAD", url, {})

        def preflight(self, url: str) -> ProbeResponse:
            return self._from(url, "OPTIONS", super().preflight(url))

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    assets = {name: {**parquet, "href": f"https://{name}.example/x"} for name in "ab"}
    if slow == "drop":
        kind = "application/vnd.zarr; version=3"
        assets = {"a": assets["a"], "z": {"href": "https://a.example/x.zarr", "type": kind}}
    _check_assets(_Cdn(100), assets)
    assert suffixes == []


@pytest.mark.parametrize("old", ["middle", "redirect"])
def test_a_host_that_leads_to_http_1_0_gets_no_request_of_a_range_reader(old: str) -> None:
    sent: list[str] = []

    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        _recorder(sent)(method, headers, answer)
        asked = sent[-1]
        if old == "middle" and asked == "bytes=50-65":
            return replace(answer, url="https://cdn.example/x", version=10)
        if old == "redirect" and asked == "bytes=0-0":
            hop = ProbeResponse(302, _POLICY, url=f"{_BASE}x.parquet", version=10)
            return replace(answer, url="https://cdn.example/x", version=11, redirects=(hop,))
        return answer

    (finding,) = _check(_Host(100, edit))
    assert (finding.rule_id, finding.severity) == (LIV_HTTP_VERSION, Severity.WARNING)
    assert "bytes=-8" not in sent


@pytest.mark.parametrize("asked", [None, "bytes=50-65", "bytes=-8", "bytes=100-100", "bytes=0-"])
def test_a_file_that_is_replaced_between_two_requests_is_no_fault(asked: str | None) -> None:
    replaced: list[str] = []

    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if headers.get("Range") != asked or (asked is None and method != "HEAD"):
            return replace(answer, headers={**answer.headers, "etag": '"v1"'})
        replaced.append(method)
        later = _Host(120)._answer(method, headers)
        return replace(later, headers={**later.headers, "etag": '"v2"'})

    assert _check(_Host(100, edit)) == []
    assert replaced


@pytest.mark.parametrize("status", [429, None])
def test_a_redirect_target_that_slows_down_stops_the_other_hosts(status: int | None) -> None:
    sent: list[str] = []
    calls: list[str] = []

    class _Shared(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            hop = ProbeResponse(302, _POLICY, url=url)
            return replace(super().get_range(url), url="https://cdn.example/x", redirects=(hop,))

        def preflight_hop(self, url: str, _origin: str) -> ProbeResponse:
            calls.append(url)
            if len(calls) == 1:
                return ProbeResponse(204, _POLICY)
            if status is None:
                raise OSError("connection reset")
            return ProbeResponse(status, _POLICY)

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    assets = {name: {**parquet, "href": f"https://{name}.example/x"} for name in "ab"}
    _check_assets(_Shared(100, _recorder(sent)), assets)
    assert len(calls) == 2
    assert "bytes=-8" not in sent


def test_a_new_version_does_not_excuse_an_ignored_range() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        whole = headers.get("Range") == "bytes=50-65"
        tag = {"etag": '"v2"' if whole else '"v1"'}
        return replace(
            answer, status=200 if whole else answer.status, headers={**answer.headers, **tag}
        )

    assert [f.rule_id for f in _check(_Host(100, edit))] == [LIV_RANGE]


def test_an_error_with_its_own_etag_is_judged() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        past = headers.get("Range") == "bytes=100-100"
        tag = {"etag": '"error-page"' if past else '"v1"'}
        return replace(answer, headers=tag if past else {**answer.headers, **tag})

    assert [f.rule_id for f in _check(_Host(100, edit))] == [LIV_RANGE_CLIENTS]


def test_a_host_that_drops_an_optional_request_gets_no_more_of_them() -> None:
    sent: list[str] = []

    class _Drops(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            if "//b." not in url:
                return super().get_range(url)
            hop = ProbeResponse(302, _POLICY, url=url)
            return replace(super().get_range(url), url="https://a.example/x", redirects=(hop,))

        def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
            if headers.get("Range") == "bytes=-8":
                sent.append(url)
                raise OSError("connection reset")
            return super().request(method, url, headers)

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    _check_assets(
        _Drops(100), {name: {**parquet, "href": f"https://{name}.example/x"} for name in "ab"}
    )
    assert sent == ["https://a.example/x"]


@given(
    st.lists(
        st.tuples(st.sampled_from([10, 11]), st.sampled_from([206, 302, 403, 404, 429, 503])),
        max_size=5,
    )
)
def test_an_error_or_a_redirect_over_http_1_0_counts_only_without_an_answer_over_1_1(
    answers: list[tuple[int, int]],
) -> None:
    catalog = CatalogBuilder(Path("catalog"))
    catalog.collection("t")
    graph = CatalogGraph.from_documents(
        Path("catalog"), {"t/collection.json": catalog.collections[0].build()}
    )
    rep = _Target(
        node=graph.nodes[PurePosixPath("t/collection.json")],
        key="x",
        url=f"{_BASE}x",
        declared_size=None,
        partial_read=True,
        pointer="/assets/x/href",
        subject="asset 'x'",
    )
    heads = _HeadCache(_Host(100))
    for version, status in answers:
        failed = "https://cdn.example/x, which failed" if status == 302 else None
        answer = ProbeResponse(status, {}, version=version, failed=failed)
        _note_http_version(rep, answer, heads)
    spoke = {version for version, _status in answers}
    assert bool(heads.old_hosts) == ((10, 206) in answers or spoke == {10})
    assert not heads.busy  # only a finding that stays keeps the range readers away


def test_denied_files_state_one_preflight_fault_once() -> None:
    class _Private(_Host):
        def get_range(self, _url: str) -> ProbeResponse:
            return ProbeResponse(403, _POLICY)

        def preflight(self, _url: str) -> ProbeResponse:
            return ProbeResponse(403, {})

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    assets = {name: {**parquet, "href": f"{_BASE}{name}"} for name in "abc"}
    found = _check_assets(_Private(100), assets)
    assert [f.rule_id for f in found].count(LIV_CORS_PREFLIGHT) == 1


def test_two_missing_files_that_differ_by_their_query_are_two_findings() -> None:
    class _Gone(_Host):
        def get_range(self, _url: str) -> ProbeResponse:
            return ProbeResponse(404, _POLICY)

    builder = CatalogBuilder(Path("catalog"))
    for name in "ab":
        asset = {"href": f"{_BASE}x?v={name}", "type": PARQUET_MEDIA_TYPE}
        builder.collection(name, assets={"x": asset})
    documents = {f"{c.build()['id']}/collection.json": c.build() for c in builder.collections}
    found = validate_live(CatalogGraph.from_documents(Path("catalog"), documents), _Gone(100))
    missing = [f.path for f in found if "404" in f.message and f.rule_id != LIV_UNAVAILABLE]
    assert missing == ["a/collection.json", "b/collection.json"]


def test_a_policy_that_is_reported_for_the_first_byte_is_not_reported_again() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if headers.get("Range") == "bytes=50-65":
            hop = ProbeResponse(302, {}, url=f"{_BASE}x.parquet")
            return ProbeResponse(403, {}, url="https://cdn.example/x", redirects=(hop,))
        kept = {k: v for k, v in answer.headers.items() if k != "access-control-allow-origin"}
        return replace(answer, headers=kept)

    found = [f.rule_id for f in _check(_Host(100, edit))]
    assert found.count(LIV_CORS_ORIGIN) == 1


@pytest.mark.parametrize(
    ("sent", "correct"),
    [
        ("bytes 50-65/90", True),
        ("bytes 50-59/60", True),
        ("bytes 50-65/*", True),
        ("bytes 50-59/*", True),
        ("bytes 51-66/90", False),
        ("bytes 51-66/*", False),
        ("bytes 50-64/90", False),
        ("", False),
    ],
)
def test_a_new_version_of_a_file_still_gives_the_bytes_asked_for(sent: str, correct: bool) -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if headers.get("Range") != "bytes=50-65":
            return replace(answer, headers={**answer.headers, "etag": '"v1"'})
        kept = {k: v for k, v in answer.headers.items() if k != "content-length"}
        return replace(answer, headers={**kept, "etag": '"v2"', "content-range": sent})

    found = _check(_Host(100, edit))
    assert [f.rule_id for f in found] == ([] if correct else [LIV_RANGE])
    assert "None" not in "".join(f.message for f in found)


@pytest.mark.parametrize("moved", [False, True])
@pytest.mark.parametrize("version", [None, 10, 11, 20])
def test_a_preflight_shows_that_a_proxy_sent_the_http_1_0_error(
    version: int | None, moved: bool
) -> None:
    def denied(_method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        error = replace(answer, status=403, version=10)
        if not moved:
            return error
        hop = ProbeResponse(302, _POLICY, url=f"{_BASE}x.parquet", version=11)
        return replace(error, url="https://cdn.example/x", redirects=(hop,))

    class _Proxied(_Host):
        def preflight(self, url: str) -> ProbeResponse:
            return replace(super().preflight(url), version=11 if moved else version)

        def preflight_hop(self, url: str, _origin: str) -> ProbeResponse:
            return replace(super().preflight(url), version=version)

    found = [f.rule_id for f in _check(_Proxied(100, denied))]
    assert (LIV_HTTP_VERSION in found) == (version == 10)


@pytest.mark.parametrize(
    ("status", "version", "old"),
    [(403, 11, False), (403, 10, True), (200, None, False), (404, None, True), (200, 10, True)],
)
def test_a_head_shows_that_a_proxy_sent_the_http_1_0_error(
    status: int, version: int | None, old: bool
) -> None:
    def denied(method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if method == "HEAD":
            return replace(answer, status=status, version=version)
        return replace(answer, status=403, version=10)

    class _OldPreflight(_Host):
        def preflight(self, url: str) -> ProbeResponse:
            return replace(super().preflight(url), version=10)

    found = [f.rule_id for f in _check(_OldPreflight(100, denied))]
    assert (LIV_HTTP_VERSION in found) == old


def test_a_cross_origin_head_shows_that_a_proxy_sent_the_http_1_0_error() -> None:
    class _Proxied(_Host):
        def head(self, _url: str) -> ProbeResponse:
            return ProbeResponse(404, dict(_POLICY))

        def preflight(self, url: str) -> ProbeResponse:
            return replace(super().preflight(url), version=10)

    def faulty(method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if method == "HEAD":
            return replace(answer, version=11)
        return replace(answer, status=416, version=10)

    assert LIV_HTTP_VERSION not in [f.rule_id for f in _check(_Proxied(100, faulty))]


@pytest.mark.parametrize(("version", "found"), [(11, []), (10, [Severity.ERROR])])
@pytest.mark.parametrize("moved", ["x.parquet", "x.zarr/zarr.json"])
def test_an_http_1_0_redirect_is_no_proof_when_its_host_serves_the_file_with_http_1_1(
    moved: str, version: int, found: list[Severity]
) -> None:
    """The file that redirects can come before or after the one that does not."""

    class _Redirects(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            answer = replace(super().get_range(url), version=version)
            if not url.endswith(moved):
                return answer
            hop = ProbeResponse(302, _POLICY, url=url, version=10)
            return replace(answer, url=f"{_BASE}new", redirects=(hop,))

    store = {"href": "./x.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    parquet = {"href": "./x.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"x": parquet, "z": store})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    findings = validate_live(graph, _Redirects(100), base_url=_BASE)
    assert [f.severity for f in findings if f.rule_id == LIV_HTTP_VERSION] == found


@pytest.mark.parametrize("names", ["ab", "ba"])
def test_an_http_1_0_redirect_alone_is_no_error_in_either_order(names: str) -> None:
    """Only the GET of the first file states a version, so the order decides what the pass sees."""

    class _Mixed(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            answer = replace(super().get_range(url), version=11)
            if "/r/" not in url:
                return answer
            hop = ProbeResponse(302, _POLICY, url=url, version=10)
            return replace(answer, url="https://cdn.example/b", redirects=(hop,))

    parquet = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    hrefs = zip(names, ("./m.parquet", "./r/b.parquet"), strict=True)
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={name: {**parquet, "href": href} for name, href in hrefs})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    findings = validate_live(graph, _Mixed(100), base_url=_BASE)
    found = [f.severity for f in findings if f.rule_id == LIV_HTTP_VERSION]
    assert found == ([] if names == "ab" else [Severity.WARNING])
