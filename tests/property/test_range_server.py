"""The live pass against a host with correct HTTP range semantics, and with one fault at a time."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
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
    LIV_NOT_SERVED,
    LIV_RANGE,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://pub.example/c/"
_POLICY = {
    "accept-ranges": "bytes",
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "*",
    "access-control-expose-headers": "*",
}
_Edit = Callable[[str, dict[str, str], ProbeResponse], ProbeResponse]


def _correct(_method: str, _headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
    return answer


class _Host:
    """A file of ``size`` bytes served as RFC 9110 says; ``edit`` changes each answer."""

    def __init__(self, size: int, edit: _Edit = _correct) -> None:
        self.size = size
        self.edit = edit

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        return self.edit(method, headers, self._answer(method, headers))

    def _answer(self, method: str, headers: dict[str, str]) -> ProbeResponse:
        whole = ProbeResponse(200, {**_POLICY, "content-length": str(self.size)})
        asked = headers.get("Range", "").removeprefix("bytes=")
        if not asked or method != "GET":
            return whole
        first, last = (int(part) for part in asked.split("-"))
        last = min(last, self.size - 1)
        if first > last:
            return ProbeResponse(416, {**_POLICY, "content-range": f"bytes */{self.size}"})
        stated = {"content-range": f"Bytes {first}-{last}/{self.size}"}
        return ProbeResponse(206, {**_POLICY, **stated, "content-length": str(last - first + 1)})

    def get_range(self, url: str) -> ProbeResponse:
        return self.request("GET", url, {"Range": "bytes=0-0"})

    def head(self, url: str) -> ProbeResponse:
        return self.request("HEAD", url, {})

    def preflight(self, url: str) -> ProbeResponse:
        return ProbeResponse(204, _POLICY)


def _check(
    host: _Host, *, based: bool = True, strict: bool = False, coverage: LiveCoverage | None = None
) -> list[Finding]:
    asset: dict[str, Any] = {"href": f"{_BASE}x.parquet", "type": PARQUET_MEDIA_TYPE}
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"x": asset})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    base = _BASE if based else None
    findings = validate_live(graph, host, base_url=base, strict=strict, coverage=coverage)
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
    return headers.get("Range", "bytes=0-0") != "bytes=0-0"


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


def test_a_blocked_middle_is_reported_beside_hidden_headers() -> None:
    def edit(method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        if method == "GET" and _mid(headers):
            hidden = {"access-control-allow-origin": "https://other.example"}
        else:
            hidden = {"access-control-expose-headers": "ETag"}
        return replace(answer, headers={**answer.headers, **hidden})

    rules = sorted(f.rule_id for f in _check(_Host(100, edit)))
    assert rules == sorted([LIV_CORS_ORIGIN, LIV_CORS_EXPOSE])


@pytest.mark.parametrize("asked", ["bytes=50-65", None])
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


def test_a_new_version_does_not_excuse_an_ignored_range() -> None:
    def edit(_method: str, headers: dict[str, str], answer: ProbeResponse) -> ProbeResponse:
        whole = headers.get("Range") == "bytes=50-65"
        tag = {"etag": '"v2"' if whole else '"v1"'}
        return replace(
            answer, status=200 if whole else answer.status, headers={**answer.headers, **tag}
        )

    assert [f.rule_id for f in _check(_Host(100, edit))] == [LIV_RANGE]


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
