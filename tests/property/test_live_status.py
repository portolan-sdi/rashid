"""The live pass judges each asset by its HTTP status before it reads any length."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import validate_live
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_HEAD_LENGTH,
    LIV_LINK_TARGET,
    LIV_NOT_SERVED,
    LIV_RANGE,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse
from rashid_core.model import Finding, Severity
from rashid_core.report import LiveCoverage
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://data.example.org/"
_GOOD = {
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "*",
    "access-control-expose-headers": "*",
    "accept-ranges": "bytes",
}
_MISSING = (404, 410)
_BUSY = (429, 500, 502, 503, 504)
_DENIED = (401, 403)
# 304, 405, 416 and 501 refuse the HEAD alone: the ranged GET of the same file succeeds.
_STATUSES = st.sampled_from([200, 200, 200, *_MISSING, *_BUSY, *_DENIED, 304, 405, 416, 501])


@dataclass(frozen=True)
class _Served:
    """One declared asset and what the host answers for it."""

    partial_read: bool
    declared: int | None
    status: int
    length: int | None
    get: int | None = None  # what the ranged GET answers whatever the HEAD says

    def ranged(self) -> int:
        """The status of the ranged GET."""
        if self.get is not None:
            return self.get
        return self.status if self.status in (*_MISSING, *_BUSY, *_DENIED) else 206


_ASSETS = st.lists(
    st.builds(
        _Served,
        partial_read=st.booleans(),
        declared=st.sampled_from([None, 9, 100]),
        status=_STATUSES,
        length=st.sampled_from([None, 9, 100]),
        get=st.sampled_from([None, None, 500, 503, 501]),
    ),
    min_size=1,
    max_size=6,
)


class _Host:
    """A host with a correct policy on every file it has, and bare answers for the rest."""

    def __init__(self, files: dict[str, _Served]) -> None:
        self.files = files

    def get_range(self, url: str) -> ProbeResponse:
        status = self.files[url].ranged()
        return ProbeResponse(status, _GOOD if status in (206, 501) else {})

    def head(self, url: str) -> ProbeResponse:
        served = self.files.get(url)
        if served is None:  # a metadata document of the catalog
            return ProbeResponse(200, {"content-length": "1"})
        length = {} if served.length is None else {"content-length": str(served.length)}
        return ProbeResponse(served.status, length)

    def preflight(self, url: str) -> ProbeResponse:
        settled = self.files[url].ranged() in (206, 501, *_DENIED)
        return ProbeResponse(204, _GOOD) if settled else ProbeResponse(self.files[url].status, {})


def _declare(served: _Served, url: str) -> dict[str, Any]:
    asset: dict[str, Any] = {
        "href": url,
        "type": PARQUET_MEDIA_TYPE if served.partial_read else "image/png",
        "roles": ["data"],
    }
    if served.declared is not None:
        asset["file:size"] = served.declared
    return asset


def _graph(assets: dict[str, Any]) -> CatalogGraph:
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets=assets)
        return CatalogGraph.load(catalog.write())


def _expected_rule(served: _Served) -> str | None:
    """The one check that reports the asset itself, read off its status alone where that settles it."""
    if served.status in _MISSING:
        return LIV_NOT_SERVED
    if served.status in _BUSY:
        return LIV_UNAVAILABLE
    if served.status in _DENIED or not served.partial_read:  # the host reports a denial once
        return None
    sized = served.length is not None and served.declared in (None, served.length)
    return None if served.status == 200 and sized else LIV_HEAD_LENGTH


def _range_fails(assets: list[_Served]) -> bool:
    """Whether the partial-read files show that the host cannot serve a range."""
    partial = [served for served in assets if served.partial_read]
    if not partial:
        return False
    first, *rest = partial
    if first.ranged() in _DENIED:  # the denied file stands for the host, and no other is asked
        return False
    # Another file answers for the host only if its HEAD did.
    tried = [first, *(s for s in rest if s.status not in (*_MISSING, *_BUSY))]
    refused = False
    for served in tried:
        answer = served.ranged()
        if answer in (206, 501):
            return answer == 501
        refused = refused or (served.status == 200 and answer >= 500)
    return refused


@example(assets=[_Served(True, None, 403, None, get=503)], based=True)
@example(assets=[_Served(True, 100, 404, 100, get=503)], based=True)
@example(assets=[_Served(True, 100, 200, 100, get=500)] * 3, based=True)
@example(assets=[_Served(True, None, 200, 9, get=503), _Served(True, None, 403, None)], based=True)
@example(
    assets=[
        _Served(True, None, 200, 9, get=503),
        _Served(True, None, 403, None),
        _Served(True, None, 200, 9),
    ],
    based=True,
)
@given(assets=_ASSETS, based=st.booleans())
def test_each_asset_is_judged_by_its_status_first(assets: list[_Served], *, based: bool) -> None:
    """A missing file gives one not-served finding, and only a served file a size mismatch.

    The host's CORS policy is correct, so the one host finding is a range no file can be read by.
    """
    files = {f"{_BASE}{index}.bin": served for index, served in enumerate(assets)}
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        declared = {f"a{i}": _declare(s, url) for i, (url, s) in enumerate(files.items())}
        catalog.collection("roads", assets=declared)
        graph = CatalogGraph.load(catalog.write())
        findings = validate_live(graph, _Host(files), base_url=_BASE if based else None)

    warned = [f for f in findings if f.severity is not Severity.INFO]
    asset_rules = {LIV_UNAVAILABLE, LIV_HEAD_LENGTH, LIV_NOT_SERVED}
    hosted = [f.rule_id for f in warned if f.rule_id not in asset_rules]
    assert hosted == ([LIV_RANGE] if _range_fails(assets) else [])
    for status in _DENIED:
        names = [f"(asset 'a{i}', role data)" for i, s in enumerate(assets) if s.status == status]
        denials = [f.message for f in warned if f"denied access with {status}" in f.message]
        assert len(denials) == min(1, len(names))
        assert all(f"to {len(names)} file(s)" in message for message in denials)
        assert all(name in message for message in denials for name in names)
    for index, served in enumerate(assets):
        own = [f for f in warned if f.message.startswith(f"asset 'a{index}'")]
        rule = _expected_rule(served)
        if served.status not in _BUSY:  # a failing GET may add its own warning
            own = [
                f for f in own if f.rule_id != LIV_UNAVAILABLE or "a ranged GET of" not in f.message
            ]
        assert [f.rule_id for f in own] == ([] if rule is None else [rule])
        if served.status != 200:
            assert all("does not match" not in f.message for f in own)
        if rule == LIV_NOT_SERVED:
            assert own[0].json_pointer == f"/assets/a{index}/href"
            assert own[0].severity is (Severity.ERROR if based else Severity.WARNING)


_LENGTHS = st.one_of(
    st.text(),
    st.text(st.characters(categories=["N"]), min_size=1),
    st.integers(min_value=0, max_value=6000).map(lambda digits: "9" * digits),
    st.integers(min_value=0, max_value=30).map(lambda zeros: "0" * zeros + "100"),
)


@example(length="\N{SUPERSCRIPT TWO}")
@example(length="9" * 5000)
@example(length="\u0661\u0660\u0660")  # Arabic digits, which int reads as 100
@example(length="0" * 17 + "100")
@given(length=_LENGTHS)
def test_any_content_length_is_judged_and_none_raises(length: str) -> None:
    """The header is foreign text: it either states the declared size or gives one finding."""
    url = f"{_BASE}0.bin"
    served = _Served(True, 100, 200, None)

    class _Stated(_Host):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"content-length": length})

    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets={"a0": _declare(served, url)})
        graph = CatalogGraph.load(catalog.write())
        findings = validate_live(graph, _Stated({url: served}))

    warned = [f.rule_id for f in findings if f.severity is not Severity.INFO]
    states_100 = length.endswith("100") and not length[:-3].strip("0")
    assert warned == ([] if states_100 else [LIV_HEAD_LENGTH])


@given(assets=_ASSETS, based=st.booleans(), dead=st.booleans())
def test_strict_only_turns_unreachable_files_into_errors(
    assets: list[_Served], *, based: bool, dead: bool
) -> None:
    """Only a file with no answer changes, only on a known publish host, and nothing is added."""
    files = {f"{_BASE}{index}.bin": served for index, served in enumerate(assets)}

    class _Dead(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            if dead:
                raise OSError("connection refused")
            return super().get_range(url)

    def check(*, strict: bool) -> list[Finding]:
        graph = _graph({f"a{i}": _declare(s, url) for i, (url, s) in enumerate(files.items())})
        base = _BASE if based else None
        return validate_live(graph, _Dead(files), base_url=base, strict=strict)

    lenient, strict = check(strict=False), check(strict=True)
    if not based:
        (note,) = [f for f in strict if f not in lenient]
        assert note.severity is Severity.WARNING
        assert "--live-strict has no effect" in note.message
        assert [f for f in strict if f is not note] == lenient
        return
    raised = [
        (old, new) for old, new in zip(lenient, strict, strict=True) if old.severity != new.severity
    ]
    for old, new in raised:
        assert old == replace(new, severity=Severity.WARNING)
        assert new.severity is Severity.ERROR
        assert "unreachable" in new.message or "failed" in new.message
    assert len(raised) == sum(
        "; unreachable" in f.message or "failed:" in f.message for f in lenient
    )


@given(
    assets=_ASSETS,
    elsewhere=st.integers(0, 3),
    copies=st.integers(1, 2),
    dies_after=st.none() | st.integers(0, 6),
)
def test_every_declared_asset_is_counted_once(
    assets: list[_Served], elsewhere: int, copies: int, dies_after: int | None
) -> None:
    """The six outcomes add up to the declared assets, also when the host goes down on the way."""
    files = {f"{_BASE}{index}.bin": served for index, served in enumerate(assets)}

    class _Mortal(_Host):
        asked = 0

        def _ask(self) -> None:
            self.asked += 1
            if dies_after is not None and self.asked > dies_after:
                raise OSError("connection reset")

        def get_range(self, url: str) -> ProbeResponse:
            self._ask()
            return super().get_range(url)

        def head(self, url: str) -> ProbeResponse:
            self._ask()
            return super().head(url)

    declared = {
        f"a{copy}-{i}": _declare(s, url)
        for copy in range(copies)
        for i, (url, s) in enumerate(files.items())
    }
    for index in range(elsewhere):
        declared[f"u{index}"] = {"href": f"https://upstream.example/{index}", "roles": ["data"]}
    coverage = LiveCoverage()
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets=declared)
        graph = CatalogGraph.load(catalog.write())
        validate_live(graph, _Mortal(files), base_url=_BASE, coverage=coverage)

    checks = coverage.checks
    assert (checks["size"] != "not_run") is (coverage.size_checked > 0)
    assert (checks["range"] == "sampled") is (coverage.range_checked > 0)
    assert coverage.declared == len(declared)
    assert coverage.not_probed == elsewhere
    assert coverage.size_checked <= len(declared) - elsewhere
    if dies_after is None:
        statuses = [s.status for s in assets]
        assert coverage.absent == copies * sum(s in _MISSING for s in statuses)
        assert coverage.denied == copies * sum(s in _DENIED for s in statuses)
        assert coverage.unreachable >= copies * sum(s in _BUSY for s in statuses)
        sized = [s for s in assets if s.partial_read and s.status == 200 and s.declared is not None]
        assert coverage.size_checked == copies * sum(s.length is not None for s in sized)
    elif dies_after == 0:
        assert coverage.unreachable == len(declared) - elsewhere


@pytest.mark.parametrize(
    ("get", "head", "dropped", "outcome"),
    [
        (404, 503, "", "absent"),
        (503, 404, "", "absent"),
        (503, 403, "", "denied"),
        (503, 405, "", "unreachable"),
        (206, 405, "", "other"),
        (206, 200, "", "served"),
        (206, 200, "head", "unreachable"),
        (404, 200, "head", "absent"),
    ],
)
def test_the_worst_settled_answer_decides_the_count(
    get: int, head: int, dropped: str, outcome: str
) -> None:
    url = f"{_BASE}0.bin"
    served = _Served(partial_read=True, declared=1, status=head, length=1, get=get)

    class _Drops(_Host):
        def head(self, url: str) -> ProbeResponse:
            if dropped:
                raise OSError("connection reset")
            return super().head(url)

    coverage = LiveCoverage()
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets={"a": _declare(served, url)})
        graph = CatalogGraph.load(catalog.write())
    validate_live(graph, _Drops({url: served}), base_url=_BASE, coverage=coverage)
    assert (getattr(coverage, outcome), coverage.declared) == (1, 1)


def test_each_check_that_judged_a_file_says_so() -> None:
    url = f"{_BASE}0.bin"
    served = _Served(partial_read=True, declared=1, status=200, length=1)
    coverage = LiveCoverage()
    validate_live(
        _graph({"a": _declare(served, url)}),
        _Host({url: served}),
        base_url=_BASE,
        coverage=coverage,
    )
    assert {name for name, status in coverage.checks.items() if status == "run"} >= {
        "anonymous_access",
        "size",
        "links",
    }
    assert (coverage.checks["range"], coverage.checks["cors"]) == ("sampled", "sampled")
    assert coverage.checks["external_links"] == "not_run"


@example(answers=["served", "drops", "drops", "missing"], linked=False)
@example(answers=["served", "drops", "drops", "missing"], linked=True)
@given(
    answers=st.lists(st.sampled_from(["served", "missing", "drops"]), min_size=1, max_size=6),
    linked=st.booleans(),
)
def test_a_dropped_head_hides_no_answer_that_came_before(
    answers: list[str], *, linked: bool
) -> None:
    """One warning for the host, and each missing file that the host answered for."""
    urls = {f"{_BASE}{index}.bin": answer for index, answer in enumerate(["served", *answers])}
    asked: list[str] = []

    class _Drops(_Host):
        def head(self, url: str) -> ProbeResponse:
            asked.append(url)
            if urls.get(url) == "drops":
                raise OSError("connection reset")
            return ProbeResponse(
                404 if urls.get(url) == "missing" else 200, {"content-length": "1"}
            )

    served = _Served(partial_read=True, declared=1, status=200, length=1)
    first, *rest = urls
    assets = {f"a{i}": _declare(served, url) for i, url in enumerate([first] if linked else urls)}
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        links = [{"rel": "about", "href": url} for url in rest] if linked else []
        catalog.collection("roads", assets=assets, links=links)
        graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, _Drops(dict.fromkeys(urls, served)), base_url=_BASE)

    rule = LIV_LINK_TARGET if linked else LIV_NOT_SERVED
    missing = [url for url in asked if urls.get(url) == "missing"]
    assert len([f for f in findings if f.rule_id == rule]) == len(missing)
    if answers[0] != "drops":  # the first request goes alone, and its failure ends the host
        assert len(missing) == answers.count("missing")
    assert sum("failed: connection reset" in f.message for f in findings) == ("drops" in answers)


def test_a_host_that_is_down_hides_no_link_that_the_crawl_found_missing() -> None:
    class _Down(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            raise OSError("connection refused")

        head = get_range

    url = f"{_BASE}0.bin"
    served = _Served(partial_read=True, declared=1, status=200, length=1)
    known = {f"{_BASE}AGENTS.md": 404, f"{_BASE}catalog.json": 200}
    findings = validate_live(
        _graph({"a": _declare(served, url)}),
        _Down({}),
        base_url=_BASE,
        known_statuses=known,
        coverage=(coverage := LiveCoverage()),
    )
    assert [f.rule_id for f in findings] == [LIV_UNAVAILABLE, LIV_LINK_TARGET]
    assert "GET https://" in findings[1].message  # the crawl sent no HEAD
    assert coverage.checks["links"] == "sampled"


def test_a_head_that_leaves_https_hides_no_link_that_the_crawl_found_missing() -> None:
    url = f"{_BASE}AGENTS.md"

    class _Moved(_Host):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(302, {"location": "http://pub.example/x"})

    served = _Served(partial_read=False, declared=None, status=200, length=1)
    findings = validate_live(
        _graph({"a": _declare(served, url)}),
        _Moved({url: served}),
        base_url=_BASE,
        known_statuses={url: 404},
    )
    assert [f.message for f in findings if f.rule_id == LIV_LINK_TARGET and "404" in f.message]


def test_a_denied_head_outweighs_a_get_that_drops() -> None:
    """The denied file stands in for the missing one, so it is asked for a range too."""

    class _Drops(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            if url.endswith("1.bin"):
                raise OSError("connection reset")
            return super().get_range(url)

    answers = {f"{_BASE}{index}.bin": status for index, status in enumerate([404, 403])}
    files = {
        url: _Served(partial_read=True, declared=1, status=status, length=1)
        for url, status in answers.items()
    }
    graph = _graph({f"a{i}": _declare(s, url) for i, (url, s) in enumerate(files.items())})
    coverage = LiveCoverage()
    validate_live(graph, _Drops(files), base_url=_BASE, coverage=coverage)
    assert (coverage.absent, coverage.denied) == (1, 1)


@pytest.mark.parametrize("second", [206, 503])
def test_one_file_settles_whether_the_host_serves_ranges(second: int) -> None:
    """A refusal counts when it stands, and not when the next file serves a range."""
    files = {
        f"{_BASE}{index}.bin": _Served(True, 1, 200, 1, get=get)
        for index, get in enumerate([503, second])
    }
    graph = _graph({f"a{i}": _declare(s, url) for i, (url, s) in enumerate(files.items())})
    coverage = LiveCoverage()
    validate_live(graph, _Host(files), base_url=_BASE, coverage=coverage)
    assert coverage.range_checked == 1


@pytest.mark.parametrize(("get", "anonymous"), [(206, "run"), (503, "run"), (None, "not_run")])
def test_one_settled_answer_checks_the_access_without_a_login(
    get: int | None, anonymous: str
) -> None:
    """A HEAD that the host answers settles it, whatever the ranged GET gives."""
    url = f"{_BASE}0.bin"
    status = 503 if get is None else 200
    served = _Served(partial_read=True, declared=1, status=status, length=1, get=get or 503)
    coverage = LiveCoverage()
    graph = _graph({"a": _declare(served, url)})
    validate_live(graph, _Host({url: served}), base_url=_BASE, coverage=coverage)
    assert coverage.checks["anonymous_access"] == anonymous


@pytest.mark.parametrize(
    ("status", "allowed", "cors"),
    [(206, True, "sampled"), (206, False, "sampled"), (404, True, "not_run")],
)
def test_a_zarr_store_counts_as_a_cors_check_when_it_settles_one(
    status: int, allowed: bool, cors: str
) -> None:
    class _Store(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(status, _GOOD if allowed else {})

    store = {"href": f"{_BASE}x.zarr", "type": "application/vnd.zarr; version=3"}
    coverage = LiveCoverage()
    validate_live(_graph({"z": {**store, "roles": ["data"]}}), _Store({}), coverage=coverage)
    assert coverage.checks["cors"] == cors


@pytest.mark.parametrize(("allowed", "cors"), [(True, "not_run"), (False, "sampled")])
def test_a_redirect_that_blocks_a_denied_file_is_a_cors_check(allowed: bool, cors: str) -> None:
    class _Moved(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            hop = ProbeResponse(302, _GOOD if allowed else {}, url=url)
            return ProbeResponse(403, {}, url=f"{url}2", redirects=(hop,))

    url = f"{_BASE}0.png"
    served = _Served(partial_read=False, declared=None, status=403, length=1)
    coverage = LiveCoverage()
    graph = _graph({"a": _declare(served, url)})
    validate_live(graph, _Moved({url: served}), base_url=_BASE, coverage=coverage)
    assert coverage.checks["cors"] == cors


def test_a_second_run_leaves_no_count_of_the_first() -> None:
    url = f"{_BASE}x"
    served = _Served(partial_read=True, declared=9, status=200, length=9)
    graph, coverage = _graph({"a": _declare(served, url)}), LiveCoverage()
    for _ in range(2):
        validate_live(graph, _Host({url: served}), base_url=_BASE, coverage=coverage)
    assert (coverage.served, coverage.size_checked, coverage.declared) == (1, 1, 1)

    validate_live(_graph({}), _Host({}), coverage=coverage)
    assert replace(coverage, checked_at=None) == LiveCoverage()


@pytest.mark.parametrize(
    ("status", "anonymous"), [(503, "not_run"), (302, "not_run"), (403, "sampled")]
)
@pytest.mark.parametrize("store", [False, True])
def test_only_a_settled_answer_checks_the_access_without_a_login(
    status: int, anonymous: str, store: bool
) -> None:
    """A redirect that blocks a browser says nothing about the file behind it."""
    url = f"{_BASE}0.zarr" if store else f"{_BASE}0.png"

    class _Moved(_Host):
        def get_range(self, url: str) -> ProbeResponse:
            hop = ProbeResponse(302, {}, url=url)
            away = {"location": "http://pub.example/x"}
            return ProbeResponse(status, away, url=f"{url}2", redirects=(hop,))

    served = _Served(partial_read=False, declared=None, status=503, length=1)
    asset = _declare(served, url)
    if store:
        asset["type"] = "application/vnd.zarr; version=3"
    coverage = LiveCoverage()
    validate_live(_graph({"a": asset}), _Moved({url: served}), coverage=coverage)
    settled = anonymous if store or status != 403 else "run"
    assert coverage.checks["anonymous_access"] == settled


@pytest.mark.parametrize("status", [401, 403, 405])
def test_a_head_that_the_host_refuses_is_reported_though_the_crawl_read_the_file(
    status: int,
) -> None:
    url = f"{_BASE}AGENTS.md"
    served = _Served(partial_read=False, declared=None, status=status, length=1)
    findings = validate_live(
        _graph({"a": _declare(served, url)}),
        _Host({url: served}),
        base_url=_BASE,
        known_statuses={url: 200},
    )
    (found,) = [f for f in findings if f.rule_id == LIV_LINK_TARGET]
    assert "HEAD" in found.message
    assert str(status) in found.message


def test_a_dead_redirect_of_a_head_hides_no_redirect_that_stopped_the_crawl() -> None:
    url = f"{_BASE}AGENTS.md"

    class _Dead(_Host):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(302, {}, failed="https://cdn.example/x, which failed")

    served = _Served(partial_read=False, declared=None, status=200, length=1)
    findings = validate_live(
        _graph({"a": _declare(served, url)}),
        _Dead({url: served}),
        base_url=_BASE,
        known_statuses={url: 302},
    )
    assert [f.message for f in findings if f.rule_id == LIV_LINK_TARGET and "GET" in f.message]


def test_a_missing_file_is_reported_once_though_its_head_drops() -> None:
    url = f"{_BASE}AGENTS.md"

    class _Drops(_Host):
        def head(self, url: str) -> ProbeResponse:
            raise OSError("connection reset")

    served = _Served(partial_read=False, declared=None, status=404, length=1)
    findings = validate_live(
        _graph({"a": _declare(served, url)}),
        _Drops({url: served}),
        base_url=_BASE,
        known_statuses={url: 404},
    )
    rules = [f.rule_id for f in findings]
    assert LIV_NOT_SERVED in rules
    assert LIV_LINK_TARGET not in rules


def test_a_head_of_a_pmtiles_link_settles_the_access_and_a_stopped_one_the_policy() -> None:
    url = f"{_BASE}x"
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets={}, links=[{"rel": "pmtiles", "href": url}])
        graph = CatalogGraph.load(catalog.write())
    served = _Served(partial_read=True, declared=None, status=200, length=1, get=503)
    coverage = LiveCoverage()
    validate_live(graph, _Host({url: served}), coverage=coverage)
    assert coverage.checks["anonymous_access"] == "sampled"

    class _Stopped(_Host):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(302, _GOOD, stopped="the redirect names a URL with credentials")

    validate_live(graph, _Stopped({url: served}), coverage=coverage)
    assert (coverage.checks["cors"], coverage.checks["anonymous_access"]) == ("sampled", "not_run")


def test_a_size_of_true_is_no_size_to_compare() -> None:
    served = _Served(partial_read=True, declared=True, status=200, length=1)
    coverage = LiveCoverage()
    validate_live(
        _graph({"a": _declare(served, f"{_BASE}a")}),
        _Host({f"{_BASE}a": served}),
        coverage=coverage,
    )
    assert coverage.size_checked == 0
