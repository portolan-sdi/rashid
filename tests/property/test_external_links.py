"""Links to other hosts: one request each, and no answer of theirs fails a run (PORTO-CORE-073)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import LiveCoverage, Severity, validate_live
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import LIV_LINK_TARGET
from rashid_core.live import (
    _MAX_EXTERNAL_LINKS,
    ProbeResponse,
    _check_external_links,
    _HeadCache,
)
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://pub.example/c/"
_GOOD = {"access-control-allow-origin": "*", "content-length": "1"}
_GONE = (404, 410)
_FAILS = 0  # the connection fails
_STATUS = st.sampled_from([200, 302, *_GONE, 401, 403, 405, 429, 500, 501, _FAILS])
_LINK = st.fixed_dictionaries(
    {
        "rel": st.sampled_from(["via", "canonical", "license", "describedby", "about"]),
        "host": st.sampled_from(["a.example", "b.example:8443"]),
        "head": _STATUS,
        "get": _STATUS,
        "fragment": st.sampled_from(["", "#top"]),
    }
)


class _Web:
    """The publish host serves everything; each other URL names the two answers it gives."""

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def get_range(self, url: str) -> ProbeResponse:
        return ProbeResponse(206, _GOOD)

    def head(self, url: str) -> ProbeResponse:
        assert url.startswith(_BASE), "the publish-host checks reached another host"
        return ProbeResponse(200, _GOOD)

    preflight = head

    def request(self, _method: str, url: str, _headers: dict[str, str]) -> ProbeResponse:
        assert url.startswith(_BASE), "a link to another host needs the check for a private network"
        return ProbeResponse(200, _GOOD)

    def request_external(self, method: str, url: str, _headers: dict[str, str]) -> ProbeResponse:
        self.sent.append((method, url))
        head, get = url.rsplit("/", 2)[-2:]
        status = int(head if method == "HEAD" else get)
        if status == _FAILS:
            raise OSError("connection refused")
        return ProbeResponse(status, {})


def _check(links: list[dict[str, Any]]) -> tuple[list[Any], LiveCoverage, _Web]:
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", links=links)
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    web, coverage = _Web(), LiveCoverage()
    findings = validate_live(graph, web, base_url=_BASE, coverage=coverage, strict=True)
    return [f for f in findings if f.rule_id == LIV_LINK_TARGET], coverage, web


@given(links=st.lists(_LINK, max_size=8))
def test_only_a_page_that_is_gone_is_reported_and_only_as_info(links: list[dict[str, Any]]) -> None:
    hrefs = [
        (link["rel"], f"https://{link['host']}/{i}/{link['head']}/{link['get']}{link['fragment']}")
        for i, link in enumerate(links)
    ]
    findings, coverage, web = _check([{"rel": rel, "href": href} for rel, href in hrefs])

    asked = {url for _method, url in web.sent}
    gone = {
        href
        for (rel, href), link in zip(hrefs, links, strict=True)
        if href.partition("#")[0] in asked and link["head"] in _GONE and link["get"] in _GONE
    }
    assert {f.severity for f in findings} <= {Severity.INFO}
    assert len(findings) == len(gone)
    groups = coverage.external_links
    checked = [rel for rel, _href in hrefs if rel != "about"]
    counts = ("served", "absent", "denied", "unreachable", "other", "not_checked")
    assert sum(getattr(g, name) for g in groups for name in counts) == len(checked)
    assert sum(g.absent for g in groups) == len(gone)
    # A GET goes out only to confirm a missing page, and a host that failed gets no more requests.
    assert len(set(web.sent)) == len(web.sent)
    for method, url in web.sent:
        assert method == "HEAD" or int(url.rsplit("/", 2)[-2]) in _GONE


def test_one_run_asks_a_limited_number_of_urls() -> None:
    extra = 3
    hrefs = [f"https://a.example/{i:03}/200/200" for i in range(_MAX_EXTERNAL_LINKS + extra)]
    _findings, coverage, web = _check([{"rel": "via", "href": href} for href in hrefs])

    assert len(web.sent) == _MAX_EXTERNAL_LINKS
    (group,) = coverage.external_links
    assert (group.served, group.not_checked) == (_MAX_EXTERNAL_LINKS, extra)
    assert coverage.checks["external_links"] == "sampled"


def test_a_url_with_two_relations_is_asked_once() -> None:
    href = "https://a.example/0/404/404"
    findings, coverage, web = _check([{"rel": r, "href": href} for r in ("via", "license", "via")])

    assert web.sent == [("HEAD", href), ("GET", href)]
    assert [(g.rel, g.absent) for g in coverage.external_links] == [("license", 1), ("via", 1)]
    assert len(findings) == 2
    assert coverage.checks["external_links"] == "run"


@pytest.mark.parametrize("status", [429, 503, _FAILS])
def test_a_host_that_throttles_or_fails_gets_no_more_requests(status: int) -> None:
    hrefs = [f"https://a.example/{i}/{status}/200" for i in range(3)]
    other = "https://b.example/0/200/200"
    _findings, coverage, web = _check([{"rel": "via", "href": h} for h in [*hrefs, other]])

    assert sorted(web.sent) == [("HEAD", hrefs[0]), ("HEAD", other)]
    groups = {g.host: (g.served, g.unreachable, g.not_checked) for g in coverage.external_links}
    assert groups == {"a.example": (0, 1, 2), "b.example": (1, 0, 0)}


def test_a_link_with_credentials_is_not_asked() -> None:
    _findings, coverage, web = _check(
        [{"rel": "via", "href": "https://user:secret@a.example/0/404/404"}]
    )
    assert (web.sent, coverage.external_links) == ([], [])


def test_an_iri_and_its_uri_are_one_link() -> None:
    hrefs = ["https://a.example/\u6771/404/404", "https://a.example/%E6%9D%B1/404/404"]
    findings, coverage, web = _check([{"rel": "via", "href": href} for href in hrefs])
    assert [method for method, _url in web.sent] == ["HEAD", "GET"]
    assert (len(findings), coverage.external_links[0].absent) == (1, 1)


def test_a_link_without_a_scheme_is_an_https_link() -> None:
    hrefs = ["//a.example/0/404/404", "https://a.example/0/404/404"]
    _findings, coverage, web = _check([{"rel": "via", "href": href} for href in hrefs])
    assert {url for _method, url in web.sent} == {hrefs[1]}
    assert coverage.external_links[0].absent == 1


def test_a_host_that_asked_to_slow_down_gets_no_link_request() -> None:
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", links=[{"rel": "via", "href": "https://a.example/0/200/200"}])
    documents = {"t/collection.json": builder.collections[0].build()}
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    web = _Web()
    heads = _HeadCache(web)
    heads.busy.add("a.example")
    _findings, (group,) = _check_external_links(graph, _BASE, heads)
    assert (web.sent, group.not_checked) == ([], 1)
