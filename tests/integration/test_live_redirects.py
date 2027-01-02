"""CORS along a redirect chain, as a browser checks it, with the real prober over local TLS.

https://fetch.spec.whatwg.org/#http-redirect-fetch and https://fetch.spec.whatwg.org/#cors-check
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import validate_live
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_NOT_SERVED,
    LIV_RANGE,
    LIV_UNAVAILABLE,
    ZAR_CORS,
)
from rashid_core.live import _PROBE_ORIGIN, Prober, ProbeResponse, _DefaultProber
from rashid_core.model import Finding, Severity
from tests._https import HttpsServer, Route, serving
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.integration

_POLICY = {
    "Accept-Ranges": "bytes",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Expose-Headers": "*",
}
_BODY = b"x" * 100
_ECHO = "echo"


@pytest.fixture(scope="module")
def hosts() -> Iterator[list[HttpsServer]]:
    """Three hosts, so a chain can leave an origin, reach a third one, and come back."""
    with serving() as a, serving() as b, serving() as c:
        yield [a, b, c]


@pytest.fixture(autouse=True)
def _forget(hosts: list[HttpsServer]) -> None:
    for host in hosts:
        host.routes.clear()
        host.seen.clear()


def _route(allow: str | None, **fields: object) -> Route:
    """An answer whose Access-Control-Allow-Origin is ``allow``, or the request's own Origin."""
    headers = dict(_POLICY)
    headers.update(fields.pop("headers", {}))  # type: ignore[call-overload]
    if allow is not None and allow != _ECHO:
        headers["Access-Control-Allow-Origin"] = allow
    return Route(headers=headers, echo_origin=allow == _ECHO, **fields)  # type: ignore[arg-type]


def _redirect(allow: str | None, location: str, status: int = 302) -> Route:
    return _route(allow, status=status, headers={"Location": location})


def _check(
    *urls: str, media_type: str = PARQUET_MEDIA_TYPE, prober: Prober | None = None
) -> list[Finding]:
    """The live findings for a catalog with one asset at each URL, without the notes."""
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        assets = {
            f"a{index}": {"href": url, "type": media_type, "roles": ["data"]}
            for index, url in enumerate(urls)
        }
        catalog.collection("roads", assets=assets)
        findings = validate_live(CatalogGraph.load(catalog.write()), prober or _DefaultProber())
    return [f for f in findings if f.severity is not Severity.INFO]


class _Case(NamedTuple):
    """What the first host, the second host, and the second host's preflight allow."""

    hop: str | None
    final: str | None
    preflight: str | None
    rule: str | None
    failing: int = 0  # the host whose URL the finding names


@pytest.mark.parametrize(
    "case",
    [
        _Case(None, "*", "*", LIV_CORS_ORIGIN, 0),
        _Case("*", _PROBE_ORIGIN, "*", LIV_CORS_ORIGIN, 1),
        _Case("*", "*", _PROBE_ORIGIN, LIV_CORS_PREFLIGHT, 1),
        _Case("*", "*", None, LIV_CORS_PREFLIGHT, 1),
        _Case("*", "*", "*", None),
        _Case(_PROBE_ORIGIN, "null", "null", None),
        _Case(_ECHO, _ECHO, _ECHO, None),
    ],
    ids=[
        "hop-without-cors",
        "final-allows-the-first-origin-only",
        "final-preflight-allows-the-first-origin-only",
        "final-preflight-without-cors",
        "any-origin-everywhere",
        "literal-null",
        "echoed-origin",
    ],
)
def test_a_redirect_to_another_origin_is_read_as_a_browser_reads_it(
    hosts: list[HttpsServer], case: _Case
) -> None:
    first, second, _third = hosts
    urls = [first.url("x.parquet"), second.url("x.parquet")]
    first.routes["/x.parquet"] = _redirect(case.hop, urls[1])
    first.routes["OPTIONS /x.parquet"] = _route("*", status=204)
    second.routes["/x.parquet"] = _route(case.final, body=_BODY)
    second.routes["OPTIONS /x.parquet"] = _route(case.preflight, status=204)

    findings = _check(urls[0])

    assert [f.rule_id for f in findings] == ([] if case.rule is None else [case.rule])
    assert all(urls[case.failing] in f.message for f in findings)
    sent = [(s.method, s.headers["origin"]) for s in second.seen if "origin" in s.headers]
    assert {("GET", "null"), ("OPTIONS", "null")} <= set(sent)
    assert {origin for _method, origin in sent} == {"null"}


def test_a_redirect_on_one_origin_keeps_the_origin(hosts: list[HttpsServer]) -> None:
    host = hosts[0]
    host.routes["/old"] = _redirect(_PROBE_ORIGIN, "/new")
    host.routes["/new"] = _route(_PROBE_ORIGIN, body=_BODY)
    for path in ("/old", "/new"):
        host.routes[f"OPTIONS {path}"] = _route(_PROBE_ORIGIN, status=204)

    assert _check(host.url("old")) == []
    assert {s.headers["origin"] for s in host.seen if "origin" in s.headers} == {_PROBE_ORIGIN}


def test_a_preflight_is_never_redirected(hosts: list[HttpsServer]) -> None:
    host = hosts[0]
    host.routes["/x"] = _route("*", body=_BODY)
    host.routes["OPTIONS /x"] = _redirect("*", "/preflight")
    host.routes["/preflight"] = _route("*", status=204)

    findings = _check(host.url("x"))

    assert [f.rule_id for f in findings] == [LIV_CORS_PREFLIGHT]
    assert "preflight returned 302" in findings[0].message
    assert "/preflight" not in {s.path for s in host.seen}


def test_a_browser_stops_at_a_redirect_with_credentials(hosts: list[HttpsServer]) -> None:
    host = hosts[0]
    target = host.base.replace("https://", "https://user:secret@") + "/new.png"
    host.routes["/old.png"] = _redirect("*", target)
    host.routes["/new.png"] = _route("*", body=_BODY)

    findings = _check(host.url("old.png"), media_type="image/png")

    assert [f.rule_id for f in findings] == [LIV_CORS_ORIGIN, LIV_UNAVAILABLE]
    assert "credentials" in findings[0].message
    assert "secret" not in findings[0].message
    assert "GET" not in {s.method for s in host.seen if s.path == "/new.png"}


@pytest.mark.parametrize(
    "location",
    [
        "https://user:secret@:443/new",
        "https://127.0.0.1:99999/new",
        "https://127.0.0.1:port/new",
        "https://user:secret@[broken/new",
    ],
    ids=["no-host", "port-out-of-range", "port-not-a-number", "open-bracket"],
)
def test_a_redirect_to_an_invalid_url_stops_the_read(
    hosts: list[HttpsServer], location: str
) -> None:
    hosts[0].routes["/old"] = _redirect("*", location)

    answer = _DefaultProber().get_range(hosts[0].url("old"))

    assert answer.status == 302
    assert answer.stopped == "the redirect names no valid https URL"


def test_a_bad_redirect_of_the_head_alone_is_not_called_a_get(hosts: list[HttpsServer]) -> None:
    host = hosts[0]
    host.routes["/x"] = _route("*", body=_BODY)
    host.routes["OPTIONS /x"] = _route("*", status=204)
    host.routes["HEAD /x"] = _redirect("*", host.url("y").replace("//", "//user:secret@"))
    host.routes["HEAD /y"] = Route(length=False)

    findings = _check(host.url("x"))

    assert [f.rule_id for f in findings] == [LIV_CORS_ORIGIN]
    assert "GET" not in findings[0].message


@pytest.mark.parametrize(("redirects", "stops"), [(20, False), (21, True)])
def test_a_browser_follows_twenty_redirects(
    hosts: list[HttpsServer], redirects: int, *, stops: bool
) -> None:
    host = hosts[0]
    for index in range(redirects):
        host.routes[f"/{index}"] = _redirect("*", f"/{index + 1}")
    host.routes[f"/{redirects}"] = _route("*", body=_BODY)

    findings = _check(host.url("0"), media_type="image/png")

    assert [f.rule_id for f in findings] == ([LIV_CORS_ORIGIN, LIV_UNAVAILABLE] if stops else [])
    assert all("more than 20 redirects" in f.message for f in findings[:1])


def test_a_stopped_redirect_leaves_the_range_check_to_another_asset(
    hosts: list[HttpsServer],
) -> None:
    host = hosts[0]
    host.routes["/a"] = _redirect("*", "https://:443/a")
    host.routes["/b"] = _route("*", body=_BODY, headers={"Accept-Ranges": "none"})
    host.routes["OPTIONS /b"] = _route("*", status=204)

    class ServedHeads(_DefaultProber):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"content-length": "100"}, url=url)

    findings = _check(host.url("a"), host.url("b"), prober=ServedHeads())

    assert [f.rule_id for f in findings] == [LIV_CORS_ORIGIN, LIV_RANGE]
    _, _, reason = findings[1].message.partition("range requests unsupported: ")
    assert reason == "no 'Accept-Ranges: bytes' header"  # the port of the host can hold "206"


@pytest.mark.parametrize("rule", [LIV_CORS_ORIGIN, LIV_CORS_PREFLIGHT])
def test_a_finding_does_not_print_the_signature_of_a_redirect(
    hosts: list[HttpsServer], rule: str
) -> None:
    first, second, _third = hosts
    first.routes["/x"] = _redirect("*", second.url("x?sig=secret"))
    first.routes["OPTIONS /x"] = _route("*", status=204)
    cors = rule == LIV_CORS_ORIGIN
    second.routes["/x?sig=secret"] = _route(None if cors else "*", body=_BODY)
    second.routes["OPTIONS /x?sig=secret"] = _route("*", status=204 if cors else 405)

    findings = _check(first.url("x"))

    assert [f.rule_id for f in findings] == [rule]
    assert second.url("x") in findings[0].message
    assert "secret" not in findings[0].message


def test_a_failed_redirect_preflight_does_not_print_a_signed_link(
    hosts: list[HttpsServer], catalog: CatalogBuilder
) -> None:
    first, second, _third = hosts
    first.routes["/x?sig=secret"] = _redirect("*", second.url("x"))
    first.routes["OPTIONS /x?sig=secret"] = _route("*", status=204)
    second.routes["/x"] = _route("*", body=_BODY)

    class _Drops(_DefaultProber):
        def preflight_hop(self, url: str, origin: str) -> ProbeResponse:
            raise OSError("connection reset")

    catalog.collection("roads", links=[{"rel": "pmtiles", "href": first.url("x?sig=secret")}])
    findings = validate_live(CatalogGraph.load(catalog.write()), _Drops())

    warned = [f.message for f in findings if "redirect target" in f.message]
    assert len(warned) == 1
    assert first.url("x") in warned[0]
    assert "secret" not in warned[0]


def test_a_redirect_location_goes_out_as_the_server_wrote_it(hosts: list[HttpsServer]) -> None:
    host = hosts[0]
    host.routes["/old"] = _redirect("*", "new%2Bname.bin")
    host.routes["/new%2Bname.bin"] = _route("*", body=_BODY)

    answer = _DefaultProber().get_range(host.url("old"))

    assert answer.status == 206
    assert answer.url == host.url("new%2Bname.bin")
    _DefaultProber().preflight_hop(answer.url, "null")
    assert [s.path for s in host.seen] == ["/old", "/new%2Bname.bin", "/new%2Bname.bin"]
    assert [hop.status for hop in answer.redirects] == [302]


def test_a_relative_redirect_resolves_under_a_non_ascii_directory(
    hosts: list[HttpsServer],
) -> None:
    host = hosts[0]
    host.routes["/%E6%9D%B1/old"] = _redirect("*", "new")
    host.routes["/%E6%9D%B1/new"] = _route("*", body=_BODY)

    assert _DefaultProber().get_range(host.base + "/東/old").status == 206


@pytest.mark.parametrize("media_type", [PARQUET_MEDIA_TYPE, "application/vnd.zarr; version=3"])
@pytest.mark.parametrize("final", [403, 404, 503])
def test_a_blocked_redirect_is_reported_whatever_the_target_answers(
    hosts: list[HttpsServer], media_type: str, final: int
) -> None:
    first, second, _third = hosts
    zarr = "zarr" in media_type
    path = "/t/zarr.json" if zarr else "/t"
    first.routes[path] = _redirect(None, second.url("x"))
    first.routes[f"OPTIONS {path}"] = second.routes["OPTIONS /x"] = _route("*", status=204)
    second.routes["/x"] = _route("*", status=final)

    rules = {f.rule_id for f in _check(first.url("t"), media_type=media_type)}

    missing = {LIV_NOT_SERVED} if final == 404 else set()
    expected = {ZAR_CORS} if zarr else {LIV_UNAVAILABLE, LIV_CORS_ORIGIN, *missing}
    assert rules == expected


def test_a_dead_redirect_target_preflight_does_not_stop_the_host(
    hosts: list[HttpsServer],
) -> None:
    first, second, _third = hosts
    first.routes["/x"] = _redirect("*", second.url("x?sig=secret"))
    first.routes["OPTIONS /x"] = _route("*", status=204)
    second.routes["/x?sig=secret"] = _route("*", body=_BODY)

    class DropsHop(_DefaultProber):
        def preflight_hop(self, url: str, origin: str) -> ProbeResponse:
            raise OSError(f"{url} timed out for {origin}")

    findings = _check(first.url("x"), prober=DropsHop())

    assert [f.rule_id for f in findings] == [LIV_UNAVAILABLE]
    assert "timed out" in findings[0].message
    assert "secret" not in findings[0].message
    assert any(s.method == "HEAD" for s in first.seen)


@pytest.mark.parametrize("status", [200, 403])
def test_a_signed_store_url_is_named_without_its_query(
    hosts: list[HttpsServer], catalog: CatalogBuilder, status: int
) -> None:
    host = hosts[0]
    store = {"href": host.url("t.zarr?sig=secret"), "type": "application/vnd.zarr; version=3"}
    host.routes["/t.zarr/zarr.json?sig=secret"] = _route("https://elsewhere.org", status=status)
    catalog.collection("roads", assets={"a0": {**store, "roles": ["data"]}})

    findings = validate_live(CatalogGraph.load(catalog.write()), _DefaultProber())

    judged = [f.message for f in findings if f.rule_id == ZAR_CORS]
    assert len(judged) == 1
    assert "secret" not in judged[0]


@pytest.mark.parametrize(
    ("hop", "final", "blocked"),
    [
        (None, "*", True),
        ("*", _PROBE_ORIGIN, True),
        ("*", "https://elsewhere.example.org", True),
        ("*", "*", False),
    ],
)
def test_a_zarr_store_behind_a_redirect_gets_the_same_check(
    hosts: list[HttpsServer], hop: str | None, final: str, *, blocked: bool
) -> None:
    first, second, _third = hosts
    first.routes["/t.zarr/zarr.json"] = _redirect(hop, second.url("zarr.json"))
    second.routes["/zarr.json"] = _route(final, body=b"{}")

    findings = _check(first.url("t.zarr"), media_type="application/vnd.zarr; version=3")

    assert [f.rule_id for f in findings] == ([ZAR_CORS] if blocked else [])
    assert all(first.url("t.zarr/zarr.json") in f.message for f in findings)


# --- the property: rashid's verdict is a browser's ------------------------------


class _Step(NamedTuple):
    """One URL of a chain: its host, and what its GET and its preflight answer."""

    host: int
    allow: str | None
    redirect: int
    preflight: int
    preflight_allow: str | None


_ALLOW = st.sampled_from(["*", "*", _ECHO, "null", _PROBE_ORIGIN, None])
_STEPS = st.builds(
    _Step,
    host=st.integers(0, 2),
    allow=_ALLOW,
    redirect=st.sampled_from([301, 302, 303, 307, 308]),
    preflight=st.sampled_from([200, 204, 204, 204, 302, 405]),
    preflight_allow=_ALLOW,
)


def _origins(steps: list[_Step]) -> list[str]:
    """The Origin at each step: every host is foreign to the page, so a change taints it for good."""
    hosts = [step.host for step in steps]
    return [
        _PROBE_ORIGIN if len(set(hosts[: index + 1])) == 1 else "null"
        for index in range(len(hosts))
    ]


def _browser_reads(steps: list[_Step]) -> bool:
    """A model of Fetch for a page on an origin that no host of the chain has."""
    for step, origin in zip(steps, _origins(steps), strict=True):
        if step.preflight not in (200, 204):
            return False
        if step.preflight_allow not in ("*", _ECHO, origin):
            return False
        if step.allow not in ("*", _ECHO, origin):
            return False
    return True


@given(steps=st.lists(_STEPS, min_size=1, max_size=5))
def test_the_cors_verdict_on_a_chain_is_a_browsers(
    hosts: list[HttpsServer], steps: list[_Step]
) -> None:
    for host in hosts:
        host.routes.clear()
        host.seen.clear()
    urls = [hosts[step.host].url(f"{index}.parquet") for index, step in enumerate(steps)]
    for index, step in enumerate(steps):
        routes, path = hosts[step.host].routes, f"/{index}.parquet"
        last = index == len(steps) - 1
        routes[path] = (
            _route(step.allow, body=_BODY)
            if last
            else _redirect(step.allow, urls[index + 1], step.redirect)
        )
        routes[f"OPTIONS {path}"] = _route(step.preflight_allow, status=step.preflight)

    rules = {f.rule_id for f in _check(urls[0])}

    sent = {s.path: s.headers["origin"] for host in hosts for s in host.seen if s.method == "GET"}
    assert [sent[f"/{index}.parquet"] for index in range(len(steps))] == _origins(steps)
    assert rules <= {LIV_CORS_ORIGIN, LIV_CORS_PREFLIGHT}
    assert (not rules) is _browser_reads(steps)
