"""The live pass against a local TLS host with one hosting fault at a time, with the real prober."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import validate_live
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_HEAD_LENGTH,
    LIV_NOT_SERVED,
    LIV_OFF_HTTPS,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse, _DefaultProber
from tests._https import HttpsServer, Route, serving
from tests.conftest import CatalogBuilder
from tests.integration.test_live_redirects import _check

pytestmark = pytest.mark.integration

_POLICY = {
    "Accept-Ranges": "bytes",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Expose-Headers": "*",
}
_BODY = bytes(range(100))


@pytest.fixture(scope="module")
def module_host() -> Iterator[HttpsServer]:
    with serving() as server:
        yield server


@pytest.fixture
def host(module_host: HttpsServer) -> HttpsServer:
    _reset(module_host)
    return module_host


def _reset(host: HttpsServer) -> None:
    """A host that serves one file correctly."""
    host.routes.clear()
    host.seen.clear()
    host.routes["/x"] = Route(body=_BODY, headers=dict(_POLICY))
    host.routes["OPTIONS /x"] = Route(status=204, headers=dict(_POLICY))


def _without(*names: str) -> dict[str, str]:
    return {name: value for name, value in _POLICY.items() if name not in names}


# --- cross-origin HEAD (PORTO-CORE-086) ------------------------------------------


@pytest.mark.parametrize("media_type", [PARQUET_MEDIA_TYPE, "image/png"])
def test_a_host_that_denies_only_a_cross_origin_head_is_reported(
    host: HttpsServer, media_type: str
) -> None:
    host.routes["HEAD /x"] = Route(body=_BODY, headers=_without("Access-Control-Allow-Origin"))

    findings = _check(host.url("x"), media_type=media_type)

    assert [f.rule_id for f in findings] == [LIV_CORS_ORIGIN]
    assert "HEAD" in findings[0].message


def test_a_correct_host_gets_one_head_with_an_origin(host: HttpsServer) -> None:
    host.routes["/y"] = host.routes["/x"]
    assert _check(host.url("x"), host.url("y")) == []
    assert sum(s.method == "HEAD" and "origin" in s.headers for s in host.seen) == 1


class _OriginFails(_DefaultProber):
    """A HEAD with an Origin gets the answer of another path."""

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        return super().request(method, url + "-origin" * (method == "HEAD"), headers)


@pytest.mark.parametrize(
    ("status", "headers", "rules"),
    [
        (403, {}, [LIV_CORS_ORIGIN]),
        (405, {"Access-Control-Allow-Origin": "*"}, [LIV_CORS_ORIGIN]),
        (503, {}, [LIV_UNAVAILABLE]),
        (302, {"Location": "https://user:secret@127.0.0.1/", **_POLICY}, [LIV_CORS_ORIGIN]),
        (302, {"Location": "http://127.0.0.1/?secret", **_POLICY}, [LIV_OFF_HTTPS]),
    ],
    ids=["denied", "not-allowed", "busy", "bad-redirect", "off-https"],
)
def test_a_head_that_fails_only_with_an_origin_is_reported(
    host: HttpsServer, status: int, headers: dict[str, str], rules: list[str]
) -> None:
    host.routes["HEAD /x-origin"] = Route(status=status, headers=headers)

    findings = _check(host.url("x"), prober=_OriginFails())

    assert [f.rule_id for f in findings] == rules
    assert "HEAD" in findings[0].message
    assert "secret" not in f"{findings[0].message} {findings[0].actual}"


@pytest.mark.parametrize(
    ("media_type", "rule"), [(PARQUET_MEDIA_TYPE, LIV_HEAD_LENGTH), ("image/png", LIV_CORS_ORIGIN)]
)
def test_a_head_that_always_fails_is_reported_once(
    host: HttpsServer, media_type: str, rule: str
) -> None:
    host.routes["HEAD /x"] = Route(status=405, headers=dict(_POLICY))
    assert [f.rule_id for f in _check(host.url("x"), media_type=media_type)] == [rule]


def test_a_plain_head_and_a_cross_origin_head_fail_apart(host: HttpsServer) -> None:
    """One URL, where only the Origin header changes the answer."""
    host.routes["HEAD /x"] = Route(status=405, headers=dict(_POLICY), with_origin=Route(status=403))

    findings = _check(host.url("x"))

    assert [f.rule_id for f in findings] == [LIV_CORS_ORIGIN, LIV_HEAD_LENGTH]


def test_two_heads_that_redirect_to_two_bad_places_fail_apart(host: HttpsServer) -> None:
    refused = {"Location": "https://user:secret@127.0.0.1/", **_POLICY}
    off_https = {"Location": "http://127.0.0.1/", **_POLICY}
    host.routes["HEAD /x"] = Route(302, headers=refused, with_origin=Route(302, headers=off_https))

    rules = [f.rule_id for f in _check(host.url("x"))]

    assert rules == [LIV_OFF_HTTPS, LIV_UNAVAILABLE]


def test_a_plain_head_that_drops_hides_no_cross_origin_failure(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    """The file before it is still asked, because its turn comes first."""

    class _Drops(_DefaultProber):
        def head(self, url: str) -> ProbeResponse:
            if url.endswith("/x"):
                raise OSError("connection reset")
            return super().head(url)

    host.routes["HEAD /x"] = Route(status=405, headers=dict(_POLICY))
    types = {"a": "image/png", "x": PARQUET_MEDIA_TYPE}
    assets = {name: {"href": host.url(name), "type": kind} for name, kind in types.items()}
    catalog.collection("roads", assets=assets)

    findings = validate_live(CatalogGraph.load(catalog.write()), _Drops(), base_url=host.base)

    rules = {f.rule_id for f in findings}
    assert rules == {LIV_CORS_ORIGIN, LIV_NOT_SERVED, LIV_UNAVAILABLE}


def test_a_redirect_that_blocks_a_head_is_reported_whatever_follows(host: HttpsServer) -> None:
    headers = _without("Access-Control-Allow-Origin")
    host.routes["HEAD /x"] = Route(status=302, headers={**headers, "Location": "/busy"})
    host.routes["/busy"] = Route(status=503, headers=dict(_POLICY))

    rules = [f.rule_id for f in _check(host.url("x"))]

    assert rules == [LIV_CORS_ORIGIN, LIV_UNAVAILABLE]


def test_a_dropped_cross_origin_head_stops_no_other_check(host: HttpsServer) -> None:
    class _Drops(_DefaultProber):
        def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
            raise OSError(f"{method} {url} timed out")

    signed = "/x?sig=secret"
    host.routes[signed] = host.routes["/x"]
    host.routes[f"OPTIONS {signed}"] = Route(status=405, headers=dict(_POLICY))

    findings = _check(host.url(signed), prober=_Drops())

    assert [f.rule_id for f in findings] == [LIV_UNAVAILABLE, LIV_CORS_PREFLIGHT]
    assert "secret" not in findings[0].message
    assert any(s.method == "HEAD" for s in host.seen)


@pytest.mark.parametrize("crawled", [200, 404])
def test_a_crawl_status_is_not_compared_with_a_head(
    host: HttpsServer, catalog: CatalogBuilder, crawled: int
) -> None:
    """The crawl sent a GET, and only the two HEADs tell what the Origin changes."""
    url = host.url("t.pmtiles")
    catalog.collection("roads", links=[{"rel": "pmtiles", "href": url}])
    host.routes["/t.pmtiles"] = Route(body=_BODY, headers=dict(_POLICY))
    host.routes["HEAD /t.pmtiles"] = Route(status=405, headers=dict(_POLICY))

    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, base_url=host.base, known_statuses={url: crawled})

    rules = [f.rule_id for f in findings]
    assert LIV_CORS_ORIGIN not in rules
    assert LIV_HEAD_LENGTH in rules


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_no_transport_error_shows_a_signature(
    host: HttpsServer, catalog: CatalogBuilder, method: str
) -> None:
    class _Fails(_DefaultProber):
        def get_range(self, url: str) -> ProbeResponse:
            if method == "GET":
                raise OSError(f"error sending request for url ({url})")
            return super().get_range(url)

        def head(self, url: str) -> ProbeResponse:
            raise OSError(f"error sending request for url ({url})")

    catalog.collection("roads", links=[{"rel": "pmtiles", "href": host.url("x?sig=secret")}])
    host.routes["/x?sig=secret"] = host.routes["/x"]

    findings = validate_live(CatalogGraph.load(catalog.write()), _Fails(), base_url=host.base)

    assert any("error sending request" in f.message for f in findings)
    assert all("secret" not in f.message for f in findings)


@pytest.mark.parametrize("status", [401, 403, 404, 503])
def test_no_finding_shows_the_signature_of_a_link(
    host: HttpsServer, catalog: CatalogBuilder, status: int
) -> None:
    href = host.url("t.pmtiles?sig=secret")
    catalog.collection("roads", links=[{"rel": "pmtiles", "href": href}])
    host.routes["/t.pmtiles?sig=secret"] = Route(body=_BODY, headers=dict(_POLICY))
    for method in ("HEAD", "OPTIONS"):
        host.routes[f"{method} /t.pmtiles?sig=secret"] = Route(status=status)

    findings = validate_live(CatalogGraph.load(catalog.write()), base_url=host.base)

    assert any("t.pmtiles" in f.message for f in findings)
    assert all("secret" not in f.message for f in findings)


_ALLOW = st.sampled_from(["*", None, "https://elsewhere.example.org"])


@given(get=_ALLOW, head=_ALLOW)
def test_get_and_head_must_both_permit_the_read(
    module_host: HttpsServer, get: str | None, head: str | None
) -> None:
    """One finding when either method is denied, so one policy gives no second finding."""
    _reset(module_host)
    for key, allow in (("/x", get), ("HEAD /x", head)):
        headers = _without("Access-Control-Allow-Origin")
        if allow is not None:
            headers["Access-Control-Allow-Origin"] = allow
        module_host.routes[key] = Route(body=_BODY, headers=headers)

    rules = [f.rule_id for f in _check(module_host.url("x"))]

    assert rules == ([] if get == head == "*" else [LIV_CORS_ORIGIN])
