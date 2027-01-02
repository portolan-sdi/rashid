"""The live pass against a local TLS host with one hosting fault at a time, with the real prober."""

from __future__ import annotations

import json
import socket
from collections.abc import Iterator
from http import HTTPStatus
from typing import Any
from urllib.error import URLError
from urllib.request import Request

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import LiveCoverage, _store, validate_live
from rashid_core._href import containment_href, href_host
from rashid_core._media import PARQUET_MEDIA_TYPE, PMTILES_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_HEAD_LENGTH,
    LIV_HTTP_VERSION,
    LIV_LINK_TARGET,
    LIV_NOT_SERVED,
    LIV_OFF_HTTPS,
    LIV_RANGE,
    LIV_UNAVAILABLE,
    ZAR_CORS,
)
from rashid_core.live import ProbeResponse, _DefaultProber, _unprobeable_assets
from rashid_core.model import Severity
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
    host.http_1_0 = False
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
    plain = [s for s in host.seen if s.method == "HEAD" and "range" not in s.headers]
    assert sum("origin" in s.headers for s in plain) == 1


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

    assert rules == [LIV_OFF_HTTPS, LIV_CORS_ORIGIN]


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

    catalog.self_base = host.base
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
            if method == "GET":
                return super().request(method, url, headers)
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


# --- a redirect to a host that is down ---------------------------------------------


@pytest.fixture(scope="module")
def dead_url() -> Iterator[str]:
    """A URL on a port that refuses connections: it is bound and nothing listens."""
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        yield f"https://127.0.0.1:{closed.getsockname()[1]}/x?sig=secret"


def _moved(location: str, **headers: str) -> Route:
    return Route(status=302, headers={**_POLICY, "Location": location, **headers})


def test_a_dead_redirect_target_keeps_the_answers_of_the_publish_host(
    host: HttpsServer, dead_url: str
) -> None:
    """The redirect denies the read, its target is down, and the next asset is still checked."""
    host.routes["/a"] = _moved(dead_url, **{"Access-Control-Allow-Origin": "https://else.org"})
    host.routes["/x"] = Route(body=_BODY, headers=_without("Accept-Ranges"))

    findings = _check(host.url("a"), host.url("x"))

    rules = [f.rule_id for f in findings]
    assert rules == [LIV_UNAVAILABLE, LIV_CORS_ORIGIN, LIV_RANGE]
    named = containment_href(dead_url)
    assert f"redirects to {named}, which failed" in findings[0].message
    assert all("secret" not in f.message for f in findings)


def test_a_dead_redirect_target_is_connected_to_once(
    host: HttpsServer, dead_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every asset behind it is named, and each costs its own host one HEAD."""
    for path in ("/a", "/b", "/c"):
        host.routes[path] = _moved(dead_url)
    sent: list[str] = []
    send = _store._send_probe

    def record(request: Request) -> tuple[int, Any, int | None]:
        sent.append(href_host(request.full_url))
        return send(request)

    monkeypatch.setattr(_store, "_send_probe", record)

    findings = _check(*(host.url(name) for name in "abc"))

    assert ["asset 'a" in f.message for f in findings] == [True, False, True, True]
    assert "did not run" in findings[1].message
    assert sorted(s.path for s in host.seen if s.method == "HEAD") == ["/a", "/b", "/c"]
    assert sent.count(href_host(dead_url)) == 1


@pytest.mark.parametrize(
    ("target", "error"),
    [("", URLError("refused")), ("localhost", ConnectionResetError("connection reset"))],
    ids=["same-host", "one-file-of-another-host"],
)
def test_one_failed_redirect_does_not_condemn_a_host_that_is_up(
    host: HttpsServer, monkeypatch: pytest.MonkeyPatch, target: str, error: OSError
) -> None:
    base = host.base.replace("127.0.0.1", target) if target else ""
    host.routes["/a"] = _moved(f"{base}/broken")
    host.routes["/b"] = _moved(f"{base}/x")
    send = _store._send_probe

    def drop(request: Request) -> tuple[int, Any, int | None]:
        if request.full_url.endswith("/broken"):
            raise error
        return send(request)

    monkeypatch.setattr(_store, "_send_probe", drop)
    prober = _DefaultProber()

    assert prober.get_range(host.url("a")).failed is not None
    assert prober.get_range(host.url("b")).status == 206


def test_a_dead_target_is_named_when_the_get_failed_otherwise(
    host: HttpsServer, dead_url: str
) -> None:
    host.routes["/x"] = Route(status=503)
    host.routes["HEAD /x"] = _moved(dead_url)

    findings = _check(host.url("x"))

    assert sum("returned 503" in f.message for f in findings) == 1
    assert sum("which failed" in f.message for f in findings) == 1


def test_a_busy_head_is_named_when_the_get_met_a_dead_target(
    host: HttpsServer, dead_url: str
) -> None:
    host.routes["/x"] = _moved(dead_url)
    host.routes["HEAD /x"] = Route(status=503)

    findings = _check(host.url("x"))

    assert sum("returned 503" in f.message for f in findings) == 1
    assert sum("which failed" in f.message for f in findings) == 1


def test_two_heads_that_meet_two_dead_targets_are_named_apart(
    host: HttpsServer, dead_url: str
) -> None:
    other = dead_url.replace("127.0.0.1", "localhost")
    host.routes["HEAD /x"] = _moved(dead_url)
    host.routes["HEAD /x"].with_origin = _moved(other)

    messages = [f.message for f in _check(host.url("x"))]

    assert sum("https://localhost:" in message for message in messages) == 1
    assert sum("which failed" in message for message in messages) == 2


def test_an_asset_behind_a_dead_target_does_not_stop_the_next(
    host: HttpsServer, dead_url: str
) -> None:
    """The ranged GET goes to another asset, so only the HEAD meets the dead target."""
    host.routes["/b"] = _moved(dead_url)
    host.routes["/c"] = Route(status=404)

    findings = _check(host.url("x"), host.url("b"), host.url("c"))

    assert [f.rule_id for f in findings] == [LIV_UNAVAILABLE, LIV_NOT_SERVED]


def test_a_zarr_store_behind_a_dead_target_is_not_judged(
    host: HttpsServer, dead_url: str, catalog: CatalogBuilder
) -> None:
    host.routes["/t.zarr/zarr.json"] = _moved(dead_url)
    store = {"href": host.url("t.zarr"), "type": "application/vnd.zarr; version=3"}
    catalog.collection("roads", assets={"a": {**store, "roles": ["data"]}})

    findings = validate_live(CatalogGraph.load(catalog.write()))

    (finding,) = [f for f in findings if f.rule_id == ZAR_CORS]
    assert finding.severity is Severity.INFO
    assert "was not checked" in finding.message


def test_a_link_behind_a_dead_target_is_unreachable_not_broken(
    host: HttpsServer, dead_url: str, catalog: CatalogBuilder
) -> None:
    host.routes["/AGENTS.md"] = _moved(dead_url)
    host.routes["/catalog.json"] = Route(body=b"{}", headers=dict(_POLICY))

    findings = validate_live(CatalogGraph.load(catalog.write()), base_url=host.base)

    broken = [f.message for f in findings if f.rule_id == LIV_LINK_TARGET]
    assert len(broken) == 1
    assert "README.md" in broken[0]
    assert any("AGENTS.md" in f.message and "which failed" in f.message for f in findings)


@pytest.mark.parametrize(("crawled", "broken"), [(404, True), (200, False)])
def test_a_link_that_the_crawl_found_missing_stays_an_error(
    host: HttpsServer, dead_url: str, catalog: CatalogBuilder, crawled: int, *, broken: bool
) -> None:
    catalog.collection(
        "roads",
        assets={"a": {"href": host.url("t.pmtiles"), "type": "application/vnd.pmtiles"}},
        links=[{"rel": "pmtiles", "href": host.url("t.pmtiles")}],
    )
    host.routes["/t.pmtiles"] = _moved(dead_url)

    findings = validate_live(
        CatalogGraph.load(catalog.write()),
        base_url=host.base,
        known_statuses={host.url("t.pmtiles"): crawled},
    )

    named = [f for f in findings if f.rule_id == LIV_LINK_TARGET and "t.pmtiles" in f.message]
    assert bool(named) is broken


def test_a_cross_origin_head_behind_a_dead_target_is_unreachable(
    host: HttpsServer, dead_url: str
) -> None:
    host.routes["HEAD /x-origin"] = _moved(dead_url)

    findings = _check(host.url("x"), prober=_OriginFails())

    assert [f.rule_id for f in findings] == [LIV_UNAVAILABLE]
    assert "a cross-origin HEAD of" in findings[0].message


def test_a_head_redirect_that_denies_the_read_is_reported_beside_its_dead_target(
    host: HttpsServer, dead_url: str
) -> None:
    host.routes["HEAD /x"] = _moved(dead_url, **{"Access-Control-Allow-Origin": "https://else.org"})

    rules = [f.rule_id for f in _check(host.url("x"))]

    assert rules == [LIV_CORS_ORIGIN, LIV_UNAVAILABLE]


def test_a_redirect_target_that_answers_again_is_asked_again(host: HttpsServer) -> None:
    dead = {href_host(host.url("")): "connection refused"}
    _store.probe(host.url("x"), "GET", {}, dead=dead)
    assert dead == {}


@given(chain=st.lists(st.sampled_from(["*", None]), min_size=1, max_size=4))
def test_a_dead_end_never_hides_the_redirect_that_blocks_the_read(
    module_host: HttpsServer, dead_url: str, chain: list[str | None]
) -> None:
    """Whatever the length of the chain, the dead target is named and the first bad hop too."""
    _reset(module_host)
    for index, allow in enumerate(chain):
        last = index == len(chain) - 1
        route = _moved(dead_url if last else f"/{index + 1}")
        if allow is None:
            del route.headers["Access-Control-Allow-Origin"]
        module_host.routes[f"/{index}"] = route

    findings = _check(module_host.url("0"), media_type="image/png")

    blocked = [f.message for f in findings if f.rule_id == LIV_CORS_ORIGIN]
    assert len(blocked) == (1 if None in chain else 0)
    assert all(module_host.url(str(chain.index(None))) in message for message in blocked)
    assert any("which failed" in f.message for f in findings)


# --- a denied file in place of a missing one -----------------------------------------


def test_a_denied_file_does_not_end_the_search_for_a_readable_one(host: HttpsServer) -> None:
    host.routes["/b"] = Route(status=403)
    host.routes["OPTIONS /b"] = Route(status=204, headers=dict(_POLICY))
    host.routes["/x"] = Route(body=_BODY, headers=_without("Access-Control-Allow-Origin"))

    rules = {f.rule_id for f in _check(host.url("missing"), host.url("b"), host.url("x"))}

    assert rules == {LIV_UNAVAILABLE, LIV_CORS_ORIGIN, LIV_NOT_SERVED}


def test_a_denial_is_the_redirect_targets_own(host: HttpsServer) -> None:
    with serving() as private:
        for name in ("x", "y"):
            host.routes[f"/{name}"] = _moved(private.url(name), **_POLICY)
            private.routes[f"/{name}"] = Route(status=403)
        host.routes["/z"] = Route(status=403)

        findings = _check(*(host.url(name) for name in "xyz"))

    messages = sorted(f.message for f in findings if "denied access with 403" in f.message)
    hosts = [(href_host(private.base), 2), (href_host(host.base), 1)]
    assert len(messages) == 2
    for name, count in hosts:
        (message,) = [m for m in messages if m.startswith(f"host '{name}'")]
        assert f"to {count} file(s)" in message


# --- a preflight that gets no answer -------------------------------------------------


class _DropsOptions(_DefaultProber):
    """The host closes the connection on every OPTIONS request."""

    def preflight(self, url: str) -> ProbeResponse:
        raise OSError(f"{url} connection reset")


@given(ranges=st.booleans(), origin=st.booleans(), exposed=st.booleans(), sized=st.booleans())
def test_a_dropped_preflight_hides_no_answer(
    module_host: HttpsServer, *, ranges: bool, origin: bool, exposed: bool, sized: bool
) -> None:
    """The findings of the GET and of each HEAD stay, and one warning is added for the preflight."""
    _reset(module_host)
    absent = {
        "Accept-Ranges": ranges,
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Expose-Headers": exposed,
    }
    headers = _without(*(name for name, kept in absent.items() if not kept))
    module_host.routes["/x?sig=secret"] = Route(body=_BODY, headers=headers)
    module_host.routes["OPTIONS /x?sig=secret"] = Route(status=204, headers=dict(_POLICY))
    if not sized:
        module_host.routes["HEAD /x?sig=secret"] = Route(length=False, headers=headers)
    url = module_host.url("x?sig=secret")

    answered = _check(url)
    dropped = _check(url, prober=_DropsOptions())

    (warning,) = [f for f in dropped if f not in answered]
    assert warning.rule_id == LIV_UNAVAILABLE
    assert "CORS preflight" in warning.message
    assert "secret" not in warning.message
    assert [f for f in dropped if f != warning] == answered


# --- HTTP version (PORTO-CORE-044) -----------------------------------------------


@given(
    status=st.sampled_from([200, 302, 403, 404, 503]),
    old=st.booleans(),
    media_type=st.sampled_from([PARQUET_MEDIA_TYPE, "image/png"]),
)
def test_a_host_that_speaks_only_http_1_0_is_reported_once(
    module_host: HttpsServer, status: int, media_type: str, *, old: bool
) -> None:
    """Once for the host, whatever it answers to the ranged GET."""
    _reset(module_host)
    module_host.http_1_0 = old
    module_host.routes["/y"] = module_host.routes["/x"]
    if status != HTTPStatus.OK:
        moved = {"Location": "/y", **_POLICY}
        module_host.routes["/x"] = Route(status=status, headers=moved)
    url = module_host.url("x")

    findings = _check(url, media_type=media_type)

    found = [f for f in findings if f.rule_id == LIV_HTTP_VERSION]
    assert len(found) == old
    assert {f.severity for f in found} <= {Severity.WARNING}  # no publish base


# --- an href that no client can send --------------------------------------------------


def _with_password(url: str) -> str:
    return url.replace("https://", "https://user:secret@")


def test_an_asset_with_credentials_is_not_probed_and_hides_no_error(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    """The asset and the link come first in every order that the pass uses."""
    asset = {"type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    store = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
    catalog.collection(
        "roads",
        assets={
            "a": {**asset, "href": _with_password(host.url("a"))},
            "b": {**asset, "href": host.url("x"), "file:size": 1},
            "c": {**asset, "href": host.url("missing")},
            "d": {**store, "href": _with_password(host.url("d.zarr"))},
        },
        links=[
            {"rel": "about", "href": _with_password(host.url("a.md"))},
            {"rel": "about", "href": host.url("gone.md")},
        ],
    )
    coverage = LiveCoverage()
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, base_url=_with_password(host.base), coverage=coverage)

    rules = [f.rule_id for f in findings]
    assert rules.count(LIV_HEAD_LENGTH) == rules.count(LIV_NOT_SERVED) == 1
    assert any(f.rule_id == LIV_LINK_TARGET and "gone.md" in f.message for f in findings)
    (note,) = [f for f in findings if "user name or password" in f.message]
    assert "2 asset(s) or link(s) not probed" in note.message
    assert ZAR_CORS not in rules  # a failed request gives one
    assert coverage.not_probed == 2
    assert not any(s.path.startswith(("/a", "/d")) and s.path != "/AGENTS.md" for s in host.seen)


@pytest.mark.parametrize(
    ("name", "path"), [("a b", "/a%20b"), ("a\tb", "/ab"), ("a\x01b", "/a%01b")]
)
def test_a_space_or_a_control_character_goes_out_as_a_browser_sends_it(
    host: HttpsServer, name: str, path: str
) -> None:
    host.routes[f"{path}?sig=1%202"] = host.routes["/x"]
    host.routes[f"OPTIONS {path}?sig=1%202"] = host.routes["OPTIONS /x"]

    assert _check(host.url(f"{name}?sig=1 2"), host.url("x")) == []
    assert {s.path for s in host.seen if s.method == "HEAD"} == {"/x", f"{path}?sig=1%202"}


@pytest.mark.parametrize("status", [503, None])
def test_a_file_that_is_busy_once_is_served_also_on_a_host_with_a_dead_redirect(
    host: HttpsServer, dead_url: str, status: int | None
) -> None:
    host.routes["/moved"] = _moved(dead_url)
    host.routes["/y"] = host.routes["/x"]

    class _BusyOnce(_DefaultProber):
        def _send(self, url: str, method: str, headers: dict[str, str]) -> ProbeResponse:
            if "/y" not in url:
                return super()._send(url, method, headers)
            if status is None:
                raise OSError("connection reset")
            return ProbeResponse(status, {})

    prober = _BusyOnce()
    assert prober.head(host.url("moved")).failed is not None
    assert prober.head(host.url("y")).status == 200


def test_a_denied_file_is_named_with_the_roles_of_each_asset(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    host.routes["/x"] = Route(status=403)
    shared = {"href": host.url("x"), "type": "image/png"}
    assets = {role: {**shared, "roles": [role]} for role in ("data", "thumbnail")}
    catalog.collection("roads", assets=assets)

    findings = validate_live(CatalogGraph.load(catalog.write()), base_url=host.base)

    (denied,) = [f for f in findings if "denied access" in f.message]
    assert "to 1 file(s)" in denied.message
    assert "asset 'data', role data; asset 'thumbnail', role thumbnail" in denied.message


@pytest.mark.parametrize("media_type", [PARQUET_MEDIA_TYPE, "image/png"])
def test_a_denied_first_file_leaves_the_host_to_the_next_one(
    host: HttpsServer, media_type: str
) -> None:
    host.routes["/a"] = Route(status=403)
    host.routes["OPTIONS /a"] = host.routes["OPTIONS /x"]
    host.routes["/x"] = Route(body=_BODY, headers=_without("Access-Control-Allow-Origin"))

    rules = [f.rule_id for f in _check(host.url("a"), host.url("x"), media_type=media_type)]

    assert sorted(rules) == [LIV_UNAVAILABLE, LIV_CORS_ORIGIN]


def test_a_denied_image_says_nothing_about_ranges(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    host.routes["/b"] = Route(status=403)
    types = {"a": PARQUET_MEDIA_TYPE, "b": "image/png", "x": "image/png"}
    assets = {name: {"href": host.url(name), "type": kind} for name, kind in types.items()}
    catalog.collection("roads", assets=assets)

    findings = validate_live(CatalogGraph.load(catalog.write()), base_url=host.base)

    assert any("range probes against host" in f.message for f in findings)


@pytest.mark.parametrize("status", [403, 404])
def test_a_host_without_a_partial_read_file_gets_no_range_warning(
    host: HttpsServer, status: int
) -> None:
    host.routes["/b"] = Route(status=status)
    findings = _check(host.url("missing"), host.url("b"), media_type="image/png")
    assert not any(
        "range probes against" in f.message or "range and CORS" in f.message for f in findings
    )


@pytest.mark.parametrize("path", ["x", "x?v=1"], ids=["obstore", "urllib"])
@pytest.mark.parametrize(("etag", "found"), [('"v1"', [LIV_RANGE]), ('"v2"', [])])
def test_a_file_that_is_replaced_before_its_head_is_no_fault(
    host: HttpsServer, path: str, etag: str, found: list[str]
) -> None:
    host.routes[f"/{path}"] = Route(body=_BODY, headers={**_POLICY, "ETag": '"v1"'})
    host.routes[f"HEAD /{path}"] = Route(body=_BODY[:90], headers={**_POLICY, "ETag": etag})
    host.routes[f"OPTIONS /{path}"] = Route(status=204, headers=dict(_POLICY))
    assert [f.rule_id for f in _check(host.url(path))] == found


def test_a_source_store_on_another_host_is_listed_as_not_probed(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    store = {
        "href": "s3://bucket/x.zarr",
        "type": "application/vnd.zarr; version=3",
        "alternate": {"https": {"href": "https://up.example/x.zarr"}},
    }
    assets = {role: {**store, "roles": [role]} for role in ("data", "source")}
    catalog.collection("roads", assets=assets)
    graph = CatalogGraph.load(catalog.write())
    assert _unprobeable_assets(graph, host.base) == ["roads/collection.json#/assets/source"]


def test_a_pmtiles_link_with_credentials_is_listed_as_not_probed(
    host: HttpsServer, catalog: CatalogBuilder
) -> None:
    hrefs = [_with_password(host.url("a.pmtiles")), host.url("x")]
    links = [{"rel": "pmtiles", "href": href, "type": PMTILES_MEDIA_TYPE} for href in hrefs]
    catalog.collection("roads", links=links)
    document = next(catalog.write().glob("*/collection.json"))
    at = [link["href"] for link in json.loads(document.read_text("utf-8"))["links"]].index(hrefs[0])
    findings = validate_live(CatalogGraph.load(document.parent.parent), base_url=host.base)
    (note,) = [f for f in findings if "user name or password" in f.message]
    assert note.message.startswith("1 asset(s) or link(s) not probed")
    assert note.message.endswith(f": roads/collection.json#/links/{at}")


@pytest.mark.parametrize("same", [False, True])
def test_a_host_that_only_redirects_over_http_1_0_keeps_its_finding(
    catalog: CatalogBuilder, same: bool
) -> None:
    """obstore follows the redirect of a HEAD, so its success says nothing about the first host."""
    with serving() as old, serving() as other:
        old.http_1_0 = True
        target = old if same else other
        old.routes["/x"] = Route(status=302, headers={**_POLICY, "Location": target.url("y")})
        old.routes["OPTIONS /x"] = Route(status=204, headers=dict(_POLICY))
        target.routes["/y"] = Route(body=_BODY, headers=dict(_POLICY))
        target.routes["OPTIONS /y"] = Route(status=204, headers=dict(_POLICY))
        catalog.collection("t", assets={"x": {"href": old.url("x"), "type": PARQUET_MEDIA_TYPE}})
        findings = validate_live(CatalogGraph.load(catalog.write()), base_url=old.base)
    (found,) = [f for f in findings if f.rule_id == LIV_HTTP_VERSION]
    assert found.severity is (Severity.ERROR if same else Severity.WARNING)
