"""No finding and no report shows a user name, a password, or a query of a URL."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.request import Request

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import (
    LiveCoverage,
    Report,
    ValidationOptions,
    _store,
    live,
    validate,
    validate_live,
)
from rashid_core._href import (
    has_credentials,
    href_host,
    live_host_href,
    normalize_live_base,
    shown_text,
    shown_url,
)
from rashid_core._media import PARQUET_MEDIA_TYPE, ZARR_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import validate_data
from rashid_core.data.reader import LocalOnlyReader
from rashid_core.live import ProbeResponse, _DefaultProber, _HeadCache
from rashid_core.remote import Fetched, FetchError
from rashid_core.rules.assets import DeclaredTypeRule
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_PATH = st.text(alphabet="ab/.()'@:!", max_size=12)


@given(path=_PATH, scheme=st.sampled_from(["https", "HTTPS", "http"]))
def test_a_url_loses_its_credentials_and_query_wherever_it_stands(path: str, scheme: str) -> None:
    shown = f"{scheme}://host.example/{path}"
    secret = f"{scheme}://user:secret@host.example/{path}?sig=secret#secret"
    assert shown_url(secret) == shown
    assert shown_text(f"GET {secret} failed: [Errno 1] no route") == (
        f"GET {shown} failed: [Errno 1] no route"
    )
    assert str(_store.StoreError(f"GET {secret} reset")) == f"GET {shown} reset"
    assert href_host(secret) == "host.example"
    assert shown_url(f"\t{secret[:4]}\n{secret[4:]}") == shown
    for slashes in ("///", "\\\\", "/\\"):  # a browser reads each of them as two slashes
        other = shown_url(secret.replace("//", slashes, 1))
        assert "secret" not in other


def test_the_text_of_an_error_loses_the_secrets_of_a_request_with_a_space() -> None:
    url = 'https://host.example/a b?sig="secret'
    assert shown_text(f"GET {url} failed", url) == "GET https://host.example/a b failed"


def test_a_long_text_without_a_url_is_read_in_linear_time() -> None:
    start = time.perf_counter()
    assert shown_text("a" * 200_000) == "a" * 200_000
    assert time.perf_counter() - start < 2  # a quadratic search needs minutes


def test_no_request_url_has_credentials() -> None:
    base = "https://user:secret@pub.example/c/"
    assert normalize_live_base(base) == "https://pub.example/c/"
    assert live_host_href("", "https://user:secret@pub.example/c/x.md", None) is None
    assert normalize_live_base(f"\t{base}") == "https://pub.example/c/"
    assert live_host_href("", " //user:secret@pub.example/x", "https://pub.example/c/") is None
    with pytest.raises(ValueError, match="https URL") as raised:
        normalize_live_base(f"{base}?secret")
    assert "secret" not in str(raised.value)


_SECRET_URLS = st.builds(
    "https://{}127.0.0.1:1/{}?sig={}secret".format,
    st.sampled_from(["", "user:secret@"]),
    st.sampled_from(["x", "a b", "a\tb", "a\x01b", "é", "a//b"]),
    st.sampled_from(["", " ", "'", '"', "\x00", "%20"]),
)


@given(url=_SECRET_URLS, read=st.sampled_from(["get", "head", "get_range", "stream"]))
def test_no_transport_error_or_log_line_shows_a_secret(url: str, read: str) -> None:
    lines: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())  # type: ignore[method-assign]
    log = logging.getLogger(_store.__name__)
    level = log.level
    log.setLevel(logging.DEBUG)
    log.addHandler(handler)
    calls: dict[str, Callable[[], object]] = {
        "get": lambda: _store.get(url),
        "head": lambda: _store.head(url),
        "get_range": lambda: _store.get_range(url, 0, 1),
        "stream": lambda: list(_store.stream(url, 1)),
    }
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(_store._RETRY, "max_retries", 1)
            patch.setattr(_store, "_BACKOFF", 0)
            with pytest.raises(_store.StoreError, match=r"127\.0\.0\.1:1/") as raised:
                calls[read]()
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    assert lines
    assert "secret" not in "".join([str(raised.value), *lines])


@given(
    status=st.sampled_from([200, 302, 401, 404, 405, 500, None]),
    based=st.booleans(),
    failed=st.booleans(),
    headers=st.fixed_dictionaries(
        {},
        optional={
            "access-control-allow-origin": st.sampled_from(
                [
                    "*",
                    "https://user:secret@h.example/?secret",
                    "https://h.example,https://user:secret@h.example",
                    "https:\\\\user:secret@h.example",
                    'https://h.example/?sig="secret"',
                ]
            ),
            "accept-ranges": st.just("bytes"),
            "content-type": st.sampled_from(["text/html", "https://user:secret@h.example/?secret"]),
            "location": st.sampled_from(
                [
                    "http://user:secret@other.example/x?secret",
                    "http:///user:secret@other.example",
                    "http://a.example/x, http://user:secret@b.example/y?secret",
                    "http://a.example/x,http://user:secret@b.example/y?secret",
                ]
            ),
        },
    ),
)
def test_no_report_and_no_log_line_shows_a_secret(
    status: int | None, headers: dict[str, str], *, based: bool, failed: bool
) -> None:
    class _Host:
        def get_range(self, url: str) -> ProbeResponse:
            if status is None:
                raise OSError(f"GET {url} failed")
            dead = (
                "https://cdn.example/x?secret, which failed" if failed and status == 302 else None
            )
            return ProbeResponse(status, headers, version=10, failed=dead)

        head = preflight = get_range

        def request(self, _method: str, url: str, _headers: dict[str, str]) -> ProbeResponse:
            return self.get_range(url)

        request_external = request

    base = "https://user:secret@pub.example/c/"
    builder = CatalogBuilder(Path("catalog"))
    plain = "https://pub.example/c/"
    links = [
        {"rel": "describedby", "href": f"{host}x.md?secret", "type": "text/markdown"}
        for host in (base, plain, "https://page.example/")
    ]
    relation = "https://user:secret@rel.example/r?secret"
    links.append({"rel": relation, "href": "./gone.md", "type": "text/markdown"})
    links.append({"rel": relation, "href": "https://source.coop/o/p", "type": "text/csv"})
    builder.collection(
        "t",
        assets={
            "x": {"href": f"{base}x.parquet?secret", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]},
            "y": {"href": f"{base}y.md#secret", "type": "application/json"},
            "v": {"href": f"{plain}v.parquet?secret", "type": PARQUET_MEDIA_TYPE},
            "u": {"href": f"{plain}a b.parquet?secret", "type": PARQUET_MEDIA_TYPE},
            "w": {"href": f"{plain}w.md?secret", "type": "application/json"},
            "z": {"href": "https://user:secret@source.coop/o/p?secret", "type": "text/csv"},
        },
        links=links,
    )
    root = builder.build()
    root["links"].append({"rel": "self", "href": "https://user:secret@else.example/catalog.json"})
    documents = {"catalog.json": root, "t/collection.json": builder.collections[0].build()}
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    coverage = LiveCoverage()

    lines: list[str] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live.log, "debug", lambda text, *args: lines.append(text % args))
        found = validate_live(graph, _Host(), base_url=base if based else None, coverage=coverage)
    for node in graph.iter("collection"):
        found.extend(DeclaredTypeRule().check(node, graph))

    assert found
    assert lines
    assert "secret" not in json.dumps([Report(findings=found, live=coverage).to_dict(), lines])


def test_no_crawl_shows_a_secret(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Neither for the root, which ends the run, nor for a document below it."""
    root = CatalogBuilder(tmp_path / "c").build()
    root["links"].append({"rel": "child", "href": "./a b/collection.json?secret"})

    class _Fails:
        below = True

        def get(self, url: str) -> Fetched:
            if self.below and url.endswith("/catalog.json"):
                return Fetched(200, json.dumps(root).encode())
            raise FetchError(f"GET {url}: connection refused")

    fetcher = _Fails()
    options = ValidationOptions(fetcher=fetcher, rules=(), structural=False, live=False)
    shown: list[object] = []
    with caplog.at_level(logging.DEBUG, logger="rashid_core"):
        for fetcher.below in (True, False):
            url = "https://user:secret@pub.example/c/catalog.json"
            shown.append(validate(url, options=options).to_dict())
    assert "connection refused" in json.dumps(shown)
    assert caplog.messages
    assert "secret" not in json.dumps([shown, caplog.messages])


def test_a_backslash_in_a_user_name_hides_no_password() -> None:
    assert "secret" not in shown_url("https://DOMAIN\\alice:secret@pub.example/c/catalog.json")


def test_a_text_that_names_the_path_alone_loses_the_query() -> None:
    url = "https://h.example/x?sig=secret"
    assert shown_text("GET /x?sig=secret failed", url) == "GET /x failed"


def test_a_status_that_needed_a_login_does_not_stand_for_an_anonymous_one() -> None:
    known = {"https://u:p@h.example/x": 200, "https://h.example/y": 200}
    heads = _HeadCache(_DefaultProber(), known)
    assert list(heads._known) == ["https://h.example/y"]


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("https://h.example/x?a=1&sig=secret failed", "https://h.example/x failed"),
        ("GET https://cdn.example/x?a=1&sig=secret: failed", "GET https://cdn.example/x: failed"),
        ("//user:secret@cdn.example/x?sig=secret failed", "//cdn.example/x failed"),
    ],
)
def test_a_text_with_another_url_than_the_request_keeps_no_secret(text: str, shown: str) -> None:
    assert shown_text(text, "https://h.example/x?a=1") == shown


@pytest.mark.parametrize("slashes", ["//", "\\\\", "\\\\\\"])
def test_backslashes_before_a_user_name_are_credentials(slashes: str) -> None:
    href = f"{slashes}user:secret@other.example/x"
    assert has_credentials(href)
    assert live_host_href("", href, "https://pub.example/c/") is None


def test_a_long_run_of_backslashes_is_read_in_linear_time() -> None:
    start = time.perf_counter()
    shown_url("\\" * 200_000)
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    "href",
    [
        "http:user:secret@h.example/x",
        "http:/user:secret@h.example/x",
        "http:\\user:secret@h.example/x",
    ],
)
def test_one_slash_before_a_user_name_hides_no_password(href: str) -> None:
    assert "secret" not in shown_url(href)


def test_a_redirect_error_that_names_the_path_alone_keeps_no_query() -> None:
    def send(_request: Request) -> tuple[int, dict[str, str], int | None]:
        raise OSError("GET /x?sig=secret failed")

    hops = [_store.Hop("https://h.example/x", None, 302, [])]
    request = Request("https://cdn.example/x?sig=secret")
    assert _store._send_hop(request, hops, {}, send) is None
    assert hops[-1].failed == "https://cdn.example/x, which failed: GET /x failed"


def test_a_fragment_is_no_part_of_an_error() -> None:
    url = "https://h.example/a.tif?sig=secret#secret/part"
    for text in (url, "a.tif?sig=secret#secret/part", "a.tif#secret/part", "a.tif?sig=secret"):
        assert "secret" not in shown_text(f"{text}: 403", url)
    assert shown_text("a.tif#secret: 403", "https://h.example/a.tif#secret") == "a.tif: 403"


def test_the_reason_why_a_browser_stops_shows_no_secret() -> None:
    answer = ProbeResponse(302, {}, stopped="it leads to https://u:secret@h.example/x?sig=secret")
    assert answer.stopped == "it leads to https://h.example/x"


def test_a_backslash_in_a_redirect_hides_no_password() -> None:
    location = "https://DOMAIN\\alice:secret@pub.example/x"
    target, stopped = _store._next_url("https://h.example/x", location, 0)
    assert target is None
    assert stopped == "the redirect names a URL with credentials"


@pytest.mark.parametrize("named", ["secret#part", "secret", "b"])
def test_what_follows_a_slash_in_the_query_is_no_part_of_an_error(named: str) -> None:
    url = "https://h.example/a.tif?sig=abc/secret#part" + ("/b" if "b" in named else "")
    assert shown_text(f"'{named}' not recognized", url) == "'' not recognized"


@pytest.mark.parametrize("headers", [{}, {"location": "https://cdn.example/a b?sig=secret"}])
def test_a_redirect_target_with_a_space_keeps_no_secret(headers: dict[str, str]) -> None:
    failed = "https://cdn.example/a b?sig=secret, which failed: timed out"
    assert ProbeResponse(302, headers, failed=failed).failed == (
        "https://cdn.example/a b, which failed: timed out"
    )
    spaced = {"location": "https://cdn.example/a?sig=x secret"}
    answer = ProbeResponse(302, spaced, failed="https://cdn.example/a?sig=x secret is down")
    assert answer.failed == "https://cdn.example/a is down"


def test_urls_with_a_comma_between_them_lose_their_secrets() -> None:
    text = "https://a.example,https://u:secret@b.example,//u:secret@c.example/x,y?secret is"
    assert shown_text(text) == "https://a.example,https://b.example,//c.example/x,y is"


@pytest.mark.parametrize("sized", [False, True])
def test_a_read_that_stops_keeps_no_secret(tmp_path: Path, sized: bool) -> None:
    class _Stops(LocalOnlyReader):
        def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
            yield b"PAR1"
            raise OSError(f"{href} closed")

    builder = CatalogBuilder(tmp_path / "c")
    asset = {"href": "https://h.example/a b.parquet?sig=x secret", "type": PARQUET_MEDIA_TYPE}
    builder.collection("t", assets={"x": {**asset, **({"file:size": 9} if sized else {})}})
    graph = CatalogGraph.load(builder.write())
    found = [f.message for f in validate_data(graph, reader_factory=_Stops)]
    assert any("https://h.example/a b.parquet closed" in message for message in found)
    assert "secret" not in "".join(found)


def test_a_question_in_a_text_stays() -> None:
    assert shown_text("expected '?' (is it there?)") == "expected '?' (is it there?)"


@pytest.mark.parametrize("port", ["", ":9"])
@pytest.mark.parametrize("read", [_store.get, _store.head, lambda url: _store.get_range(url, 0, 1)])
def test_urllib_sends_no_password(read: Callable[[str], object], port: str) -> None:
    with pytest.raises(_store.StoreError, match="cannot send a user name or password") as raised:
        read(f"https://user:secret@h.example{port}/x?sig=secret")
    assert "secret" not in str(raised.value)


def test_the_data_checks_show_no_password(tmp_path: Path) -> None:
    builder = CatalogBuilder(tmp_path / "c")
    href = "https://user:secret@h.example/x.parquet?sig=secret"
    builder.collection(
        "t", assets={"x": {"href": href, "type": PARQUET_MEDIA_TYPE, "file:size": 3}}
    )
    options = ValidationOptions(rules=(), structural=False, live=False, data=True)
    found = [f.message for f in validate(builder.write(), options=options).findings]
    assert any("cannot send a user name or password" in message for message in found)
    assert "secret" not in "".join(found)


def test_the_error_of_a_zarr_reader_keeps_no_secret(tmp_path: Path) -> None:
    class _Broken(LocalOnlyReader):
        def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
            raise OSError(f"cannot read {href}")

    builder = CatalogBuilder(tmp_path / "c")
    store = {"href": "https://h.example/a b.zarr?sig=x secret", "type": ZARR_MEDIA_TYPE}
    builder.collection("t", assets={"x": {**store, "roles": ["data"]}})
    found = [
        f.message for f in validate_data(CatalogGraph.load(builder.write()), reader_factory=_Broken)
    ]
    assert any("cannot read https://h.example/a b.zarr" in message for message in found)
    assert "secret" not in "".join(found)
