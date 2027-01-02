"""Unit tests for rashid_core._store: obstore reads against a local HTTPS server."""

from __future__ import annotations

import gc
import socket
import ssl
from collections.abc import Callable
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import pytest

from rashid_core import _store, _trace
from rashid_core._href import object_location
from rashid_core._stac import asset_refers_to_self
from rashid_core.catalog import Node
from tests._https import HttpsServer, Route

_AGENT = f"rashid/{version('rashid-core')} (+https://github.com/portolan-sdi/rashid)"


def test_get_returns_the_body_and_sends_the_named_agent(https_server: HttpsServer) -> None:
    https_server.routes["/a/doc.json"] = Route(body=b'{"a": 1}')

    assert _store.get(https_server.url("a/doc.json")) == b'{"a": 1}'
    (seen,) = https_server.seen
    assert (seen.method, seen.path) == ("GET", "/a/doc.json")
    assert seen.headers["user-agent"] == _AGENT


@pytest.mark.parametrize("status", [403, 404, 405, 410, 500])
def test_get_reports_the_status(https_server: HttpsServer, status: int) -> None:
    https_server.routes["/x.json"] = Route(status=status)

    with pytest.raises(_store.StoreError, match=rf"returned {status}") as raised:
        _store.get(https_server.url("x.json"))
    assert raised.value.status == status
    assert f"returned {status}" in str(raised.value)


@pytest.mark.parametrize("read", ["get", "get_range", "stream", "head"])
def test_an_error_text_has_no_time_in_it(https_server: HttpsServer, read: str) -> None:
    """Two runs over one catalog give one report."""
    for method in ("GET", "HEAD"):
        https_server.routes[f"{method} /x"] = Route(302, headers={"Location": "ftp://h/x"})
    url = https_server.url("x")
    calls: dict[str, Callable[[], object]] = {
        "get": lambda: _store.get(url),
        "get_range": lambda: _store.get_range(url, 0, 4),
        "stream": lambda: list(_store.stream(url, 10)),
        "head": lambda: _store.head(url),
    }

    with pytest.raises(_store.StoreError, match=r"performing \w+ \S+ - HTTP error"):
        calls[read]()


def test_the_error_text_of_a_format_check_has_no_time_in_it(https_server: HttpsServer) -> None:
    pytest.importorskip("rasterio")
    from rashid_core.data.formats._files import AssetFiles, error_text
    from rashid_core.data.reader import Locator

    https_server.routes["/x"] = Route(302, headers={"Location": "ftp://h/x"})
    files = AssetFiles(Locator(is_remote=True, source=https_server.url("x")))
    with pytest.raises(_store.StoreError, match="HTTP error") as raised:
        _store.get_range(files.located.source, 0, 4)
    assert " in " not in error_text(raised.value, files)


def test_a_failure_is_an_os_error(https_server: HttpsServer) -> None:
    with pytest.raises(OSError, match="returned 404"):
        _store.get(https_server.url("missing.json"))


# obstore serves a plain path; a query string sends the request through urllib.
@pytest.mark.parametrize("query", ["", "?v=1"])
def test_get_without_a_server_has_no_status(query: str) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(_store.StoreError, match="GET https://127") as raised:
        _store.get(f"https://127.0.0.1:{port}/catalog.json{query}")
    assert raised.value.status is None
    assert not raised.value.refused


def test_get_refuses_a_body_past_the_cap(https_server: HttpsServer) -> None:
    https_server.routes["/big.json"] = Route(body=b"x" * 100)

    with pytest.raises(_store.StoreError, match="exceeds 99 bytes"):
        _store.get(https_server.url("big.json"), max_bytes=99)
    assert _store.get(https_server.url("big.json"), max_bytes=100) == b"x" * 100


def test_get_follows_a_redirect_to_https(https_server: HttpsServer) -> None:
    https_server.routes["/old.json"] = Route(status=301, headers={"Location": "/new.json"})
    https_server.routes["/new.json"] = Route(body=b"{}")

    assert _store.get(https_server.url("old.json")) == b"{}"


def test_get_refuses_a_redirect_to_http(https_server: HttpsServer) -> None:
    https_server.routes["/old.json"] = Route(
        status=302, headers={"Location": "http://127.0.0.1:9/new.json"}
    )

    with pytest.raises(_store.StoreError, match="redirect") as raised:
        _store.get(https_server.url("old.json"))
    assert raised.value.status is None
    assert raised.value.refused
    assert "redirect" in str(raised.value)
    assert len(https_server.seen) == 1  # urllib would refuse it too; not asked again


def test_a_body_without_content_length_is_read_over_urllib(https_server: HttpsServer) -> None:
    """obstore refuses the answer; urllib reads it, with the same agent."""
    https_server.routes["/chunked.json"] = Route(body=b"{}", length=False)

    assert _store.get(https_server.url("chunked.json")) == b"{}"
    assert b"".join(_store.stream(https_server.url("chunked.json"), 1 << 16)) == b"{}"
    assert [s.method for s in https_server.seen] == ["GET"] * 4
    assert {s.headers["user-agent"] for s in https_server.seen} == {_AGENT}


@pytest.mark.parametrize("chunk_size", [1, 4, 1 << 16])
def test_urllib_stream_does_not_read_tls_after_eof(
    https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch, chunk_size: int
) -> None:
    """Windows 3.13 can raise ENOENT on a second TLS read after ragged EOF."""
    https_server.routes["/stream.bin"] = Route(body=b"body", length=False)
    exhausted: set[ssl.SSLSocket] = set()
    # The test wraps the deprecated method http.client still reads TLS through.
    original = ssl.SSLSocket.read  # type: ignore[deprecated]

    def read(sock: ssl.SSLSocket, *args: Any, **kwargs: Any) -> Any:
        if sock in exhausted:
            raise FileNotFoundError(2, "No such file or directory")
        result = original(sock, *args, **kwargs)
        if not result and not sock.server_side:
            exhausted.add(sock)
        return result

    monkeypatch.setattr(ssl.SSLSocket, "read", read)

    assert b"".join(_store.stream(https_server.url("stream.bin"), chunk_size)) == b"body"
    assert len(exhausted) == 1


def test_urllib_keeps_the_body_cap(https_server: HttpsServer) -> None:
    https_server.routes["/chunked.json"] = Route(body=b"x" * 100, length=False)

    with pytest.raises(_store.StoreError, match="exceeds 99 bytes"):
        _store.get(https_server.url("chunked.json"), max_bytes=99)


def test_a_head_without_content_length_is_refused(https_server: HttpsServer) -> None:
    https_server.routes["/x.bin"] = Route(body=b"abc", length=False)

    with pytest.raises(_store.StoreError, match="Content-Length") as raised:
        _store.head_size(https_server.url("x.bin"))
    assert raised.value.refused
    assert raised.value.status is None
    assert len(https_server.seen) == 1  # urllib has no size to read either


def test_the_path_is_encoded_once(https_server: HttpsServer) -> None:
    https_server.routes["/a%20b/c%25d.json"] = Route(body=b"{}")

    assert _store.get(https_server.url("a%20b/c%25d.json")) == b"{}"
    assert https_server.seen[0].path == "/a%20b/c%25d.json"


def test_a_semicolon_stays_in_the_path(https_server: HttpsServer) -> None:
    https_server.routes["/a;v=1.json"] = Route(body=b"{}")

    assert _store.get(https_server.url("a;v=1.json")) == b"{}"
    assert https_server.seen[0].path == "/a;v=1.json"


@pytest.mark.parametrize(
    ("left", "right", "left_request", "right_request"),
    [
        ("/a%3Bv.json", "/a;v.json", "/a;v.json", "/a;v.json"),
        ("/a%2Fv.json", "/a/v.json", "/a%2Fv.json", "/a/v.json"),
        ("/a%20v.json", "/a v.json", "/a%20v.json", "/a%20v.json"),
        ("/a%3Bv.json?x=1", "/a;v.json?x=1", "/a%3Bv.json?x=1", "/a;v.json?x=1"),
        ("/a%2fv.json", "/a%2Fv.json", "/a%2fv.json", "/a%2Fv.json"),
    ],
)
def test_self_reference_identity_agrees_with_requests(
    https_server: HttpsServer, left: str, right: str, left_request: str, right_request: str
) -> None:
    for path in (left_request, right_request):
        https_server.routes[path] = Route(body=b"{}")
    left_url, right_url = https_server.base + left, https_server.base + right
    assert _store.get(left_url) == _store.get(right_url) == b"{}"
    assert [request.path for request in https_server.seen] == [left_request, right_request]
    same_object = left_request == right_request
    assert (object_location(left_url) == object_location(right_url)) is same_object
    node = Node(
        PurePosixPath("collection.json"),
        Path("/unused/collection.json"),
        "collection",
        "roads",
        {"links": [{"rel": "self", "href": right_url}]},
    )
    assert asset_refers_to_self(node, left_url) is same_object


@pytest.mark.parametrize("url", ["http://example.org/x.json", "s3://bucket/x.json"])
def test_non_https_urls_are_refused(url: str) -> None:
    with pytest.raises(ValueError, match="non-https"):
        _store.get(url)


@pytest.mark.parametrize(
    "path",
    ["/x.json?v=1", "/a%2Fb.json", "/a//b.json", "/a/./b.json", "/a/../b.json", "/"],
    ids=["query", "encoded-slash", "empty-segment", "dot", "dot-dot", "host-root"],
)
def test_urls_obstore_cannot_request_go_over_urllib_as_written(
    https_server: HttpsServer, path: str
) -> None:
    https_server.routes[path] = Route(body=b"0123456789")
    url = https_server.base + path

    assert _store.get(url) == b"0123456789"
    assert _store.head_size(url) == 10
    assert _store.get_range(url, 2, 5) == b"234"
    assert b"".join(_store.stream(url, 4)) == b"0123456789"
    assert [s.path for s in https_server.seen] == [path] * 4
    assert https_server.seen[2].headers["range"] == "bytes=2-4"


def test_urllib_reports_the_status(https_server: HttpsServer) -> None:
    with pytest.raises(_store.StoreError, match="returned 404") as raised:
        _store.get(https_server.url("missing.json?v=1"))
    assert raised.value.status == 404
    assert "returned 404" in str(raised.value)


def test_urllib_slices_when_the_server_ignores_range(https_server: HttpsServer) -> None:
    https_server.routes["/x.bin?v=1"] = Route(body=bytes(range(64)), honor_range=False)

    assert _store.get_range(https_server.url("x.bin?v=1"), 8, 12) == bytes(range(8, 12))


def test_urllib_refuses_a_redirect_to_http(https_server: HttpsServer) -> None:
    https_server.routes["/old.json?v=1"] = Route(
        status=302, headers={"Location": "http://127.0.0.1:9/new.json"}
    )

    with pytest.raises(_store.StoreError, match="redirect") as raised:
        _store.get(https_server.url("old.json?v=1"))
    assert raised.value.refused
    assert len(https_server.seen) == 1


def test_head_size_reads_content_length(https_server: HttpsServer) -> None:
    https_server.routes["/x.bin"] = Route(body=b"abcdef")

    assert _store.head_size(https_server.url("x.bin")) == 6
    assert [s.method for s in https_server.seen] == ["HEAD"]
    assert https_server.seen[0].headers["user-agent"] == _AGENT


@pytest.mark.parametrize("length", ["\N{SUPERSCRIPT TWO}", "9" * 5000])
def test_head_size_over_urllib_refuses_a_length_that_is_no_number(
    https_server: HttpsServer, length: str
) -> None:
    https_server.routes["/a//b.bin"] = Route(length=False, headers={"Content-Length": length})
    with pytest.raises(_store.StoreError, match="Content-Length") as raised:
        _store.head_size(https_server.url("a//b.bin"))
    assert raised.value.refused


def test_head_size_reports_the_status(https_server: HttpsServer) -> None:
    with pytest.raises(_store.StoreError, match="returned 404") as raised:
        _store.head_size(https_server.url("missing.bin"))
    assert raised.value.status == 404


def test_get_range_reads_a_slice(https_server: HttpsServer) -> None:
    https_server.routes["/x.bin"] = Route(body=bytes(range(64)))

    assert _store.get_range(https_server.url("x.bin"), 8, 12) == bytes(range(8, 12))
    assert https_server.seen[0].headers["range"] == "bytes=8-11"


def test_get_range_slices_when_the_server_ignores_range(https_server: HttpsServer) -> None:
    https_server.routes["/x.bin"] = Route(body=bytes(range(64)), honor_range=False)

    assert _store.get_range(https_server.url("x.bin"), 8, 12) == bytes(range(8, 12))


def test_stream_yields_the_whole_body_lazily(https_server: HttpsServer) -> None:
    payload = bytes(range(256)) * 1000
    https_server.routes["/x.bin"] = Route(body=payload)

    chunks = _store.stream(https_server.url("x.bin"), 1 << 16)
    assert https_server.seen == []  # nothing sent before iteration
    assert b"".join(chunks) == payload


def test_stream_failure_is_an_os_error(https_server: HttpsServer) -> None:
    with pytest.raises(OSError, match="returned 404"):
        b"".join(_store.stream(https_server.url("missing.bin"), 1 << 16))


def test_a_download_may_outlast_the_read_timeout(
    https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The timeout bounds each wait for bytes, not the whole download.

    A whole-request limit would leave every large asset unread.
    """
    monkeypatch.setitem(_store.CLIENT_OPTIONS, "read_timeout", timedelta(seconds=0.5))
    _store.reset()
    https_server.routes["/x.bin"] = Route(body=b"x" * 8, delay=0.2)  # 1.4 s in all

    assert b"".join(_store.stream(https_server.url("x.bin"), 1)) == b"x" * 8


def test_a_stalled_download_fails(
    https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(_store.CLIENT_OPTIONS, "read_timeout", timedelta(seconds=0.3))
    monkeypatch.setitem(_store._RETRY, "max_retries", 0)
    _store.reset()
    https_server.routes["/x.bin"] = Route(body=b"xx", delay=3)

    with pytest.raises(_store.StoreError, match="GET https://") as raised:
        b"".join(_store.stream(https_server.url("x.bin"), 1))
    assert raised.value.status is None
    assert not raised.value.refused


def test_the_overall_timeout_is_only_a_backstop() -> None:
    assert _store.CLIENT_OPTIONS["read_timeout"] == timedelta(seconds=30)
    assert _store.CLIENT_OPTIONS["timeout"] >= timedelta(hours=1)


def test_one_store_per_host(https_server: HttpsServer) -> None:
    https_server.routes["/a.json"] = Route(body=b"{}")
    https_server.routes["/b/c.json"] = Route(body=b"{}")

    _store.get(https_server.url("a.json"))
    _store.get(https_server.url("b/c.json"))
    assert _store._store.cache_info().currsize == 1


def test_only_the_store_imports_urllib_request() -> None:
    """Every urllib request, including live probes, belongs to the store."""
    import ast
    from pathlib import Path

    import rashid_core

    importers: set[str] = set()
    for path in sorted(Path(rashid_core.__file__).parent.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(name.startswith("urllib.request") for name in names):
                importers.add(path.name)
    assert importers == {"_store.py"}


def test_urllib_follows_a_redirect_to_https(https_server: HttpsServer) -> None:
    https_server.routes["/old.json?v=1"] = Route(status=301, headers={"Location": "/new.json"})
    https_server.routes["/new.json"] = Route(body=b"{}")

    assert _store.get(https_server.url("old.json?v=1")) == b"{}"


def test_get_range_reports_the_status(https_server: HttpsServer) -> None:
    with pytest.raises(_store.StoreError, match="returned 404") as raised:
        _store.get_range(https_server.url("missing.bin"), 0, 4)
    assert raised.value.status == 404


@pytest.mark.parametrize("path", ["/x.json", "/x.json?v=1"], ids=["obstore", "urllib"])
def test_both_transports_retry_a_5xx(https_server: HttpsServer, path: str) -> None:
    https_server.routes[path] = Route(body=b"{}", fail_first=2)

    assert _store.get(https_server.base + path) == b"{}"
    assert len(https_server.seen) == 3


@pytest.mark.parametrize("path", ["/x.json", "/x.json?v=1"], ids=["obstore", "urllib"])
def test_both_transports_give_up_after_the_retries(
    https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    monkeypatch.setitem(_store._RETRY, "max_retries", 2)
    _store.reset()
    https_server.routes[path] = Route(body=b"{}", fail_first=10)

    with pytest.raises(_store.StoreError, match="returned 503") as raised:
        _store.get(https_server.base + path)
    assert raised.value.status == 503
    assert len(https_server.seen) == 3


def test_urllib_does_not_retry_a_4xx(https_server: HttpsServer) -> None:
    with pytest.raises(_store.StoreError, match="returned 404"):
        _store.get(https_server.url("missing.json?v=1"))
    assert len(https_server.seen) == 1


def test_urllib_retries_a_failed_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    calls: list[str] = []
    real = _store._opener

    class Counting:
        def open(self, request: Any, timeout: float) -> Any:
            calls.append(request.full_url)
            return real().open(request, timeout=timeout)

    monkeypatch.setattr(_store, "_opener", Counting)

    with pytest.raises(_store.StoreError, match="GET https://127") as raised:
        _store.get(f"https://127.0.0.1:{port}/x.json?v=1")
    assert raised.value.status is None
    assert len(calls) == 1 + _store._RETRY["max_retries"]


def test_counters_record_each_request_and_each_urllib_fallback(
    https_server: HttpsServer,
) -> None:
    https_server.routes["/x.bin"] = Route(body=bytes(range(64)))
    https_server.routes["/chunked.bin"] = Route(body=bytes(range(64)), length=False)
    x, chunked = https_server.url("x.bin"), https_server.url("chunked.bin")

    with _trace.counting() as delta:
        _store.get(x)
        _store.head_size(x)
        _store.get_range(x, 0, 4)
        b"".join(_store.stream(x, 16))
    assert delta == {"http.gets": 1, "http.heads": 1, "http.ranges": 1, "http.streams": 1}

    with _trace.counting() as delta:
        assert _store.get_range(chunked, 8, 12) == bytes(range(8, 12))
    assert delta == {"http.ranges": 1, "http.urllib_fallbacks": 1}


def test_counters_record_urllib_retries(https_server: HttpsServer) -> None:
    https_server.routes["/x.json?v=1"] = Route(body=b"{}", fail_first=2)

    with _trace.counting() as delta:
        assert _store.get(https_server.url("x.json?v=1")) == b"{}"
    assert delta == {"http.gets": 1, "http.urllib_fallbacks": 1, "http.retries": 2}


@pytest.mark.parametrize("query", ["", "?v=東"], ids=["obstore", "urllib"])
def test_an_iri_is_requested_as_its_utf8_uri(https_server: HttpsServer, query: str) -> None:
    # RFC 3987 section 3.1: each non-ASCII character goes out as its UTF-8
    # octets, percent-encoded. The tokyo-open-data name from rashid#338.
    wire = "/2017%E5%B9%B4%E5%BA%A6%E3%83%84%E3%83%90%E3%83%A1%E3%81%AE.parquet"
    wire += query.replace("東", "%E6%9D%B1")
    https_server.routes[wire] = Route(body=b"0123456789")
    url = https_server.base + "/2017年度ツバメの.parquet" + query

    assert _store.get(url) == b"0123456789"
    assert _store.head_size(url) == 10
    assert [hop.status for hop in _store.probe(url, "HEAD", {})] == [200]
    assert [s.path for s in https_server.seen] == [wire] * 3


@pytest.mark.parametrize("path", ["typed.bin", "a//typed.bin"], ids=["obstore", "urllib"])
def test_head_keeps_the_content_type(https_server: HttpsServer, path: str) -> None:
    https_server.routes[f"/{path}"] = Route(body=b"abc", headers={"Content-Type": "image/png"})
    assert _store.head(https_server.url(path)) == {
        "content-length": "3",
        "content-type": "image/png",
    }


def test_a_head_keeps_its_method_after_a_redirect(https_server: HttpsServer) -> None:
    """Python 3.11 follows it with a GET, which asks for the whole file."""
    https_server.routes["/old?q=1"] = Route(302, headers={"Location": https_server.url("new")})
    https_server.routes["/new"] = Route(body=b"abcd")
    assert _store.head(https_server.url("old?q=1"))["content-length"] == "4"
    assert [s.method for s in https_server.seen] == ["HEAD", "HEAD"]


def test_urllib_refuses_a_redirect_to_a_url_with_a_password(https_server: HttpsServer) -> None:
    target = https_server.url("new.json").replace("https://", "https://user:secret@")
    https_server.routes["/old.json?v=1"] = Route(status=302, headers={"Location": target})
    with pytest.raises(_store.StoreError, match="user name or a password refused") as raised:
        _store.get(https_server.url("old.json?v=1"))
    assert "secret" not in str(raised.value)
    assert len(https_server.seen) == 1


@pytest.mark.parametrize("target", ["http://h/x", "https://user:secret@h/x"])
def test_a_refused_redirect_leaves_no_socket_open(https_server: HttpsServer, target: str) -> None:
    https_server.routes["/moved.json?v=1"] = Route(status=302, headers={"Location": target})
    with pytest.raises(_store.StoreError, match="refused") as raised:
        _store.get(https_server.url("moved.json?v=1"))
    # The error keeps the frames alive, so no collection closes the socket for us.
    sockets = [s for s in gc.get_objects() if isinstance(s, ssl.SSLSocket)]
    clients = [s for s in sockets if s.fileno() != -1 and not s.server_side]
    port = urlsplit(https_server.url("")).port
    assert raised.value.status is None
    assert [s for s in clients if s.getpeername()[1] == port] == []
