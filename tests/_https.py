"""A local HTTPS server for the tests that drive obstore end to end.

obstore sends requests from Rust, past any patched ``urlopen``, so this serves real TLS.
"""

from __future__ import annotations

import json
import ssl
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote
from xml.sax.saxutils import escape

import pytest
import trustme

from rashid_core import _store


@dataclass
class Route:
    """One canned answer. ``length=False`` omits ``Content-Length``; ``latency`` delays the status.

    The first ``fail_first`` requests (matching ``fail_agent``) get 503. ``sent`` bytes of a body, then it closes.
    """

    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    honor_range: bool = True
    length: bool = True
    delay: float = 0.0
    latency: float = 0.0
    fail_first: int = 0
    fail_agent: str = ""
    with_origin: Route | None = None  # the answer to a request that has an Origin header
    sent: int | None = None  # cut each body here, under a Content-Length that states all of it
    drop: bool = False  # close the connection in place of an answer
    echo_origin: bool = False  # answer the request's own Origin in Access-Control-Allow-Origin


@dataclass
class Seen:
    method: str
    path: str
    headers: dict[str, str]


class HttpsServer:
    """The routes to answer, and what the server saw.

    A route key is a path, or ``METHOD path``. ``peak_in_flight`` is peak concurrency over ``counted`` paths; ``ca_pem`` signs the server cert.
    """

    def __init__(self) -> None:
        self.routes: dict[str, Route] = {}
        self.seen: list[Seen] = []
        self.base = ""
        self.ca_pem = b""
        self.http_1_0 = False  # answer as a server that speaks only HTTP/1.0
        self.in_flight = 0
        self.peak_in_flight = 0
        self.counted: Callable[[str], bool] = lambda _path: True
        # Buckets an S3 client can list: "/bucket" -> its (key, size) pairs.
        self.buckets: dict[str, list[tuple[str, int]]] = {}
        self._lock = threading.Lock()

    def enter(self) -> None:
        with self._lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)

    def leave(self) -> None:
        with self._lock:
            self.in_flight -= 1

    def take_failure(self, route: Route, agent: str) -> bool:
        """Whether this request answers 503, which uses up one of ``fail_first``."""
        with self._lock:
            if route.fail_first and route.fail_agent in agent:
                route.fail_first -= 1
                return True
            return False

    def url(self, path: str) -> str:
        return f"{self.base}/{path.lstrip('/')}"


class _Handler(BaseHTTPRequestHandler):
    state: HttpsServer
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True  # a body must not wait for the client to acknowledge its headers

    def log_message(self, *_args: object) -> None:
        return None

    def _answer(self, send_body: bool) -> None:
        if not self.state.counted(self.path):
            self._respond(send_body)
            return
        self.state.enter()
        try:
            self._respond(send_body)
        finally:
            self.state.leave()

    def _route(self) -> Route:
        """The canned answer, or a listing when an S3 client lists a known bucket."""
        path, _, query = self.path.partition("?")
        params = parse_qs(query)
        if params.get("list-type") == ["2"] and path in self.state.buckets:
            return Route(body=_list_bucket(self.state.buckets[path], params))
        by_method = self.state.routes.get(f"{self.command} {self.path}")
        route = by_method or self.state.routes.get(
            self.path, Route(status=404, headers={"Access-Control-Allow-Origin": "*"})
        )
        return (self.headers.get("Origin") and route.with_origin) or route

    def _headers_of(self, route: Route) -> dict[str, str]:
        origin = self.headers.get("Origin") if route.echo_origin else None
        return {**route.headers, **({"Access-Control-Allow-Origin": origin} if origin else {})}

    def _select(self, route: Route, headers: dict[str, str]) -> tuple[bytes, int]:
        """The bytes and status for the conditional and range headers; adds ``Content-Range``."""
        body, size = route.body, len(route.body)
        if headers.get("ETag", "") == self.headers.get("If-None-Match"):
            return b"", 304
        byte_range = self.headers.get("Range")
        if not byte_range or not route.honor_range or self.command != "GET":
            return body, 200
        first, last = byte_range.removeprefix("bytes=").split("-")
        start = int(first) if first else max(size - int(last), 0)
        end = min(int(last), size - 1) if first and last else size - 1
        if start > end:
            headers["Content-Range"] = f"bytes */{size}"
            return b"", 416
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        return body[start : end + 1], 206

    def _respond(self, send_body: bool) -> None:
        self.state.seen.append(
            Seen(self.command, self.path, {k.lower(): v for k, v in self.headers.items()})
        )
        route = self._route()
        if route.latency:
            time.sleep(route.latency)
        if route.drop:
            self.close_connection = True
            return
        body, status = route.body, route.status
        if self.state.take_failure(route, self.headers.get("User-Agent", "")):
            body, status = b"", 503
        headers = self._headers_of(route)
        if status == 200:
            body, status = self._select(route, headers)
        self.protocol_version = "HTTP/1.0" if self.state.http_1_0 else "HTTP/1.1"
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name, value)
        if route.length:
            self.send_header("Content-Length", str(len(body)))
        else:
            self.send_header("Connection", "close")
        self.end_headers()
        if send_body:
            self._write(route, body)

    def _write(self, route: Route, body: bytes) -> None:
        if route.sent is not None and route.sent < len(body):
            body, self.close_connection = body[: route.sent], True
        if not route.delay:
            self.wfile.write(body)
            return
        for index in range(len(body)):
            if index:
                time.sleep(route.delay)
            self.wfile.write(body[index : index + 1])
            self.wfile.flush()

    def do_GET(self) -> None:
        self._answer(True)

    def do_HEAD(self) -> None:
        self._answer(False)

    def do_OPTIONS(self) -> None:
        self._answer(False)


def _list_bucket(objects: list[tuple[str, int]], params: dict[str, list[str]]) -> bytes:
    """An S3 ListObjectsV2 answer, in one page, for the keys under ``prefix``."""
    prefix = params.get("prefix", [""])[0]
    contents = "".join(
        f"<Contents><Key>{escape(key)}</Key><Size>{size}</Size>"
        "<LastModified>2026-01-01T00:00:00.000Z</LastModified></Contents>"
        for key, size in objects
        if key.startswith(prefix)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
        f"<IsTruncated>false</IsTruncated>{contents}</ListBucketResult>"
    ).encode()


def _handler(server: HttpsServer) -> type[BaseHTTPRequestHandler]:
    return type("Handler", (_Handler,), {"state": server})


class _Server(ThreadingHTTPServer):
    """A threading server that closes without waiting on idle connections.

    GDAL's libcurl keeps connections open, so handler threads are daemons and are never joined.
    """

    block_on_close = False

    def handle_error(self, request: object, client_address: object) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionError, ssl.SSLError)):
            return
        super().handle_error(request, client_address)  # type: ignore[arg-type]


@contextmanager
def serving() -> Iterator[HttpsServer]:
    """Run a local HTTPS server that ``rashid_core._store`` trusts until the block ends.

    Used outside pytest too, so it sets and restores ``allow_invalid_certificates`` itself.
    """
    authority = trustme.CA()
    certificate = authority.issue_cert("127.0.0.1", "localhost")
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    certificate.configure_cert(context)
    state = HttpsServer()
    state.ca_pem = authority.cert_pem.bytes()
    httpd = _Server(("127.0.0.1", 0), _handler(state))
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    state.base = f"https://127.0.0.1:{httpd.server_address[1]}"
    # A short poll interval: shutdown() waits up to one interval, once per test.
    thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
    thread.start()
    previous = _store.CLIENT_OPTIONS.get("allow_invalid_certificates", _UNSET)
    _store.CLIENT_OPTIONS["allow_invalid_certificates"] = True
    _store.reset()
    try:
        yield state
    finally:
        httpd.shutdown()
        httpd.server_close()
        if previous is _UNSET:
            del _store.CLIENT_OPTIONS["allow_invalid_certificates"]
        else:
            _store.CLIENT_OPTIONS["allow_invalid_certificates"] = previous
        _store.reset()


_UNSET = object()


@pytest.fixture
def https_server() -> Iterator[HttpsServer]:
    """A running local HTTPS server that ``rashid_core._store`` trusts."""
    with serving() as state:
        yield state


@pytest.fixture(scope="module", name="host")
def one_host() -> Iterator[HttpsServer]:
    """One server for all the examples of a module, and no wait between the retries."""
    with pytest.MonkeyPatch.context() as patch, serving() as state:
        patch.setitem(_store._RETRY, "max_retries", 0)
        _store.reset()
        yield state


# --- a server in its own process ----------------------------------------------

#: The files a crawl fetches. Every other file in a served tree is an asset.
DOCUMENT_SUFFIXES = (".json", ".md")


class ServedTree:
    """A directory served over HTTPS by a child process, and what it saw.

    rasterio holds the GIL while GDAL sends requests, so an in-process server would deadlock.
    """

    def __init__(self, child: subprocess.Popen[str], base: str, ca_pem: bytes) -> None:
        self._child = child
        self.base = base
        self.ca_pem = ca_pem

    def url(self, path: str) -> str:
        return f"{self.base}/{path.lstrip('/')}"

    def _ask(self, command: str) -> dict[str, Any]:
        assert self._child.stdin is not None
        assert self._child.stdout is not None
        self._child.stdin.write(command + "\n")
        self._child.stdin.flush()
        reply: dict[str, Any] = json.loads(self._child.stdout.readline())
        return reply

    def seen(self) -> list[Seen]:
        """Every request since the start or the last :meth:`reset`."""
        return [Seen(method, path, headers) for method, path, headers in self._ask("seen")["seen"]]

    def peak_in_flight(self) -> int:
        """The most asset requests open at once. Documents do not count."""
        return int(self._ask("peak")["peak"])

    def fail(self, path: str, count: int, agent: str) -> None:
        """Answer 503 to the next ``count`` requests for ``path`` from ``agent``."""
        self._ask(f"fail {path} {count} {agent}")

    def reset(self) -> None:
        self._ask("reset")


@contextmanager
def serving_tree(root: Path, latency: float = 0.0) -> Iterator[ServedTree]:
    """Serve every file under ``root`` from a child process until the block ends.

    Each non-``.json`` file waits ``latency``; only asset requests count toward the peak in flight.
    """
    child = subprocess.Popen(
        [sys.executable, "-m", "tests._https", str(root), str(latency)],
        cwd=Path(__file__).resolve().parent.parent,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert child.stdout is not None
    ready = json.loads(child.stdout.readline())
    previous = _store.CLIENT_OPTIONS.get("allow_invalid_certificates", _UNSET)
    _store.CLIENT_OPTIONS["allow_invalid_certificates"] = True
    _store.reset()
    try:
        yield ServedTree(child, ready["base"], ready["ca_pem"].encode())
    finally:
        # Restore the certificate option first: a child that will not stop
        # must not leave verification off for the rest of the session.
        if previous is _UNSET:
            del _store.CLIENT_OPTIONS["allow_invalid_certificates"]
        else:
            _store.CLIENT_OPTIONS["allow_invalid_certificates"] = previous
        _store.reset()
        assert child.stdin is not None
        child.stdin.close()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _serve_tree(root: Path, latency: float) -> None:
    """The child side of :func:`serving_tree`: serve, then answer on stdin."""
    with serving() as server:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            wait = 0.0 if path.suffix == ".json" else latency
            route = Route(body=path.read_bytes(), latency=wait)
            # The characters that obstore and rashid leave as they are in a request.
            name = quote(path.relative_to(root).as_posix(), safe="/!$&'()*+,;=:@[]^|")
            server.routes[f"/{name}"] = route
        server.counted = lambda path: not path.endswith(DOCUMENT_SUFFIXES)
        print(json.dumps({"base": server.base, "ca_pem": server.ca_pem.decode()}), flush=True)
        for line in sys.stdin:
            command = line.strip()
            if command == "seen":
                seen = [[s.method, s.path, s.headers] for s in list(server.seen)]
                reply: dict[str, Any] = {"seen": seen}
            elif command == "peak":
                reply = {"peak": server.peak_in_flight}
            elif command.startswith("fail "):
                _, route_path, count, agent = command.split(" ", 3)
                failing = server.routes[route_path]
                failing.fail_first, failing.fail_agent = int(count), agent
                reply = {}
            else:
                server.seen.clear()
                server.peak_in_flight = 0
                reply = {}
            print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    _serve_tree(Path(sys.argv[1]), float(sys.argv[2]))
