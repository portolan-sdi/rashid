"""Read https objects through obstore, and over urllib for what obstore cannot send or read.

Import obstore only through :func:`_store`: concurrent first imports of obstore can deadlock.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import cache, partial
from http import HTTPStatus
from itertools import chain
from typing import TYPE_CHECKING, Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote

from rashid_core import _trace
from rashid_core._href import (
    has_credentials,
    href_host,
    is_https_href,
    object_location,
    off_https_reference,
    redirect_url,
    same_origin,
    sendable_url,
    shown_text,
    shown_url,
)
from rashid_core._http import user_agent

if TYPE_CHECKING:
    from socket import socket
    from ssl import SSLContext
    from urllib.request import HTTPSHandler, OpenerDirector, Request

    _Answer = tuple[int, Any, int | None]

    from obstore.store import HTTPStore

log = logging.getLogger(__name__)

# Longest wait for the next bytes of a response, in either transport.
_IDLE = timedelta(seconds=30)


# obstore's errors name the status as "status code: 404 Not Found".
_STATUS = re.compile(r"status code: (\d{3})\b")

# They also give the time that the request took, which differs between two runs.
_ELAPSED = re.compile(r" in [\d.]+[^\W\d]?s\b")

# obstore's text for a response with no Content-Length, and for a redirect
# it would not follow.
_NO_LENGTH = "MissingContentLength"
_REDIRECT = "error following redirect"

#: Client options for every store; the urllib transport reads the same keys.
#: Tests add ``allow_invalid_certificates`` here to reach a self-signed local server.
CLIENT_OPTIONS: dict[str, Any] = {"read_timeout": _IDLE, "timeout": timedelta(hours=24)}

# Retry a 5xx or dropped connection up to 3 times within 30 s of the first attempt, since a
# host that throttles a parallel crawl answers 503 now and then. urllib reads the same values.
_RETRY: dict[str, Any] = {"max_retries": 3, "retry_timeout": _IDLE}

# The urllib transport's first wait before a retry; each retry doubles it.
_BACKOFF = 0.1  # seconds

# Held while obstore loads. See the module docstring.
_IMPORT_LOCK = threading.Lock()


def is_success(status: int) -> bool:
    """Whether an HTTP status is 2xx."""
    return HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES


class StoreError(OSError):
    """A failed request; ``status`` is its HTTP status, if any. An OSError: the data pass reads it as unread.

    The text shows no secret. ``refused``: an off-https redirect, or a HEAD lacking a length.
    """

    def __init__(self, message: str, status: int | None = None, *, refused: bool = False) -> None:
        super().__init__(shown_text(message))
        self.status = status
        self.refused = refused


class RangeIgnoredError(StoreError):
    """The host answers, and sends another part than the one asked for, or the whole object."""


class TooLargeError(StoreError):
    """A body longer than its caller allows; ``size`` is its length, when the host states one."""

    def __init__(
        self, url: str, limit: int, size: int | None = None, *, unsure: bool = False
    ) -> None:
        super().__init__(f"GET {shown_url(url)}: body exceeds {limit} bytes")
        self.limit, self.size = limit, size
        self.unsure = unsure  # whether the limit and the size count bytes that are not the file's


class Unsure(bytes):
    """An empty first chunk of an answer that can differ from the file, and ``why``."""

    why = ""


def _unsure(coding: str | None, status: int = HTTPStatus.OK) -> Iterator[Unsure]:
    """One :class:`Unsure` for a compressed answer, or for a status other than 200."""
    if is_compressed(coding or "") or status != HTTPStatus.OK:
        chunk = Unsure()
        chunk.why = (
            "compressed it" if is_compressed(coding or "") else f"answered with status {status}"
        )
        yield chunk


# An uploader can also set a value that changes no bytes, such as ``utf-8``.
_COMPRESSIONS = {"gzip", "x-gzip", "deflate", "compress", "x-compress", "br", "zstd", "dcb", "dcz"}


def is_compressed(coding: str) -> bool:
    """Whether a ``Content-Encoding`` says that the answer is a compressed form of the file."""
    return not _COMPRESSIONS.isdisjoint(part.strip().lower() for part in coding.split(","))


@cache
def _store(origin: str) -> HTTPStore:
    """One store, and so one connection pool, per ``https://host``."""
    with _IMPORT_LOCK:
        import obstore  # noqa: F401 - the package first, so it loads whole
        from obstore.store import HTTPStore

    options = {"user_agent": user_agent(), **CLIENT_OPTIONS}
    return HTTPStore.from_url(origin, client_options=options, retry_config=_RETRY)  # type: ignore[arg-type]


def reset() -> None:
    """Drop every cached client, so the next request reads ``CLIENT_OPTIONS`` again."""
    _store.cache_clear()
    _opener.cache_clear()
    _probe_opener.cache_clear()


def _locate(url: str) -> tuple[HTTPStore, str] | None:
    """The store and path from the shared object identity; None for urllib-only paths."""
    location = object_location(url)
    if location is None or location[0] != "https" or not location[1]:
        raise ValueError(f"refusing to fetch non-https URL: {shown_url(url)!r}")
    scheme, authority, path, query = location
    if not path or path.startswith("/") or query:
        return None
    return _store(f"{scheme}://{authority}"), path


def _error(method: str, url: str, exc: Exception) -> StoreError:
    """``exc`` as a :class:`StoreError`, with the status its text names."""
    text, url = str(exc), shown_url(url)
    match = _STATUS.search(text)
    if match is not None:
        return StoreError(f"{method} {url} returned {match[1]}", int(match[1]))
    if isinstance(exc, FileNotFoundError):
        return StoreError(f"{method} {url} returned 404", 404)
    reason = _ELAPSED.sub("", text.splitlines()[0]) if text else type(exc).__name__
    refused = _NO_LENGTH in text or _REDIRECT in text
    return StoreError(f"{method} {url}: {reason}", refused=refused)


def _urllib_can_read(exc: Exception) -> bool:
    """Whether urllib can send the request or read the answer obstore did not.

    urllib handles odd paths and missing ``Content-Length``; both refuse a redirect off https.
    """
    from obstore.exceptions import InvalidPathError

    return isinstance(exc, InvalidPathError) or _NO_LENGTH in str(exc)


# --- the urllib transport ----------------------------------------------------


class PrivateAddressError(ValueError):
    """A host that has an address outside the public internet, so no request goes to it."""


def _addresses(host: str, port: int) -> list[str]:
    """Every IP address of ``host``."""
    import socket

    return [str(info[4][0]) for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def _public_addresses(host: str, port: int) -> list[str]:
    """Every address of ``host``; raises :class:`PrivateAddressError` when one is not global."""
    from ipaddress import ip_address

    found = _addresses(host, port)
    for address in found:
        parsed = ip_address(address)
        parsed = getattr(parsed, "ipv4_mapped", None) or parsed
        if not parsed.is_global or parsed.is_multicast:
            raise PrivateAddressError(f"{host} has the non-public address {address}")
    return found


def _connect(addresses: list[str], address: tuple[str, int], *args: Any) -> socket:
    """A connection to the first of ``addresses`` that accepts one, without another DNS query."""
    from socket import create_connection

    failure = OSError(f"no address for {address[0]}")
    for ip in addresses:
        try:
            return create_connection((ip, address[1]), *args)
        except OSError as exc:
            failure = exc
    raise failure


def _public_handler(context: SSLContext) -> HTTPSHandler:
    """An https handler that connects, or sends a proxy, only to addresses that it checked."""
    from http.client import HTTPSConnection
    from urllib.request import HTTPSHandler

    class _PublicConnection(HTTPSConnection):
        _tunnel_host: str

        def connect(self) -> None:
            tunnel: str | None = getattr(self, "_tunnel_host", None)
            self._checked = _public_addresses(tunnel or self.host, self.port)
            if tunnel is None:
                self._create_connection = partial(_connect, self._checked)
            super().connect()

        def _tunnel(self) -> None:  # http.client has no public way to change the CONNECT target
            """Ask the proxy for an address that was checked, and keep the name for TLS."""
            name, self._tunnel_host = self._tunnel_host, self._checked[0]
            try:
                super()._tunnel()  # type: ignore[misc]
            finally:
                self._tunnel_host = name

    class _PublicHandler(HTTPSHandler):
        def https_open(self, req: Request) -> Any:
            return self.do_open(_PublicConnection, req, context=context)

    return _PublicHandler(context=context)


def _build_opener(*, follow: bool, public: bool = False) -> OpenerDirector:
    """A urllib opener with the store's TLS options that never steps off https.

    ``follow``: an off-https redirect raises :class:`StoreError`, where else every 3xx is an error.
    """
    import ssl
    from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener

    class _HttpsRedirects(HTTPRedirectHandler):
        def redirect_request(  # noqa: PLR0913, PLR0917 - stdlib HTTPRedirectHandler override keeps its signature
            self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
        ) -> Request | None:
            if has_credentials(newurl):
                raise StoreError(
                    f"redirect to a URL with a user name or a password refused: {shown_url(newurl)}"
                )
            if not is_https_href(newurl):
                raise StoreError(
                    f"redirect to a non-https URL refused: {shown_url(newurl)}", refused=True
                )
            moved = super().redirect_request(req, fp, code, msg, headers, newurl)
            if moved is not None and req.get_method() == "HEAD":
                moved.method = "HEAD"  # Python 3.11 follows the redirect of a HEAD with a GET
            return moved

    class _NoRedirects(HTTPRedirectHandler):
        def http_error_302(self, *_args: Any) -> None:
            """Leave the answer to urllib's default handler, which raises it."""

        http_error_301 = http_error_303 = http_error_302  # type: ignore[assignment]
        http_error_307 = http_error_308 = http_error_302  # type: ignore[assignment]

    context = ssl.create_default_context()
    if CLIENT_OPTIONS.get("allow_invalid_certificates"):
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    https = _public_handler(context) if public else HTTPSHandler(context=context)
    return build_opener(_HttpsRedirects() if follow else _NoRedirects(), https)


@cache
def _opener() -> OpenerDirector:
    return _build_opener(follow=True)


@cache
def _probe_opener(*, public: bool = False) -> OpenerDirector:
    """The probes' urllib opener: the same TLS options, and every redirect is an answer."""
    return _build_opener(follow=False, public=public)


def _request(
    url: str, method: str, headers: dict[str, str] | None, *, exact: bool = False
) -> Request:
    """Build every urllib request with the shared agent and HTTPS policy.

    ``exact`` keeps the escapes of a redirect target, which the server wrote for itself.
    """
    from urllib.request import Request

    if has_credentials(url):  # http.client reads a password as a port, and its error shows it
        raise StoreError(f"{method} {shown_url(url)}: urllib cannot send a user name or password")
    located = None if exact else _locate(url)
    if located is not None:
        store, path = located
        # Match obstore's path-segment encoding, including literal sub-delimiters.
        url = store.url + quote(path, safe="/!$&'()*+,-.:;=@_~[]^|")
    else:
        # An IRI goes out as its URI (RFC 3987 section 3.1), as obstore sends it.
        url = sendable_url(url)
    return Request(url, method=method, headers={"User-Agent": user_agent(), **(headers or {})})


# Fetch: the statuses a browser follows, and how many redirects it follows in one chain.
_REDIRECTS = (301, 302, 303, 307, 308)
_MAX_REDIRECTS = 20


@dataclass(frozen=True)
class Hop:
    """One answer of a probe's redirect chain, and the request that got it.

    ``stopped`` says why a browser gives up at this redirect, and ``failed`` why its target did not answer.
    """

    url: str
    origin: str | None  # the Origin header sent
    status: int
    headers: list[tuple[str, str]]
    stopped: str | None = None
    failed: str | None = None
    version: int | None = None  # of HTTP/1.x, as http.client gives it: 10 or 11


def _send_probe(request: Request, *, public: bool = False) -> tuple[int, Any, int | None]:
    """The status, headers, and HTTP version of one answer; an HTTP error is an answer as well."""
    opener = _probe_opener(public=True) if public else _probe_opener()
    try:
        with opener.open(request, timeout=_IDLE.total_seconds()) as response:
            return response.status, response.headers, getattr(response, "version", None)
    except HTTPError as exc:
        with exc:
            return exc.code, exc.headers, getattr(exc.fp, "version", None)


def _next_url(url: str, location: str, followed: int) -> tuple[str | None, str | None]:
    """The URL a browser requests next after a redirect, or why it stops there."""
    target = redirect_url(url, location)
    if target is None:
        return None, "the redirect names no valid https URL"
    if has_credentials(location) or has_credentials(target):
        return None, "the redirect names a URL with credentials"
    if followed >= _MAX_REDIRECTS:
        return None, f"the chain has more than {_MAX_REDIRECTS} redirects"
    return target, None


def _send_hop(
    request: Request, hops: list[Hop], dead: dict[str, str], send: Callable[[Request], _Answer]
) -> tuple[int, Any, int | None] | None:
    """One answer of a chain; None, with the reason on the last of ``hops``, when its target is down.

    ``dead`` maps each other host that did not answer to its error, so nobody waits for it twice.
    """
    host = href_host(request.full_url)
    if not hops:
        sent = send(request)
        dead.pop(host, None)  # it answers again
        return sent
    answered = {href_host(hop.url) for hop in hops}
    reason = None if host in answered else dead.get(host)
    if reason is None:
        try:
            return send(request)
        except PrivateAddressError:
            raise
        except Exception as exc:  # urllib raises many types; the message is what matters
            reason = shown_text(str(exc), request.full_url)
            # A URLError means that no answer came; a reset or any other error can concern one file.
            down = isinstance(exc, URLError) and not isinstance(exc.reason, ConnectionResetError)
            if down and host not in answered:
                dead[host] = reason
    failed = f"{shown_url(request.full_url)}, which failed: {reason}"
    hops[-1] = replace(hops[-1], failed=failed)
    return None


def probe(  # noqa: PLR0913 - one argument for each property of the request
    url: str,
    method: str,
    headers: dict[str, str],
    *,
    exact: bool = False,
    dead: dict[str, str] | None = None,
    public: bool = False,
) -> list[Hop]:
    """Every answer to one probe: each https redirect, then the last one. Nothing is retried.

    An ``Origin`` becomes ``null`` once the chain changes origin. ``public`` refuses a private host.
    """
    hops: list[Hop] = []
    dead = {} if dead is None else dead
    send = partial(_send_probe, public=True) if public else _send_probe
    while True:
        request = _request(url, method, headers, exact=exact or bool(hops))
        url = request.full_url  # a relative Location resolves against the URL sent
        answer = _send_hop(request, hops, dead, send)
        if answer is None:
            return hops
        status, answered, version = answer
        target, stopped = None, None
        location = answered.get("location")
        # A preflight never follows a redirect, and no probe follows one off https.
        moved = status in _REDIRECTS and method != "OPTIONS" and location is not None
        if moved and not off_https_reference(location):
            target, stopped = _next_url(url, location, len(hops))
        sent = list(answered.items())
        hops.append(Hop(url, headers.get("Origin"), status, sent, stopped, version=version))
        if target is None:
            return hops
        if "Origin" in headers and not same_origin(url, target):
            headers = {**headers, "Origin": "null"}
        if public and target.partition("#")[0] in {hop.url.partition("#")[0] for hop in hops}:
            hops[-1] = replace(hops[-1], stopped="the redirects lead back to an earlier URL")
            return hops
        url = target


def bucket_region(bucket: str) -> str | None:
    """The AWS region of an S3 bucket, from the ``x-amz-bucket-region`` header, or None.

    S3 sends it on any answer for a bucket, even 301 or 403. A 404, no such bucket, raises StoreError.
    """
    url = f"https://s3.amazonaws.com/{quote(bucket, safe='')}"
    _trace.count("http.heads")
    try:
        with _trace.span("http.head"):
            answer = probe(url, "HEAD", {})[-1]
    except OSError as exc:
        log.debug("bucket region of %s: %s", bucket, exc)
        return None
    if answer.status == HTTPStatus.NOT_FOUND:
        raise StoreError(f"Amazon S3 has no bucket '{bucket}'", HTTPStatus.NOT_FOUND)
    return {k.lower(): v for k, v in answer.headers}.get("x-amz-bucket-region") or None


def list_objects(
    scheme: str, bucket: str, prefix: str, *, limit: int, config: dict[str, Any]
) -> tuple[list[tuple[str, int]], bool]:
    """List up to ``limit`` objects under ``prefix`` in a ``s3``/``gs``/``az`` bucket, unsigned.

    Returns ``(key, size)`` pairs in order, and whether more exist past ``limit``.
    """
    with _IMPORT_LOCK:
        import obstore
        from obstore.store import AzureStore, GCSStore, S3Store

    stores = {"s3": S3Store, "gs": GCSStore, "az": AzureStore}
    options = {"user_agent": user_agent(), **CLIENT_OPTIONS}
    url = f"{scheme}://{bucket}/{prefix}"
    _trace.count("http.lists")
    found: list[tuple[str, int]] = []
    with _trace.span("http.list"):
        try:
            store = stores[scheme](
                bucket,
                skip_signature=True,
                client_options=options,
                retry_config=_RETRY,
                **config,
            )
            stream = obstore.list(store, prefix or None, chunk_size=1000)
            for meta in chain.from_iterable(stream):
                if len(found) == limit:
                    return found, True
                found.append((meta["path"], int(meta["size"])))
        except Exception as exc:  # obstore raises its own types; the status is in the text
            raise _error("LIST", url, exc) from exc
    return found, False


def _send(url: str, method: str, headers: dict[str, str] | None) -> Any:
    """Open ``url`` over urllib, retrying a 5xx or a failed connection as obstore does."""
    request = _request(url, method, headers)
    url = shown_url(url)
    idle = CLIENT_OPTIONS["read_timeout"].total_seconds()
    deadline = time.monotonic() + _RETRY["retry_timeout"].total_seconds()
    attempt = 0
    cause: Exception
    while True:
        try:
            return _opener().open(request, timeout=idle)
        except HTTPError as exc:
            exc.close()
            error = StoreError(f"{method} {url} returned {exc.code}", exc.code)
            retry, cause = exc.code >= HTTPStatus.INTERNAL_SERVER_ERROR, exc
        except StoreError:
            raise
        except Exception as exc:  # urllib raises many types; the message is what matters
            error = StoreError(f"{method} {url}: {shown_text(str(exc), request.full_url)}")
            retry, cause = True, exc
        delay = _BACKOFF * 2**attempt
        if not retry or attempt >= _RETRY["max_retries"] or time.monotonic() + delay > deadline:
            raise error from cause
        _trace.count("http.retries")
        log.debug("%s %s: retry %d in %.1fs after %s", method, url, attempt + 1, delay, error)
        time.sleep(delay)
        attempt += 1


@contextmanager
def _urlopen(url: str, method: str, headers: dict[str, str] | None = None) -> Iterator[Any]:
    """An open urllib response; every failure, including a read's, is a :class:`StoreError`."""
    response = _send(url, method, headers)
    try:
        with response:
            yield response
    except StoreError:
        raise
    except Exception as exc:  # urllib raises many types; the message is what matters
        raise StoreError(f"{method} {shown_url(url)}: {shown_text(str(exc), url)}") from exc


def _urllib_get(url: str, max_bytes: int | None) -> bytes:
    with _urlopen(url, "GET") as response:
        body: bytes = response.read() if max_bytes is None else response.read(max_bytes + 1)
    if max_bytes is not None and len(body) > max_bytes:
        raise StoreError(f"GET {shown_url(url)}: body exceeds {max_bytes} bytes")
    return body


# --- reads -------------------------------------------------------------------


def get(url: str, *, max_bytes: int | None = None) -> bytes:
    """The whole body of ``url``. Raises :class:`StoreError` past ``max_bytes``."""
    _trace.count("http.gets")
    with _trace.span("http.get"):
        located = _locate(url)
        if located is None:
            _fallback("GET", url, "obstore cannot request this path")
            return _urllib_get(url, max_bytes)
        import obstore

        try:
            result = obstore.get(*located)
            if max_bytes is not None and result.meta["size"] > max_bytes:
                raise StoreError(f"GET {shown_url(url)}: body exceeds {max_bytes} bytes")
            body = result.bytes().to_bytes()
            log.debug("GET %s: %d bytes", shown_url(url), len(body))
            return body
        except StoreError:
            raise
        except Exception as exc:  # obstore raises several types; the text has the status
            if not _urllib_can_read(exc):
                error = _error("GET", url, exc)
                log.debug("%s", error)
                raise error from exc
            _fallback("GET", url, exc)
        return _urllib_get(url, max_bytes)


def _fallback(method: str, url: str, reason: object) -> None:
    """Record that ``url`` goes out over urllib instead of obstore, and why."""
    _trace.count("http.urllib_fallbacks")
    named = shown_url(url)
    log.debug("%s %s: over urllib: %s", method, named, shown_text(str(reason).splitlines()[0], url))


def content_length(header: str | None) -> int | None:
    """The byte count a ``Content-Length`` header states; None when it states none.

    ``str.isdigit`` takes characters that ``int`` refuses, and ``int`` refuses very long numbers.
    """
    stated = re.fullmatch(r"0*([0-9]{1,19})", header or "")
    return None if stated is None else int(stated[1])


def head_size(url: str) -> int:
    """The ``Content-Length`` a HEAD of ``url`` answers."""
    return int(head(url)["content-length"])


def _stated(size: int, served: dict[str, str | None]) -> dict[str, str]:
    """The headers of a HEAD answer, without the ones that the host did not send."""
    return {"content-length": str(size), **{k: v for k, v in served.items() if v is not None}}


def head(url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    """The length, type, and ETag that a HEAD of ``url`` answers, by header name.

    With ``extra`` headers to send, over urllib, it gives every header of a 200, also with no length.
    """
    _trace.count("http.heads")
    with _trace.span("http.head"):
        located = None if extra is not None else _locate(url)
        if located is not None:
            import obstore
            from obstore.exceptions import InvalidPathError

            try:
                # obstore.head has no attributes, and a get with this option sends the same HEAD.
                answer = obstore.get(*located, options={"head": True})
                size = int(answer.meta["size"])
                log.debug("HEAD %s: %d bytes", shown_url(url), size)
                media_type, etag = answer.attributes.get("Content-Type"), answer.meta["e_tag"]
                return _stated(size, {"content-type": media_type, "etag": etag})
            except Exception as exc:  # obstore raises several types; the text has the status
                if not isinstance(exc, InvalidPathError):
                    error = _error("HEAD", url, exc)
                    log.debug("%s", error)
                    raise error from exc
        if extra is None:
            _fallback("HEAD", url, "obstore cannot request this path")
        with _urlopen(url, "HEAD", extra) as response:
            if extra is not None:
                if response.status != HTTPStatus.OK:  # such as a 206, whose headers describe a part
                    status = response.status
                    raise StoreError(f"HEAD {shown_url(url)} returned {status}", status)
                sent = response.headers
                return {name.lower(): ", ".join(sent.get_all(name)) for name in sent}
            length = content_length(response.headers.get("Content-Length"))
            served = {name: response.headers.get(name) for name in ("content-type", "etag")}
        if length is None:
            raise StoreError(f"HEAD {shown_url(url)} returned no Content-Length", refused=True)
        return _stated(length, served)


_RANGE_IGNORED = "GET {} returned the whole object, or another part, in place of a range"


def _strict_range(response: Any, url: str, start: int, end: int) -> tuple[bytes, int | None]:
    """The bytes of a 206 for ``start`` to ``end``, or to the end of a shorter object, and its size."""
    part: bytes = response.read(end - start) if response.status != HTTPStatus.OK else b""
    served = response.headers.get("Content-Range") or ""
    match = re.fullmatch(rf"bytes {start}-([0-9]{{1,18}})/(\*|[0-9]{{1,18}})", served)
    if match is not None and response.status == HTTPStatus.PARTIAL_CONTENT:
        stop, size = int(match[1]) + 1, None if match[2] == "*" else int(match[2])
        whole = stop == end and (size is None or size >= end)
        if part and stop - start == len(part) and (whole or (stop < end and size == stop)):
            return part, size
    raise RangeIgnoredError(_RANGE_IGNORED.format(shown_url(url)))


def get_start(url: str, end: int) -> tuple[bytes, int | None, str]:
    """The bytes before ``end``, the size of the whole object if stated, and the Content-Encoding.

    A server that ignores ``Range`` raises a RangeIgnoredError.
    """
    _trace.count("http.ranges")
    with _trace.span("http.range"):
        located = _locate(url)
        if located is None:
            _fallback("GET", url, "obstore cannot request this path")
        else:
            import obstore
            from obstore.exceptions import NotSupportedError

            try:
                answer = obstore.get(*located, options={"range": (0, end)})
                coding = answer.attributes.get("Content-Encoding", "")
                return bytes(answer.bytes()), int(answer.meta["size"]), str(coding)
            except NotSupportedError:
                raise RangeIgnoredError(_RANGE_IGNORED.format(shown_url(url))) from None
            except Exception as exc:  # obstore raises several types; the text has the status
                if not _urllib_can_read(exc):
                    raise _error("GET", url, exc) from exc
                _fallback("GET", url, exc)
        with _urlopen(url, "GET", {"Range": f"bytes=0-{end - 1}"}) as response:
            return *_strict_range(response, url, 0, end), response.headers["Content-Encoding"] or ""


def get_range(url: str, start: int, end: int, *, or_whole: bool = True) -> bytes:
    """Bytes ``start`` up to, not including, ``end``.

    A server that ignores ``Range`` answers 200; then read whole and slice, or raise a StoreError.
    """
    _trace.count("http.ranges")
    with _trace.span("http.range"):
        located = _locate(url)
        if located is not None:
            import obstore
            from obstore.exceptions import NotSupportedError

            try:
                return obstore.get_range(*located, start=start, end=end).to_bytes()
            except NotSupportedError:
                if not or_whole:
                    raise RangeIgnoredError(_RANGE_IGNORED.format(shown_url(url))) from None
                log.debug("GET %s: range ignored; reading the whole object", shown_url(url))
                return get(url)[start:end]
            except Exception as exc:  # obstore raises several types; the text has the status
                if not _urllib_can_read(exc):
                    raise _error("GET", url, exc) from exc
                _fallback("GET", url, exc)
        else:
            _fallback("GET", url, "obstore cannot request this path")
        with _urlopen(url, "GET", {"Range": f"bytes={start}-{end - 1}"}) as response:
            ignored = response.status == HTTPStatus.OK
            if not or_whole:
                return _strict_range(response, url, start, end)[0]
            data: bytes = response.read()
        return data[start:end] if ignored else data


def stream(url: str, chunk_size: int, limit: int | None = None) -> Iterator[bytes]:
    """The body of ``url`` in chunks. No request leaves until iteration starts.

    A body past ``limit`` bytes raises :class:`TooLargeError`, unread when the host states its length.
    """
    _trace.count("http.streams")
    log.debug("GET %s: streaming", shown_url(url))
    located = _locate(url)
    # obstore drops an answer that states no length, so the body of a limited read could come twice.
    if located is not None and limit is None:
        import obstore

        try:
            result = obstore.get(*located)
        except Exception as exc:  # obstore raises several types; the text has the status
            if not _urllib_can_read(exc):
                raise _error("GET", url, exc) from exc
            _fallback("GET", url, exc)
        else:
            yield from _unsure(result.attributes.get("Content-Encoding"))
            try:
                for chunk in result.stream(min_chunk_size=chunk_size):
                    yield bytes(chunk)
            except Exception as exc:  # obstore raises several types; the text has the status
                raise _error("GET", url, exc) from exc
            return
    elif limit is None:
        _fallback("GET", url, "obstore cannot request this path")
    with _urlopen(url, "GET") as response:
        yield from _read_body(response, url, chunk_size, limit)


def _read_body(response: Any, url: str, chunk_size: int, limit: int | None) -> Iterator[bytes]:
    """An open response, up to ``limit`` bytes; one more byte is asked for, to see the end."""
    stated = content_length(response.headers.get("Content-Length"))
    doubt = list(_unsure(response.headers.get("Content-Encoding"), response.status))
    if limit is not None and stated is not None and stated > limit:
        raise TooLargeError(url, limit, stated, unsure=bool(doubt))
    yield from doubt
    got = 0
    # A filling read can consume EOF with a short chunk, then read TLS past EOF on Windows.
    while chunk := response.read1(
        chunk_size if limit is None else min(chunk_size, limit - got) or 1
    ):
        got += len(chunk)
        if limit is not None and got > limit:
            raise TooLargeError(url, limit, unsure=bool(doubt))
        yield chunk
    if stated is not None and got < stated:
        raise StoreError(f"GET {shown_url(url)} ended after {got} of {stated} bytes")
