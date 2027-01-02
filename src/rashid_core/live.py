"""Live-hosting pass: probe the publisher's servers for the Data Storage MUSTs (core.md).

Range and CORS probe once per host, HEADs once per URL; upstream hosts are exempt (PORTO-CORE-073).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from http import HTTPStatus
from itertools import chain, islice
from pathlib import PurePosixPath
from typing import Any, NamedTuple, Protocol

from rashid_core import _store, _trace
from rashid_core._guides import (
    GUIDE_LINK_ID,
    GuideLink,
    broken_links,
    declared_paths,
    guide_links,
    is_declared,
)
from rashid_core._href import (
    canonical_url,
    containment_href,
    has_credentials,
    href_host,
    iri_to_uri,
    is_absolute_href,
    is_https_href,
    live_host_href,
    location_key,
    names_directory,
    normalize_live_base,
    off_https_reference,
    redirect_url,
    resolve_live_base,
    shown_text,
    shown_url,
    shown_value,
    split_href,
    store_member_href,
    wire_url,
)
from rashid_core._media import (
    is_partial_read_media_type,
    is_zarr_store_asset,
    media_base_type,
    names_a_format,
    serves_declared_type,
)
from rashid_core._profile import declared_schema_uris, profile_version
from rashid_core._stac import (
    assets_of,
    https_alternate,
    indexed_links_of,
    is_integer,
    is_source_asset,
    read_target,
    roles_of,
)
from rashid_core.catalog import CatalogGraph, Kind, Node
from rashid_core.ids import (
    LIV_CORS_EXPOSE,
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_HEAD_LENGTH,
    LIV_HTTP_VERSION,
    LIV_LINK_TARGET,
    LIV_MEDIA_TYPE,
    LIV_NOT_SERVED,
    LIV_OFF_HTTPS,
    LIV_RANGE,
    LIV_RANGE_CLIENTS,
    LIV_SELF_BASE,
    LIV_UNAVAILABLE,
    ZAR_CORS,
)
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.report import LinkCoverage, LiveCoverage

log = logging.getLogger(__name__)


# Assets are declared on collections and items; catalogs carry none.
_LIVE_KINDS: tuple[Kind, ...] = ("collection", "item")

# Links are declared on every object kind.
_LINK_KINDS: tuple[Kind, ...] = ("catalog", "collection", "item")

# Concurrent HEADs against one host.
_WORKERS = 32
# Assets of one kind tried in place of a first asset that did not answer for its host.
_STAND_INS = 5
# Why no asset answered for its host.
_NO_ANSWER = "redirects off https or to no readable URL, is missing, or is unreachable"
# Assets one finding names before it counts the rest.
_SHOWN = 10

#: Zarr store metadata documents probed per run, since each is a request to somebody's host.
#: Stores past the cap are reported as unchecked.
_MAX_ZARR_PROBES = 64

# Links that lead to somebody else's page, and how many of their URLs and hosts one run asks.
_EXTERNAL_RELS = ("via", "canonical", "license", "describedby")
_MAX_EXTERNAL_LINKS = 64
_EXTERNAL_WORKERS = 8
# A host that answers so wants fewer requests.
_THROTTLED = (HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.SERVICE_UNAVAILABLE)

# An arbitrary origin: a read-permitting CORS policy answers any origin, and a
# restrictive one will not match this, correctly failing the check.
_PROBE_ORIGIN = "https://rashid-live-probe.invalid"

# core.md, Data Storage — the response headers a server MUST expose to browsers
# for a partial-read file.
_REQUIRED_EXPOSED = (
    "Content-Range",
    "Accept-Ranges",
    "ETag",
)

# core.md, Data Storage: the oldest version a server may speak, as http.client gives it.
_HTTP_1_1 = 11

# core.md, Data Storage: request headers a server MUST allow for a partial-read file.
# The conditional ones let a browser revalidate a cached range instead of refetching it.
_REQUIRED_REQUEST = (
    "Range",
    "If-Match",
    "If-Modified-Since",
    "If-None-Match",
    "If-Unmodified-Since",
)


@dataclass(frozen=True)
class ProbeResponse:
    """One HTTP response, reduced to what the checks read.

    ``headers`` maps lowercased names to raw values. The rest describes a redirect chain, if any.
    """

    status: int
    headers: dict[str, str]
    url: str | None = None  # the URL that answered; None for the URL probed
    origin: str | None = _PROBE_ORIGIN  # the Origin sent, which a redirect can change to "null"
    redirects: tuple[ProbeResponse, ...] = ()  # each redirect followed to get here, in order
    stopped: str | None = None  # why a browser gives up at this redirect
    failed: str | None = None  # the target of this redirect that did not answer, and why
    version: int | None = None  # the HTTP version as http.client gives it, 10 for HTTP/1.0

    def __post_init__(self) -> None:
        for name in ("stopped", "failed"):
            text = getattr(self, name)
            shown = None if text is None else shown_text(text, self.header("location"))
            object.__setattr__(self, name, shown)

    def header(self, name: str) -> str | None:
        return self.headers.get(name.lower())

    def access_denied(self) -> bool:
        """Only authentication denials make conformance probes inaccessible."""
        return self.status in (401, 403)

    def not_served(self) -> bool:
        """The host answered that it has no such file."""
        return self.status in (HTTPStatus.NOT_FOUND, HTTPStatus.GONE)

    def unreachable(self) -> bool:
        """The host, or the target of its redirect, did not answer the request, which settles nothing."""
        return self.failed is not None or _store.is_unreachable(self.status)

    def chain(self) -> tuple[ProbeResponse, ...]:
        """Every answer of the probe in order, this one last."""
        return (*self.redirects, self)

    def outcome(self) -> str:
        """The :class:`LiveCoverage` count that this answer belongs to."""
        if self.not_served():
            return "absent"
        if self.access_denied():
            return "denied"
        if self.unreachable():
            return "unreachable"
        return "served" if _store.is_success(self.status) else "other"

    def settled(self) -> bool:
        """Whether the host said what it has at the URL, and did not lead elsewhere or fail."""
        return not (self.unreachable() or self.stopped is not None or self.off_https() is not None)

    def no_answer(self) -> bool:
        """Whether the file did not answer: it is missing, unreachable, or behind a bad redirect."""
        redirected = self.off_https() is not None or self.stopped is not None
        return redirected or self.not_served() or self.unreachable()

    def off_https(self) -> str | None:
        """The non-https URL this response redirects to; None for any other answer.

        Redirects within https are followed first, so a 3xx here leaves https or names no location.
        """
        if not HTTPStatus.MULTIPLE_CHOICES <= self.status < HTTPStatus.BAD_REQUEST:
            return None
        location = self.header("location")
        if location is None or not off_https_reference(location):
            return None
        return location


class Prober(Protocol):
    """Issues the three probe requests against one URL.

    :meth:`head` and the optional ``request`` and ``request_external`` must be thread-safe.
    """

    def get_range(self, url: str) -> ProbeResponse:
        """GET with ``Range: bytes=0-0`` and an ``Origin`` header.

        Servers send ``Access-Control-*`` headers only to a request with ``Origin``.
        """

    def head(self, url: str) -> ProbeResponse:
        """Plain HEAD."""

    def preflight(self, url: str) -> ProbeResponse:
        """OPTIONS preflight asking to send ``GET`` with a ``Range`` header.

        GET and HEAD are CORS-safelisted, so ``Access-Control-Allow-Methods`` is not checked.
        """


@dataclass(frozen=True)
class _Target:
    """One probeable file: where it is declared, and what the checks read off it.

    An asset, or a metadata document that stands in for a host with no asset.
    """

    node: Node
    key: str
    url: str
    declared_size: int | None
    partial_read: bool  # range rules bind only these (PORTO-CORE-043, PORTO-CORE-045)
    pointer: str  # the href that names the file
    subject: str  # how a message names it
    roles: tuple[str, ...] = ()
    # False when no publish base tells the catalog's own hosts from upstream
    # ones (PORTO-CORE-073): the MUSTs may not bind this host, so it warns.
    owned: bool = True
    media_type: object = None
    strict: bool = False  # --live-strict: an unreachable file on the publish host is an error

    @property
    def is_asset(self) -> bool:
        return self.pointer.startswith(json_pointer("assets"))

    @property
    def severity(self) -> Severity:
        return Severity.ERROR if self.owned else Severity.WARNING

    def unreachable(self, message: str) -> Finding:
        """The file, or its host, did not answer."""
        return _unreachable(message, self.node, strict=self.strict and self.owned)

    def server_finding(
        self,
        rule_id: str,
        *,
        message: str,
        fix_hint: str | None = None,
        expected: object | None = None,
        actual: object | None = None,
    ) -> Finding:
        """Report a hosting defect against this asset and its URL's host."""
        host = href_host(self.url)
        return Finding(
            rule_id=rule_id,
            severity=self.severity,
            message=f"host '{host}': {message}",
            path=str(self.node.path),
            object_id=self.node.id,
            json_pointer=self.pointer,
            fix_hint=fix_hint,
            expected=expected,
            actual=actual,
        )


class _ClientRequest(NamedTuple):
    """One request that range readers send, and ``judge``, which says what is wrong with its answer."""

    what: str
    judge: Callable[[ProbeResponse], str | None]
    url: str
    byte_range: str | None = None
    method: str = "GET"
    etag: str | None = None

    def headers(self) -> dict[str, str]:
        sent = {"Range": self.byte_range, "If-None-Match": self.etag}
        return {name: value for name, value in sent.items() if value is not None}


class _HostProbe(NamedTuple):
    """One representative's ranged GET and preflight, and why the file did not answer, if so.

    ``unanswered`` also holds a redirect that blocks the read; a failed preflight is a warning.
    """

    ranged: ProbeResponse
    preflighted: ProbeResponse | Finding | None
    unanswered: list[Finding]


class _Publish(NamedTuple):
    """The publish base, whether the caller named it, and whether a dead host there is an error."""

    base: str | None
    named: bool
    strict: bool


@dataclass(frozen=True)
class _LinkTarget:
    """One probeable link target: the first link, in path order, naming its URL."""

    node: Node
    index: int
    rel: object
    href: str
    url: str
    strict: bool = False
    media_type: object = None
    others: tuple[_LinkTarget, ...] = ()  # later links to the URL, one for each other type


def _lower_headers(items: Any) -> dict[str, str]:
    """Header names lowercased; a repeated name joins its values with ", ", as Fetch does."""
    headers: dict[str, str] = {}
    for name, value in items:
        key = str(name).lower()
        headers[key] = f"{headers[key]}, {value}" if key in headers else str(value)
    return headers


def _probe_response(
    url: str, method: str, headers: dict[str, str], **options: Any
) -> ProbeResponse:
    """The last answer of a probe, holding the redirects before it. A 4xx or 5xx is an answer too.

    ``options`` go to :func:`_store.probe`.
    """
    hops = [
        ProbeResponse(
            status=hop.status,
            headers=_lower_headers(hop.headers),
            url=hop.url,
            origin=hop.origin,
            stopped=hop.stopped,
            failed=hop.failed,
            version=hop.version,
        )
        for hop in _store.probe(url, method, headers, **options)
    ]
    return replace(hops[-1], redirects=tuple(hops[:-1]))


class _DefaultProber:
    """The default prober, https only: GET and preflight over urllib, HEADs over pooled obstore.

    A HEAD obstore cannot return in full is resent over urllib, which tells a dead redirect apart.
    """

    def __init__(self) -> None:
        self._dead: dict[str, str] = {}  # a redirect target's host -> its transport error
        self._detours: set[str] = set()  # hosts that redirect to a dead one

    def get_range(self, url: str) -> ProbeResponse:
        return self._send(url, "GET", {"Range": "bytes=0-0", "Origin": _PROBE_ORIGIN})

    def head(self, url: str) -> ProbeResponse:
        if href_host(url) in self._detours:
            # One request tells which target is down, where obstore would retry it.
            with suppress(Exception):  # the HEAD below reports a host that is down
                answer = self._send(url, "HEAD", {})
                if answer.failed is not None or not answer.unreachable():
                    return answer
        try:
            served = _store.head(url)
        except _store.StoreError as exc:
            failure = None if exc.status is not None or exc.refused else exc
        else:
            return ProbeResponse(200, served)
        if failure is not None:
            # obstore does not say whether this host failed or the target of its redirect.
            try:
                return self._send(url, "HEAD", {})
            except Exception:
                raise failure from None
        return self._send(url, "HEAD", {})

    def _send(self, url: str, method: str, headers: dict[str, str]) -> ProbeResponse:
        answer = _probe_response(url, method, headers, dead=self._dead)
        if answer.failed is not None:
            self._detours.add(href_host(url))
        return answer

    def preflight(self, url: str) -> ProbeResponse:
        return self._options(url, _PROBE_ORIGIN, exact=False)

    def preflight_hop(self, url: str, origin: str) -> ProbeResponse:
        """The preflight a browser sends to a redirect's target, with the ``Origin`` it has there."""
        return self._options(url, origin, exact=True)

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        """One cross-origin request with ``headers``, sent once and never retried."""
        return self._send(url, method, {"Origin": _PROBE_ORIGIN, **headers})

    def request_external(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        """:meth:`request` to somebody else's host: ``url`` as written, and no private network."""
        sent = {"Origin": _PROBE_ORIGIN, **headers}
        return _probe_response(url, method, sent, exact=True, dead=self._dead, public=True)

    def _options(self, url: str, origin: str, *, exact: bool) -> ProbeResponse:
        headers = {
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": ", ".join(_REQUIRED_REQUEST),
        }
        return _probe_response(url, "OPTIONS", headers, exact=exact)


def _assets_with_hrefs(graph: CatalogGraph) -> Iterator[tuple[Node, str, dict[str, Any]]]:
    """Every readable object's assets that declare an href, in a fixed order.

    Sorted paths and asset keys make each host's first target, the probe representative, fixed.
    """
    for node in graph.checked(*_LIVE_KINDS):
        if node.parse_error is not None:
            continue
        for _pointer, key, asset in sorted(assets_of(node), key=lambda entry: entry[1]):
            if isinstance(asset.get("href"), str):
                yield node, key, asset


def _probe_url(graph: CatalogGraph, node: Node, href: str, base: str | None) -> str | None:
    """The URL to probe for ``href``, or None when it is not probeable.

    An absolute href keeps its path and query; a relative one joins the publish base, wire-encoded.
    """
    url = live_host_href(str(graph.href_path(node).parent), href, base)
    if url is None:
        return None
    return canonical_url(url if is_absolute_href(href) else wire_url("", url))


def _targets_by_host(
    graph: CatalogGraph, base_url: str | None = None, *, strict: bool = False
) -> dict[str, list[_Target]]:
    """Probeable assets by host: absolute https hrefs, plus relative ones under ``base_url``.

    ``base_url`` also names the publish host; absolute hrefs on other hosts drop (PORTO-CORE-073).
    """
    base = normalize_live_base(base_url) if base_url is not None else None
    by_host: dict[str, list[_Target]] = {}
    seen: set[str] = set()
    streamed = {
        _probe_url(graph, node, href, base) for node, _index, href, _type in _pmtiles_links(graph)
    }

    def add(node: Node, href: str, *, new_url_only: bool = False, **fields: Any) -> None:
        url = _probe_url(graph, node, href, base)
        if url is None:
            return
        if new_url_only and url in seen:
            return
        seen.add(url)
        fields["partial_read"] = fields["partial_read"] or url in streamed
        by_host.setdefault(href_host(url), []).append(
            _Target(node=node, url=url, owned=base is not None, strict=strict, **fields)
        )

    for node in graph.checked(*_LIVE_KINDS):
        if node.parse_error is not None:
            continue
        for _pointer, key, asset in sorted(assets_of(node), key=lambda entry: entry[1]):
            # A store href is a key prefix; PTL-ZAR-003 probes its zarr.json.
            href = None if is_zarr_store_asset(asset) else read_target(asset)
            if href is None:
                continue
            size = asset.get("file:size")
            add(
                node,
                href,
                key=key,
                declared_size=size if is_integer(size) and size >= 0 else None,
                partial_read=is_partial_read_media_type(asset.get("type")),
                pointer=json_pointer("assets", key, "href"),
                subject=f"asset '{key}'",
                roles=tuple(roles_of(asset)),
                media_type=asset.get("type"),
            )
    # A rel:pmtiles link that names no asset's URL is a partial-read file of its own.
    for node, index, href, declared in _pmtiles_links(graph):
        add(
            node,
            href,
            new_url_only=True,
            key="",
            declared_size=None,
            partial_read=True,
            media_type=declared,
            pointer=json_pointer("links", index, "href"),
            subject=f"link rel:'pmtiles' href '{shown_url(href)}'",
        )
    return by_host


def _pmtiles_links(graph: CatalogGraph) -> Iterator[tuple[Node, int, str, object]]:
    """``rel: pmtiles`` links: a client reads their target in ranges (web-map-links)."""
    for node in graph.checked(*_LIVE_KINDS):
        if node.parse_error is not None:
            continue
        for index, link in indexed_links_of(node):
            href = link.get("href")
            if link.get("rel") == "pmtiles" and isinstance(href, str) and href:
                yield node, index, href, link.get("type")


def _pmtiles_types(graph: CatalogGraph) -> Iterator[_LinkTarget]:
    """The type that each absolute ``rel: pmtiles`` link declares, also for the URL of an asset."""
    for node, index, href, declared in _pmtiles_links(graph):
        url = _probe_url(graph, node, href, None)
        if url is not None:
            yield _LinkTarget(node, index, "pmtiles", href, url, media_type=declared)


def _unprobeable_assets(graph: CatalogGraph, base: str | None) -> list[str]:
    """``<path>#/assets/<key>`` for assets with a secret or non-https href and no alternate probed.

    An alternate on another host than the base is skipped too. PMTiles links with a secret follow.
    """
    unprobeable = []
    for node in graph.checked(*_LIVE_KINDS):
        if node.parse_error is not None:
            continue
        directory = str(graph.href_path(node).parent)
        for pointer, _key, asset in assets_of(node):
            href = asset.get("href")
            if not isinstance(href, str) or not href:
                continue
            store = is_zarr_store_asset(asset) and not is_source_asset(asset)
            if store and _store_url(graph, node, asset, base) is not None:
                continue  # its metadata is read on any host
            target = read_target(asset)
            if (
                target is None
                or has_credentials(target)
                or (target != href and live_host_href(directory, target, base) is None)
            ):
                unprobeable.append(f"{node.path}#{pointer}")
    for node, index, href, _type in _pmtiles_links(graph):
        if has_credentials(href):
            unprobeable.append(f"{node.path}#{json_pointer('links', index)}")
    return unprobeable


def _link_targets(graph: CatalogGraph, base: str, *, strict: bool = False) -> list[_LinkTarget]:
    """Every distinct link URL under the publish base, sorted by URL (PORTO-CORE-035, PORTO-CORE-036).

    The first link in path order stands for each URL, so a failure is reported once.
    """
    first: dict[str, _LinkTarget] = {}
    for node in graph.checked(*_LINK_KINDS):
        if node.parse_error is not None:
            continue
        for index, link in indexed_links_of(node):
            href = link.get("href")
            if not isinstance(href, str) or not href:
                continue
            url = _probe_url(graph, node, href, base)
            if url is None:
                continue
            target = _LinkTarget(
                node=node,
                index=index,
                rel=link.get("rel"),
                href=href,
                url=url,
                strict=strict,
                media_type=link.get("type"),
            )
            known = first.setdefault(url, target)
            listed = {media_base_type(t.media_type) for t in (known, *known.others)}
            if media_base_type(target.media_type) not in listed:
                first[url] = replace(known, others=(*known.others, target))
    return [first[url] for url in sorted(first)]


def _header_set(value: str | None) -> set[str]:
    """A comma-separated header value as a lowercased set of tokens."""
    if value is None:
        return set()
    return {token.strip().lower() for token in value.split(",") if token.strip()}


@dataclass(frozen=True)
class _ProbeRedirect:
    """A probe request and the non-https location its response names."""

    probe: str
    url: str
    location: str


def _off_https_finding(
    node: Node,
    *,
    pointer: str,
    subject: str,
    result: _ProbeRedirect,
    severity: Severity = Severity.ERROR,
) -> Finding:
    location = shown_value(result.location)
    return Finding(
        rule_id=LIV_OFF_HTTPS,
        severity=severity,
        message=f"{subject}: {result.probe} {shown_url(result.url)} redirected off https to {location}",
        path=str(node.path),
        object_id=node.id,
        json_pointer=pointer,
        fix_hint="serve the object over https, and redirect only to https URLs",
        expected="https",
        actual=location,
    )


def _unanswered(target: _Target, response: ProbeResponse, probe: str) -> Finding | None:
    """The finding for a response that does not come from the file, or None when it does.

    A redirect nobody follows, a missing file, and a failing server say nothing about range support.
    """
    location = response.off_https()
    if location is not None:
        return _off_https_finding(
            target.node,
            pointer=target.pointer,
            subject=target.subject,
            result=_ProbeRedirect(probe, target.url, location),
            severity=target.severity,
        )
    if response.stopped is not None:
        return _check_reads(target, response.chain())[0]
    # A query can hold a signature, so the message leaves it out.
    url = shown_url(target.url)
    if response.failed is not None:
        detour = f"{target.subject}: {probe} {url} redirects to {response.failed}"
        return target.unreachable(f"{detour}; unreachable")
    answered = f"{target.subject}: {probe} {url} returned {response.status}"
    if response.not_served():
        return Finding(
            rule_id=LIV_NOT_SERVED,
            severity=target.severity,
            message=f"{answered}; the host does not serve this file",
            path=str(target.node.path),
            object_id=target.node.id,
            json_pointer=target.pointer,
            fix_hint="upload the file to the publish host, or correct the href",
            expected="2xx",
            actual=response.status,
        )
    if response.unreachable():
        return target.unreachable(f"{answered}; unreachable")
    return None


def _check_range(rep: _Target, response: ProbeResponse) -> list[Finding]:
    problems: list[str] = []
    if response.status != HTTPStatus.PARTIAL_CONTENT:
        problems.append(f"a ranged GET returned {response.status}, expected 206 Partial Content")
    if (response.header("accept-ranges") or "").lower() != "bytes":
        problems.append("no 'Accept-Ranges: bytes' header")
    if not problems:
        return []
    return [
        rep.server_finding(
            LIV_RANGE,
            message="range requests unsupported: " + "; ".join(problems),
            fix_hint="serve assets from storage that honors the Range header with 206 responses",
            expected=206,
            actual=response.status,
        )
    ]


# The end of the file that a suffix probe asks for.
_SUFFIX_BYTES = 8
# A browser that revalidates its own cache keeps the headers of the cached answer.
_ONLY_A_SCRIPT = ", which a script that sets If-None-Match itself cannot read"
# The last segment of a URL that no publisher serves.
_ABSENT_NAME = "rashid-probe-no-such-file"

_CONTENT_RANGE = re.compile(r"bytes (\d{1,18})-(\d{1,18})/(\d{1,18}|\*)", re.ASCII | re.IGNORECASE)
# A mid-file probe reads this many bytes, fewer near the end of a small file.
_MID_BYTES = 16


def _content_range(response: ProbeResponse) -> tuple[int, int, int | None] | None:
    """First byte, last byte, and file size of a Content-Range; the size is None for ``*``."""
    match = _CONTENT_RANGE.fullmatch((response.header("content-range") or "").strip())
    if match is None:
        return None
    return int(match[1]), int(match[2]), None if match[3] == "*" else int(match[3])


def _file_size(rep: _Target, ranged: ProbeResponse, heads: _HeadCache) -> int:
    """The size of ``rep`` in bytes as the host states it; 0 when it states none."""
    stated = _content_range(ranged)
    if stated is not None and stated[2] is not None:
        return stated[2]
    held = heads.early(rep.url)
    if held is None or not _store.is_success(held.status):
        return 0
    return _store.content_length(held.header("content-length")) or 0


def _wrong_range(response: ProbeResponse, first: int, last: int, size: int | None) -> str | None:
    """Why ``response`` is not the 206 for bytes ``first`` to ``last``; None when it is."""
    if response.status != HTTPStatus.PARTIAL_CONTENT:
        return f"returned {response.status}, expected 206"
    if _content_range(response) not in ((first, last, size), (first, last, None)):
        sent = response.header("content-range")
        total = "*" if size is None else size
        return f"returned Content-Range {sent!r}, expected 'bytes {first}-{last}/{total}'"
    length = response.header("content-length")
    if length is not None and _store.content_length(length) != last - first + 1:
        return f"returned Content-Length {length}, expected {last - first + 1}"
    return None


def _wrong_range_of_new(response: ProbeResponse, first: int, last: int) -> str | None:
    """:func:`_wrong_range` for a file replaced since its size was read, so the range can end early."""
    if response.status != HTTPStatus.PARTIAL_CONTENT:
        return None
    _start, end, size = _content_range(response) or (first, last, None)
    return _wrong_range(response, first, min(last, end if size is None else size - 1), size)


def _encoded(response: ProbeResponse) -> str | None:
    """A Content-Encoding that changes the bytes; ``aws-chunked`` only leaks from an upload."""
    codings = _header_set(response.header("content-encoding")) - {"identity", "aws-chunked"}
    return ", ".join(sorted(codings)) or None


def _mid_answer(
    rep: _Target, ranged: ProbeResponse, answer: ProbeResponse, heads: _HeadCache
) -> list[Finding]:
    """Why the answer from the middle holds no bytes of the file, or why a browser cannot read them."""
    what = "a GET of the middle"
    if answer.no_answer() or answer.access_denied():
        heads.middle[rep.url] = answer
    if answer.access_denied():
        heads.deny(rep, answer, ranged=True)
    unanswered = _unanswered(rep, answer, f"{what} of")
    found = [] if unanswered is None else [unanswered]
    reported = {f.rule_id for f in (*found, *_check_cors(rep, ranged))}
    if LIV_CORS_ORIGIN in reported:
        return found  # the same policy is reported for the first byte, or the redirect is
    if answer.access_denied() or (found and answer.failed is None):
        return [*found, *_check_reads(rep, answer.redirects, what)]
    if found:
        return [*found, *_check_reads(rep, answer.chain(), what)]
    return [f for f in _check_cors(rep, answer, what) if f.rule_id not in reported]


def _is_new(sent: str | None, held: str | None) -> bool:
    """Whether ``sent`` is the ETag of another version: a weak and a strong one can match."""
    return sent is not None and sent.removeprefix("W/") != (held or "").removeprefix("W/")


# The answers to a range that depend on the size of the file.
_SIZED = (HTTPStatus.PARTIAL_CONTENT, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)


def _changed(ranged: ProbeResponse, answer: ProbeResponse) -> bool:
    """Whether the file was replaced between two requests, so that their sizes can differ."""
    etag = ranged.header("etag")
    return etag is not None and _is_new(answer.header("etag"), etag)


def _check_mid_range(
    rep: _Target, ranged: ProbeResponse, prober: Prober, heads: _HeadCache
) -> list[Finding]:
    """A range inside the file gives those bytes, and no range comes back re-encoded.

    Some servers answer the first byte alone correctly.
    """
    problems: list[str] = []
    found: list[Finding] = []
    answers = [ranged]
    size = _file_size(rep, ranged, heads)
    held = heads.early(rep.url)
    length = None if held is None else _store.content_length(held.header("content-length"))
    replaced = held is None or not _store.is_success(held.status) or _changed(ranged, held)
    if not replaced and length not in (None, size):
        problems.append(f"a ranged GET states a file of {size} bytes, and HEAD one of {length}")
    elif ranged.header("content-range") and (wrong := _wrong_range(ranged, 0, 0, size)):
        problems.append(f"bytes=0-0 {wrong}")
    elif size:
        first = size // 2
        last = min(first + _MID_BYTES, size) - 1
        what = f"a range from the middle (bytes={first}-{last})"
        answer = _ask(rep, prober, "GET", {"Range": f"bytes={first}-{last}"}, what)
        if isinstance(answer, Finding):
            heads.unanswered.add(rep.url)
            found.append(answer)
        elif answer is not None:
            _note_http_version(rep, answer, heads)
            found.extend(_mid_answer(rep, ranged, answer, heads))
            if not (answer.no_answer() or answer.access_denied()):
                replaced = answer.status in _SIZED and _changed(ranged, answer)
                wrong = (
                    _wrong_range_of_new(answer, first, last)
                    if replaced
                    else _wrong_range(answer, first, last, size)
                )
                problems += [f"{what} {wrong}"] if wrong else []
                answers.append(answer)
    coding = next(filter(None, map(_encoded, answers)), None)
    if coding is not None:
        problems.append(f"a ranged GET returned Content-Encoding: {coding}")
    if not problems:
        return found
    return [
        *found,
        rep.server_finding(
            LIV_RANGE,
            message="range requests give other bytes than asked for: " + "; ".join(problems),
            fix_hint="serve the stored bytes of each requested range, without compression",
        ),
    ]


def _client_block(answer: ProbeResponse) -> str | None:
    """Why a browser cannot read the answer to one of :func:`_client_requests`."""
    block = _cors_block(answer.chain())
    if block is None:
        return None
    hop, reason = block
    if hop.stopped is not None and _allows_origin(hop):
        return f"fails, because {reason}"
    if hop is not answer:
        return "goes through a redirect that a browser may not read"
    script = _ONLY_A_SCRIPT * (answer.status == HTTPStatus.NOT_MODIFIED)
    return f"has no usable Access-Control-Allow-Origin on its {answer.status} answer{script}"


def _client_requests(url: str, size: int, etag: str | None, *, sized: bool) -> list[_ClientRequest]:
    """What browsers and range readers send next, and the answer each of them needs."""
    first = max(size - _SUFFIX_BYTES, 0)

    def suffix(answer: ProbeResponse) -> str | None:
        coding = _encoded(answer)
        encoded = None if coding is None else f"returned Content-Encoding: {coding}"
        hidden = ", ".join(_unexposed(answer))
        unread = f"hides {hidden} from a browser" if hidden else None
        return encoded or _wrong_range(answer, first, size - 1, size) or unread

    def past_end(answer: ProbeResponse) -> str | None:
        fine = answer.status in (HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, HTTPStatus.OK)
        return None if fine else f"returned {answer.status}, expected 416"

    def status(expected: int) -> Callable[[ProbeResponse], str | None]:
        def judge(answer: ProbeResponse) -> str | None:
            stale = expected == HTTPStatus.NOT_MODIFIED and answer.status != expected
            failed = stale or answer.status >= HTTPStatus.INTERNAL_SERVER_ERROR
            failed = failed or answer.off_https() is not None
            return f"returned {answer.status}, expected {expected}" if failed else None

        return judge

    def length(answer: ProbeResponse) -> str | None:
        stated = _store.content_length(answer.header("content-length"))
        if answer.status in (HTTPStatus.OK, HTTPStatus.PARTIAL_CONTENT) and stated == size:
            return None
        sent = answer.header("content-length")
        return f"returned {answer.status} with Content-Length {sent}, expected {size}"

    absent = redirect_url(url, _ABSENT_NAME) or url
    requests = [
        _ClientRequest(
            f"a suffix range (bytes=-{size - first})", suffix, url, f"bytes=-{size - first}"
        ),
        _ClientRequest("a range past the end of the file", past_end, url, f"bytes={size}-{size}"),
        _ClientRequest("a GET of a file that does not exist", status(404), absent),
    ]
    if sized:  # otherwise the HEAD checks report the plain HEAD
        what = "a HEAD with a Range header"
        requests.append(_ClientRequest(what, length, url, "bytes=0-", method="HEAD"))
    if etag is not None:
        requests.append(
            _ClientRequest("a GET that revalidates its ETag", status(304), url, etag=etag)
        )
    return requests


def _check_client_requests(
    rep: _Target, ranged: ProbeResponse, prober: Prober, heads: _HeadCache
) -> list[Finding]:
    """PTL-LIV-010: one warning for the host with each request it does not answer usefully.

    The spec does not ask for these answers, so no outcome is an error.
    """
    size = _file_size(rep, ranged, heads)
    if not size:
        return []
    held = heads.head(rep.url)
    length = None if held is None else _store.content_length(held.header("content-length"))
    sized = held is not None and _store.is_success(held.status) and length == size
    problems: list[str] = []
    unchecked: list[Finding] = []
    for asked in _client_requests(rep.url, size, ranged.header("etag"), sized=sized):
        answer = _ask(
            replace(rep, url=asked.url), prober, asked.method, asked.headers(), asked.what
        )
        if answer is None:
            return []
        if isinstance(answer, Finding):
            unchecked.append(replace(answer, severity=Severity.WARNING))
            heads.busy.add(href_host(asked.url))
            break  # the host stopped answering, so leave it alone
        if answer.status in _THROTTLED:
            heads.note_busy(rep.url, answer)
            break
        served = _store.is_success(answer.status)
        if served and asked.url == rep.url and _changed(ranged, answer):
            break  # the file was replaced, so its size says nothing now
        if answer.failed is not None:
            problems.append(f"{asked.what} redirects to {answer.failed}")
            break
        reason = " and ".join(filter(None, (asked.judge(answer), _client_block(answer))))
        problems += [f"{asked.what} {reason}"] if reason else []
    if problems:
        found = rep.server_finding(
            LIV_RANGE_CLIENTS,
            message="some requests of browsers and range readers fail: " + "; ".join(problems),
            fix_hint=(
                "answer suffix ranges with 206 and a matching If-None-Match with 304,"
                " and send the CORS headers with every status"
            ),
        )
        unchecked.append(replace(found, severity=Severity.WARNING))
    return unchecked


def _allows_origin(response: ProbeResponse) -> bool:
    """Whether the response lets the origin that asked, if any, read it: ``*`` or that origin."""
    if response.origin is None:
        return True
    allowed = (response.header("access-control-allow-origin") or "").strip()
    return allowed in ("*", response.origin)


def _cors_block(hops: tuple[ProbeResponse, ...]) -> tuple[ProbeResponse, str] | None:
    """The first answer of a chain at which a browser gives up, and why; None when it reads on.

    Fetch runs the CORS check on every response, each redirect included, before it goes further.
    """
    for hop in hops:
        # A redirect can carry a signature in its query, so only the path is named.
        named = shown_url(hop.url or "")
        at = f" from {named}" if named else ""
        allowed = shown_value(hop.header("access-control-allow-origin"))
        if allowed is None and hop.origin is not None:
            return (
                hop,
                f"no Access-Control-Allow-Origin in the answer to a request with an Origin header{at}",
            )
        if not _allows_origin(hop):
            sent = " that a browser sends after a redirect" if hop.origin == "null" else ""
            return hop, (
                f"Access-Control-Allow-Origin '{allowed}'{at} does not permit the requesting"
                f" origin {hop.origin}{sent}"
            )
        if hop.stopped is not None:
            return hop, f"a browser stops at a redirect{at}: {hop.stopped}"
    return None


def _check_reads(rep: _Target, hops: tuple[ProbeResponse, ...], request: str = "") -> list[Finding]:
    """PTL-LIV-003 for the first of ``hops`` that stops a browser from another origin.

    ``request`` names the request in the message when it is not the ranged GET.
    """
    block = _cors_block(hops)
    if block is None:
        return []
    hop, reason = block
    followed = hop.stopped is None or not _allows_origin(hop)
    return [
        rep.server_finding(
            LIV_CORS_ORIGIN,
            message=f"{request}: {reason}" if request else reason,
            fix_hint=(
                "allow every origin to read, e.g. Access-Control-Allow-Origin: *"
                if followed
                else "redirect once, to a plain https URL"
            ),
            expected="*" if followed else None,
            actual=shown_value(hop.header("access-control-allow-origin")),
        )
    ]


def _unexposed(response: ProbeResponse) -> list[str]:
    """The headers that range readers need and the response hides from a script."""
    exposed = _header_set(response.header("access-control-expose-headers"))
    if "*" in exposed:
        return []
    return [name for name in _REQUIRED_EXPOSED if name.lower() not in exposed]


def _check_cors(rep: _Target, response: ProbeResponse, request: str = "") -> list[Finding]:
    blocked = _check_reads(rep, response.chain(), request)
    if blocked:
        # One finding for the root cause: without the read, the exposed headers do not matter.
        return blocked
    missing = _unexposed(response) if rep.partial_read else []
    if not missing:
        return []
    return [
        rep.server_finding(
            LIV_CORS_EXPOSE,
            message=f"{request}: " * bool(request)
            + "Access-Control-Expose-Headers omits "
            + ", ".join(missing),
            fix_hint="expose " + ", ".join(_REQUIRED_EXPOSED) + " to browsers",
        )
    ]


def _ask(
    rep: _Target, prober: Prober, method: str, headers: dict[str, str], what: str
) -> ProbeResponse | Finding | None:
    """One more request for the file of ``rep``, or the warning when no answer came back.

    None for a prober that a caller supplies without a ``request`` method.
    """
    request = getattr(prober, "request", None)
    if request is None:
        return None
    _trace.count("live.extra_probes")
    try:
        answer: ProbeResponse = request(method, rep.url, headers)
    except Exception as exc:  # the host answered before, so its other checks go on
        named = shown_url(rep.url)
        reason = shown_text(str(exc), rep.url)
        return rep.unreachable(f"{what} of {named} failed: {reason}")
    return answer


def _failure(answer: ProbeResponse) -> tuple[object, ...]:
    """What a finding says about an answer that is not the file."""
    return answer.status, answer.failed, answer.stopped, answer.off_https()


def _check_head_cors(rep: _Target, prober: Prober, heads: _HeadCache) -> list[Finding]:
    """The CORS check on a HEAD, which a host can configure apart from GET (PORTO-CORE-086)."""
    answer = _ask(rep, prober, "HEAD", {}, "a cross-origin HEAD")
    if answer is None or isinstance(answer, Finding):
        return [] if answer is None else [answer]
    heads.note_chain(rep.url, answer)
    heads.note_busy(rep.url, answer)
    if _store.is_success(answer.status):
        return _check_reads(rep, answer.chain(), "HEAD")
    # A metadata document has no HEAD check that could report the failure instead.
    held = heads.early(rep.url) if rep.key or rep.partial_read else None
    # Only an equal failure of the plain HEAD stands for this one, when the asset checks report it.
    same = held is not None and _failure(held) == _failure(answer)
    settled = held is not None and (held.no_answer() or held.access_denied())
    reported = same and (rep.partial_read or settled)
    followed = answer.redirects
    if not (answer.failed is None and answer.stopped is None):
        followed = tuple(replace(hop, stopped=None) for hop in answer.chain())
    blocked = _check_reads(rep, followed, "HEAD")
    if reported:
        return blocked
    unanswered = _unanswered(rep, answer, "a cross-origin HEAD of")
    if unanswered is not None and unanswered.rule_id in (LIV_UNAVAILABLE, LIV_OFF_HTTPS):
        return [unanswered, *blocked]
    return _check_reads(rep, answer.chain(), "HEAD") or [
        rep.server_finding(
            LIV_CORS_ORIGIN,
            message=f"HEAD returned {answer.status} to a request with an Origin header, expected 2xx",
            fix_hint="answer a cross-origin HEAD of every file with 2xx",
            expected="2xx",
            actual=answer.status,
        )
    ]


def _check_hop_preflights(rep: _Target, ranged: ProbeResponse, heads: _HeadCache) -> list[Finding]:
    """The first redirect target whose preflight fails: a browser preflights each one again."""
    # Optional, because a prober that a caller supplies may not know about redirects.
    preflight_hop = getattr(heads.prober, "preflight_hop", None)
    if preflight_hop is None:
        return []
    for hop in ranged.chain()[1:]:
        url = hop.url or rep.url
        named = shown_url(url)
        _trace.count("live.preflights")
        try:
            response = preflight_hop(url, hop.origin)
        except Exception as exc:  # the redirect target is down, not the host that redirects
            heads.busy.add(href_host(url))
            reason = shown_text(str(exc), url)
            message = (
                f"{shown_url(rep.url)}: CORS preflight of the redirect target {named}"
                f" failed: {reason}"
            )
            return [rep.unreachable(message)]
        heads.note_busy(url, response)
        heads.note_modern(href_host(url), response)
        findings = _check_preflight(rep, response, f" of the redirect target {named}")
        if findings:
            return findings
    return []


def _check_preflight(rep: _Target, response: ProbeResponse, at: str = "") -> list[Finding]:
    problems: list[str] = []
    if not _store.is_success(response.status):
        problems.append(f"preflight returned {response.status}, expected 2xx")
    if not _allows_origin(response):
        origin = shown_value(response.header("access-control-allow-origin"))
        problems.append(
            "no Access-Control-Allow-Origin"
            if origin is None
            else f"Access-Control-Allow-Origin '{origin}' does not permit the requesting origin"
            f" {response.origin}"
        )
    allowed = _header_set(response.header("access-control-allow-headers"))
    if "*" not in allowed:
        absent = [h for h in _REQUIRED_REQUEST if h.lower() not in allowed]
        if absent:
            problems.append("allowed request headers omit " + ", ".join(absent))
    if not problems:
        return []
    return [
        rep.server_finding(
            LIV_CORS_PREFLIGHT,
            message=f"CORS preflight{at} failed: " + "; ".join(problems),
            fix_hint=(
                "answer the preflight with 2xx, allow every origin, and allow the "
                + ", ".join(_REQUIRED_REQUEST)
                + " request headers in the CORS policy"
            ),
        )
    ]


def _check_head(target: _Target, response: ProbeResponse) -> list[Finding]:
    pointer = json_pointer("assets", target.key) if target.key else target.pointer
    if not _store.is_success(response.status):
        return [
            Finding(
                rule_id=LIV_HEAD_LENGTH,
                severity=target.severity,
                message=f"{target.subject}: HEAD returned {response.status}, expected 2xx",
                path=str(target.node.path),
                object_id=target.node.id,
                json_pointer=pointer,
                fix_hint="answer HEAD requests with 2xx and an accurate Content-Length",
                expected="2xx",
                actual=response.status,
            )
        ]
    length = _store.content_length(response.header("content-length"))
    if length is None:
        return [
            Finding(
                rule_id=LIV_HEAD_LENGTH,
                severity=target.severity,
                message=f"{target.subject}: HEAD returned no usable Content-Length",
                path=str(target.node.path),
                object_id=target.node.id,
                json_pointer=pointer,
                fix_hint="HEAD requests MUST return an accurate Content-Length",
                actual=response.header("content-length"),
            )
        ]
    if target.declared_size is not None and length != target.declared_size:
        return [
            Finding(
                rule_id=LIV_HEAD_LENGTH,
                severity=target.severity,
                message=(
                    f"{target.subject}: HEAD Content-Length {length} does not match "
                    f"the declared file:size {target.declared_size}"
                ),
                path=str(target.node.path),
                object_id=target.node.id,
                json_pointer=pointer,
                fix_hint="regenerate file:size at publish time so it matches the hosted bytes",
                expected=length,
                actual=target.declared_size,
            )
        ]
    return []


@dataclass
class _Denied:
    """The files that one host refused with one status; ``ranged`` when it refused a host probe."""

    targets: dict[str, list[_Target]] = field(default_factory=dict)  # by URL
    ranged: bool = False


def _declared_as(target: _Target) -> str:
    """The asset or link that declares a file, and its roles."""
    return ", ".join([target.subject, *(f"role {role}" for role in target.roles)])


def _denied_findings(host: str, heads: _HeadCache) -> list[Finding]:
    """One warning for each status with which ``host``, or its redirect target, refused files."""
    findings = []
    for (status, by), denied in sorted(heads.denied.get(host, {}).items()):
        targets = list(denied.targets.values())
        shown = [
            f"{shown_url(same_url[0].url)} ({'; '.join(map(_declared_as, same_url[:_SHOWN]))})"
            for same_url in targets[:_SHOWN]
        ]
        more = f", and {len(targets) - _SHOWN} more" if len(targets) > _SHOWN else ""
        skipped = "; the answer to the ranged GET was not checked" if denied.ranged else ""
        behind = "" if by == host else f", to which '{host}' redirects,"
        message = (
            f"host '{by}'{behind} denied access with {status} to {len(targets)} file(s), so some of"
            f" their checks did not run: {', '.join(shown)}{more}{skipped}"
        )
        findings.append(_unavailable(message, str(targets[0][0].node.path)))
    return findings


class _HeadCache:
    """One HEAD per distinct URL, shared by the asset and link checks; a dead host stays dead.

    ``known`` statuses from a crawl answer :meth:`status` only: they lack headers for asset checks.
    """

    def __init__(self, prober: Prober, known: Mapping[str, int] | None = None) -> None:
        self.prober = prober
        self._responses: dict[str, ProbeResponse] = {}
        self.known: dict[str, int] = {
            canonical_url(u): s for u, s in (known or {}).items() if not has_credentials(u)
        }
        self.failed: dict[str, str] = {}  # host -> the first transport error
        self._errors: dict[str, str] = {}  # url -> its prefetch's transport error
        self.ranged: dict[str, ProbeResponse] = {}  # url -> the answer to its ranged GET
        self.middle: dict[str, ProbeResponse] = {}  # url -> a failed answer from its middle
        self.unanswered: set[str] = set()  # URLs of which one request got no answer
        self.compared: set[int] = set()  # ids of the targets whose HEAD length was judged
        self.range_judged: set[str] = set()  # URLs whose ranged GET was judged
        self.cors_judged = False
        self.answered = False  # a GET without a login got an answer about a file
        self.old_hosts: dict[str, Finding] = {}  # host -> its finding for HTTP/1.0
        self.leads: dict[str, set[str]] = {}  # host -> the hosts of the files that led to it
        # The hosts in it that no success speaks for -> whether a redirect does, and not only an error.
        self.unproven: dict[str, bool] = {}
        self.unversioned: set[str] = set()  # hosts with a success whose version is unknown
        self.modern: set[str] = set()  # hosts that answered with HTTP/1.1 or later
        self.correct: list[tuple[_Target, ProbeResponse]] = []  # a file of each host that passed
        self.versioned = False  # an answer stated its HTTP version
        self.busy: set[str] = set()  # hosts that get no more requests than the checks need
        self.links = (0, 0)  # the link targets with a status, and all of them
        self.types = (0, 0)  # the files whose Content-Type was compared, and all with a type
        self.denied: dict[str, dict[tuple[int, str], _Denied]] = {}  # host -> (status, who said it)

    def deny(self, target: _Target, answer: ProbeResponse, *, ranged: bool = False) -> None:
        """Record a file that the host refused to show to a HEAD, or to a ``ranged`` GET."""
        key = (answer.status, href_host(answer.url or target.url))
        denied = self.denied.setdefault(href_host(target.url), {}).setdefault(key, _Denied())
        same_url = denied.targets.setdefault(target.url, [])
        if all(known is not target for known in same_url):
            same_url.append(target)
        denied.ranged = denied.ranged or ranged

    def note_modern(self, host: str, answer: ProbeResponse) -> None:
        """Let another answer outrank an HTTP/1.0 error or redirect, which a proxy can send.

        obstore hides the version of a success and its redirects, so that outranks an error alone.
        """
        if (answer.version or 0) >= _HTTP_1_1:
            self.modern.add(host)
            outranked = host in self.unproven
        elif answer.version is None and _store.is_success(answer.status):
            self.unversioned.add(host)
            outranked = self.unproven.get(host) is False
        else:
            return
        if outranked:
            self.old_hosts.pop(host, None)

    def note_chain(self, url: str, answer: ProbeResponse) -> None:
        """:meth:`note_modern` for each answer of a probe of ``url``."""
        for hop in answer.chain():
            self.note_modern(href_host(hop.url or url), hop)

    def note_busy(self, url: str, answer: ProbeResponse) -> None:
        """Remember the host of ``url``, and the one that answered, when it asks to slow down."""
        if answer.status in _THROTTLED:
            self.busy.update((href_host(url), href_host(answer.url or url)))

    def throttled(self) -> set[str]:
        """The hosts that answered any request of the pass, or the crawl, with one to slow down."""
        for held in (self._responses, self.ranged, self.middle):
            for url, answer in held.items():
                self.note_busy(url, answer)
        crawled = {href_host(url) for url, status in self.known.items() if status in _THROTTLED}
        return self.busy | crawled

    def prefetch(self, host: str, urls: list[str]) -> None:
        """HEAD ``urls``, all on ``host``, in parallel, ahead of the checks that read them.

        The first URL goes alone; batch failures surface in check order, keeping findings stable.
        """
        pending = [
            u for u in dict.fromkeys(urls) if u not in self._responses and u not in self.known
        ]
        if not pending or self.head(pending[0]) is None:
            return
        rest = [url for url in pending[1:] if url not in self._errors]
        if host in self.failed or not rest:
            return
        log.debug("HEAD %d URL(s) on %s in parallel", len(rest), host)
        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            outcomes = _trace.pool_map(pool, self._try_head, rest)
        for url, outcome in zip(rest, outcomes, strict=True):
            if isinstance(outcome, ProbeResponse):
                self._responses[url] = outcome
            else:
                self._errors[url] = outcome

    def _try_head(self, url: str) -> ProbeResponse | str:
        _trace.count("live.heads")
        try:
            answer = self.prober.head(url)
        except Exception as exc:  # kept for head() to report in order
            self.unanswered.add(url)
            return shown_text(str(exc), url)
        self.note_chain(url, answer)
        return answer

    def head(self, url: str) -> ProbeResponse | None:
        response = self._responses.get(url)
        if response is not None:
            _trace.count("live.head_cache_hits")
            return response
        host = href_host(url)
        if host in self.failed:
            return None
        error = self._errors.pop(url, None)
        if error is None:
            outcome = self._try_head(url)
            if isinstance(outcome, ProbeResponse):
                self._responses[url] = outcome
                return outcome
            error = outcome
        self.failed[host] = error
        return None

    def early(self, url: str) -> ProbeResponse | None:
        """The HEAD of ``url`` before its turn: :meth:`head` still reports its failure in order."""
        host = href_host(url)
        if url not in self._responses and url not in self._errors and host not in self.failed:
            outcome = self._try_head(url)
            if isinstance(outcome, ProbeResponse):
                self._responses[url] = outcome
            else:
                self._errors[url] = outcome
        return self._responses.get(url)

    def response(self, url: str) -> ProbeResponse | None:
        """The HEAD response already held for ``url``, without sending one."""
        return self._responses.get(url)

    def status(self, url: str) -> int | None:
        """The status the host answers for ``url``; None once the host failed."""
        known = self.known.get(url)
        if known is not None:
            _trace.count("live.known_statuses")
            return known
        response = self.head(url)
        return None if response is None else response.status


def _unreachable(message: str, node: Node, *, strict: bool) -> Finding:
    found = _unavailable(message, str(node.path))
    return replace(found, severity=Severity.ERROR) if strict else found


def _unavailable(message: str, path: str) -> Finding:
    return Finding(rule_id=LIV_UNAVAILABLE, severity=Severity.WARNING, message=message, path=path)


def _check_heads(
    host: str,
    targets: list[_Target],
    heads: _HeadCache,
    reported: tuple[_Target, Finding, str | None] | None = None,
) -> list[Finding]:
    """HEAD each distinct URL once, but check every target against it.

    A HEAD the file did not answer is reported, unless ``reported`` already says so of that target.
    """
    heads.prefetch(host, [target.url for target in targets])
    findings: list[Finding] = []
    down = False
    for target in targets:
        response = heads.head(target.url)
        if response is None:
            if down:
                continue  # an answer that came before the failure still counts
            down = True
            findings.append(
                target.unreachable(
                    f"HEAD probes against host '{host}' failed: {heads.failed[host]}"
                )
            )
            continue
        unanswered = _unanswered(target, response, "HEAD")
        stopped = unanswered is not None and unanswered.rule_id == LIV_CORS_ORIGIN
        heads.cors_judged = heads.cors_judged or stopped
        if response.access_denied():
            heads.deny(target, response)
        elif unanswered is None:
            if target.partial_read:
                heads.compared.add(id(target))
                findings.extend(_check_head(target, response))
        elif (
            reported is None
            or reported[0] is not target
            or reported[1].rule_id != unanswered.rule_id
            or reported[2] != response.failed
        ):
            findings.append(unanswered)
    return findings


def _unranged(rep: _Target, ranged: ProbeResponse) -> list[Finding]:
    """Why the file did not answer the ranged GET, and the redirect before it that blocks a read."""
    unanswered = _unanswered(rep, ranged, "a ranged GET of")
    if unanswered is None:
        return []
    followed = ranged.redirects if ranged.failed is None else ranged.chain()
    blocked = [] if unanswered.rule_id == LIV_CORS_ORIGIN else _check_reads(rep, followed)
    return [unanswered, *blocked]


def _probe_host(host: str, rep: _Target, prober: Prober, heads: _HeadCache) -> _HostProbe | Finding:
    """The ranged GET of ``rep`` and, for a partial-read file, its preflight; or a host warning.

    A file read whole needs no preflight, and a GET the file did not answer leaves none to judge.
    """
    log.debug("probing host %s: range and CORS via %s", host, shown_url(rep.url))
    _trace.count("live.range_probes")
    try:
        ranged = prober.get_range(rep.url)
    except Exception as exc:  # an unreachable host is reported once
        reason = shown_text(str(exc), rep.url)
        log.debug("host %s failed: %s", host, reason)
        heads.failed.setdefault(host, reason)
        heads.unanswered.add(rep.url)
        message = f"live probes against host '{host}' failed: {reason}"
        return rep.unreachable(message)
    heads.ranged[rep.url] = ranged
    heads.answered = heads.answered or ranged.settled()
    _note_http_version(rep, ranged, heads)
    unanswered = _unranged(rep, ranged)
    heads.cors_judged = heads.cors_judged or any(f.rule_id == LIV_CORS_ORIGIN for f in unanswered)
    preflighted = _preflight(rep, prober) if rep.partial_read and not unanswered else None
    return _HostProbe(ranged, preflighted, unanswered)


def _preflight(rep: _Target, prober: Prober) -> ProbeResponse | Finding:
    """The preflight of ``rep``, or a warning: the host answered its GET, so it is not down."""
    _trace.count("live.preflights")
    try:
        return prober.preflight(rep.url)
    except Exception as exc:  # the answers to the other requests still count
        named = shown_url(rep.url)
        reason = shown_text(str(exc), rep.url)
        return rep.unreachable(f"CORS preflight of {named} failed: {reason}")


def _note_http_version(rep: _Target, ranged: ProbeResponse, heads: _HeadCache) -> None:
    """PTL-LIV-012: keep one finding for each host that answers with HTTP/1.0, whatever it says.

    It is a warning for a host that only a redirect leads to, or that only a redirect speaks for.
    """
    for answer in ranged.chain():
        host = href_host(answer.url or rep.url)
        direct = host == href_host(rep.url)
        heads.versioned = heads.versioned or answer.version is not None
        if answer.version is None or answer.version >= _HTTP_1_1:
            heads.note_modern(host, answer)
            continue
        if not _store.is_success(answer.status):
            redirect = answer.status < HTTPStatus.BAD_REQUEST
            if host in heads.modern or (host in heads.unversioned and not redirect):
                continue  # a proxy can send an error or a redirect for the server
            if host not in heads.old_hosts or host in heads.unproven:
                heads.unproven[host] = redirect or heads.unproven.get(host, False)
        else:
            heads.unproven.pop(host, None)
        heads.leads.setdefault(host, set()).add(href_host(rep.url))
        if host in heads.old_hosts and not direct:
            continue
        found = rep.server_finding(
            LIV_HTTP_VERSION,
            message="it answers with HTTP/1.0"
            if direct
            else f"its redirect leads to '{host}', which answers with HTTP/1.0",
            fix_hint="turn on HTTP/1.1 in the server or the proxy in front of it",
            expected="HTTP/1.1 or later",
            actual="HTTP/1.0",
        )
        sure = direct and not heads.unproven.get(host)
        heads.old_hosts[host] = found if sure else replace(found, severity=Severity.WARNING)


def _check_server(
    rep: _Target, probed: _HostProbe, prober: Prober, heads: _HeadCache
) -> list[Finding]:
    """The host-level range and CORS checks, read off ``rep``'s probes."""
    ranged = probed.ranged
    if ranged.access_denied():
        heads.deny(rep, ranged, ranged=True)
        findings = _check_reads(rep, ranged.redirects)
        heads.cors_judged = heads.cors_judged or bool(findings)
    else:
        heads.range_judged.update([rep.url] if rep.partial_read else [])
        findings = _check_range(rep, ranged) if rep.partial_read else []
        if rep.partial_read and not findings:
            findings = _check_mid_range(rep, ranged, prober, heads)
        heads.cors_judged = True
        cors = _check_cors(rep, ranged)
        if all(finding.rule_id != LIV_CORS_ORIGIN for finding in cors):
            cors.extend(_check_head_cors(rep, prober, heads))
        findings.extend(cors)
    if isinstance(probed.preflighted, Finding):
        findings.append(probed.preflighted)
    elif probed.preflighted is not None:
        heads.cors_judged = True
        heads.note_busy(rep.url, probed.preflighted)
        heads.note_modern(href_host(rep.url), probed.preflighted)
        findings.extend(
            _check_preflight(rep, probed.preflighted) or _check_hop_preflights(rep, ranged, heads)
        )
    if rep.partial_read and not findings and not ranged.access_denied():
        heads.correct.append((rep, ranged))
    return findings


def _check_host(
    host: str, targets: list[_Target], prober: Prober, heads: _HeadCache
) -> list[Finding]:
    """Range and CORS once per host, through one representative asset; then every HEAD.

    A representative that did not answer, or denied access, yields to the next same-kind asset.
    """
    candidates = [t for t in targets if t.partial_read] or targets
    first = candidates[0]
    log.debug("probing host %s: %d target(s)", host, len(targets))
    probed = _probe_host(host, first, prober, heads)
    if isinstance(probed, Finding):
        return [probed]
    reported = None
    if probed.unanswered:
        findings = list(probed.unanswered)
        reported = (first, findings[0], probed.ranged.failed)
    else:
        findings = _check_server(first, probed, prober, heads)
    head_findings = _check_heads(host, targets, heads, reported)
    if not probed.unanswered and not probed.ranged.access_denied():
        return findings + head_findings + _denied_findings(host, heads)
    if host in heads.failed:
        findings.extend(_range_refused(first, probed.ranged, heads))
    else:
        # Without a partial-read stand-in, a file read whole still carries the CORS check.
        tried = {t.url for t in candidates}
        whole = [t for t in targets if t.url not in tried] if first.partial_read else []
        findings.extend(
            _check_stand_ins(first, probed.ranged, (candidates, whole), prober=prober, heads=heads)
        )
    return _distinct(findings) + head_findings + _denied_findings(host, heads)


def _distinct(findings: list[Finding]) -> list[Finding]:
    """The findings, with each preflight fault of a host once."""
    faults: set[str] = set()
    kept: list[Finding] = []
    for finding in findings:
        if finding.rule_id != LIV_CORS_PREFLIGHT or finding.message not in faults:
            kept.append(finding)
            faults.add(finding.message)
    return kept


def _check_stand_ins(
    first: _Target,
    ranged: ProbeResponse,
    pools: tuple[list[_Target], list[_Target]],
    *,
    prober: Prober,
    heads: _HeadCache,
) -> list[Finding]:
    """The host checks through the first asset that answers in place of ``first``, which did not."""
    host = href_host(first.url)
    findings: list[Finding] = []
    skipped = f"every {'partial-read ' if pools[1] else ''}asset on it {_NO_ANSWER}"
    judged = frozenset(heads.range_judged)
    refused = _range_refused(first, ranged, heads)
    # A denial is a finding that says what did not run.
    unchecked = {"CORS", *(["range"] if first.partial_read else [])}
    unchecked = set() if ranged.access_denied() else unchecked
    for rep in chain(*(_stand_ins(heads, pool, first.url) for pool in pools)):
        probed = _probe_host(host, rep, prober, heads)
        if isinstance(probed, Finding):
            return [*findings, *refused, probed]
        refused = refused or _range_refused(rep, probed.ranged, heads)
        if probed.unanswered:
            findings.extend(probed.unanswered)
            skipped = f"the ranged GET of every asset tried {_NO_ANSWER}"
            continue
        findings.extend(_check_server(rep, probed, prober, heads))
        if probed.ranged.access_denied():
            # An image that stands in for a partial-read file says nothing about ranges.
            unchecked -= {"CORS", *(["range"] if rep.partial_read == first.partial_read else [])}
            continue  # it says nothing about the host, so the next file can settle that
        unchecked.discard("CORS")
        if rep.partial_read == first.partial_read:
            if refused:  # this file serves ranges, so the refusals judged nothing
                heads.range_judged = {*judged, rep.url}
            return findings
        break
    if refused:
        findings.extend(refused)
        unchecked.discard("range")
    if unchecked:
        what = " and ".join(sorted(unchecked, reverse=True))
        findings.append(
            _unavailable(
                f"{what} probes against host '{host}' did not run: {skipped}",
                str(first.node.path),
            )
        )
    return findings


def _range_refused(rep: _Target, ranged: ProbeResponse, heads: _HeadCache) -> list[Finding]:
    """PTL-LIV-001 when the host serves ``rep`` to a HEAD but fails its ranged GET with a 5xx."""
    held = heads.response(rep.url)
    served = held is not None and _store.is_success(held.status)
    failed = ranged.status >= HTTPStatus.INTERNAL_SERVER_ERROR
    if not (rep.partial_read and served and failed):
        return []
    heads.range_judged.add(rep.url)
    return _check_range(rep, ranged)


def _stand_ins(heads: _HeadCache, pool: list[_Target], first_url: str) -> Iterator[_Target]:
    """Up to ``_STAND_INS`` targets of ``pool``, one per URL, whose HEAD the file itself answered."""
    tried = {first_url}
    for target in pool:
        held = heads.response(target.url)
        if target.url in tried or held is None or held.no_answer():
            continue
        yield target
        tried.add(target.url)
        if len(tried) > _STAND_INS:
            return


def _check_links(
    host: str, targets: list[_LinkTarget], heads: _HeadCache, probed: set[str]
) -> list[Finding]:
    """HEAD every distinct link URL on the publish host; any non-2xx is an error.

    Every metadata file MUST allow HEAD (PORTO-CORE-086), so a 405 is reported, not retried as GET.
    """
    down = host in heads.failed  # reported already; an answer that came before still counts
    heads.prefetch(host, [target.url for target in targets])
    findings: list[Finding] = []
    answered = 0
    for target in targets:
        status = heads.status(target.url)
        if status is None:
            if down:
                continue
            down = True
            findings.append(
                _unreachable(
                    f"HEAD probes for link targets on host '{host}' failed: {heads.failed[host]}",
                    target.node,
                    strict=target.strict,
                )
            )
            continue
        answered += 1
        held = heads.response(target.url)
        crawled = target.url in heads.known
        refused = held is not None and held.outcome() in ("other", "denied")
        if crawled and _store.is_success(status) and held is not None and refused:
            status, crawled = held.status, False  # a HEAD must work as well as a GET
        if _store.is_success(status):
            continue
        subject = f"link rel:{shown_value(target.rel)!r} href '{shown_url(target.href)}'"
        if held is not None and held.failed is not None and not crawled:
            if target.url not in probed:
                message = f"{subject}: HEAD redirects to {held.failed}; unreachable"
                findings.append(_unreachable(message, target.node, strict=target.strict))
            continue
        location = None if held is None or crawled else held.off_https()
        # A crawl's own answer can differ from the asset HEAD, which alone was reported.
        missing = ProbeResponse(status, {}).not_served()
        reported = missing and any(a.not_served() for a in _answers(target.url, heads))
        if target.url in probed and (reported or location is not None):
            continue  # the asset or pmtiles target HEAD already reported it
        if location is not None:
            findings.append(
                _off_https_finding(
                    target.node,
                    pointer=json_pointer("links", target.index, "href"),
                    subject=subject,
                    result=_ProbeRedirect("HEAD", target.url, location),
                )
            )
            continue
        findings.append(
            Finding(
                rule_id=LIV_LINK_TARGET,
                severity=Severity.ERROR,
                message=(
                    f"{subject}: {'GET' if crawled else 'HEAD'} {shown_url(target.url)} returned"
                    f" {status}, expected 2xx"
                ),
                path=str(target.node.path),
                object_id=target.node.id,
                json_pointer=json_pointer("links", target.index, "href"),
                fix_hint="upload the document to the publish host and let everybody GET and HEAD it, or correct the href",
                expected="2xx",
                actual=status,
            )
        )
    heads.links = (answered, len(targets))
    return findings


def _check_served_types(
    targets: Sequence[_Target | _LinkTarget], heads: _HeadCache
) -> list[Finding]:
    """PTL-LIV-011: one warning for each host and declared type that it serves as another type.

    Reads the HEADs already sent, so a file that the crawl fetched is not compared.
    """
    wrong: dict[tuple[str, str], dict[str, tuple[Node, str]]] = {}
    named = {
        (t.url, media_base_type(t.media_type)): t.node
        for t in targets
        if names_a_format(t.media_type)
    }
    compared = 0
    for (url, declared), node in named.items():
        held = heads.response(url)
        served = (held.header("content-type") or "") if held is not None else ""
        if held is None or not media_base_type(served) or not _store.is_success(held.status):
            continue
        compared += 1
        if not serves_declared_type(declared, served):
            wrong.setdefault((href_host(url), declared), {})[url] = (node, served)
    heads.types = (compared, len(named))
    findings = []
    for (host, declared), files in sorted(wrong.items()):
        names = [shown_url(url) for url in islice(files, _SHOWN)]
        more = f", and {len(files) - _SHOWN} more" if len(files) > _SHOWN else ""
        sent = ", ".join(
            sorted({repr(shown_value(media_base_type(served))) for _node, served in files.values()})
        )
        first, _served = next(iter(files.values()))
        findings.append(
            Finding(
                rule_id=LIV_MEDIA_TYPE,
                severity=Severity.WARNING,
                message=(
                    f"host '{host}' serves {len(files)} file(s) declared as '{declared}' with the"
                    f" Content-Type {sent}: {', '.join(names)}{more}"
                ),
                path=str(first.path),
                object_id=first.id,
                fix_hint=f"set the Content-Type of these files to {declared} on the host",
                expected=declared,
            )
        )
    return findings


def _external_links(graph: CatalogGraph, base: str) -> dict[str, list[_LinkTarget]]:
    """Links of ``_EXTERNAL_RELS`` to other https hosts by URL, one for each rel, in URL order."""
    found: dict[str, dict[object, _LinkTarget]] = {}
    for node in graph.checked(*_LINK_KINDS):
        if node.parse_error is not None:
            continue
        for index, link in indexed_links_of(node):
            rel, href = link.get("rel"), link.get("href")
            if rel not in _EXTERNAL_RELS or not isinstance(href, str):
                continue
            located = f"https:{href}" if href.startswith("//") else href
            url = live_host_href("", located, None)  # None for a URL that no request can carry
            if url is None or href_host(url) == href_host(base):
                continue
            url = canonical_url(iri_to_uri(url))
            target = _LinkTarget(node=node, index=index, rel=rel, href=href, url=url)
            found.setdefault(url, {}).setdefault(rel, target)
    return {url: list(found[url].values()) for url in sorted(found)}


def _external_outcomes(urls: list[str], prober: Prober) -> dict[str, str]:
    """The outcome of each of ``urls``, all on one host, which is left alone once it fails.

    A 404 to a HEAD counts only when a GET gives it too: some servers do not answer a HEAD.
    """
    request = getattr(prober, "request_external", None)
    outcomes: dict[str, str] = {}
    if request is None:
        return outcomes
    for url in urls:
        _trace.count("live.external_heads")
        try:
            answer: ProbeResponse = request("HEAD", url, {})
            if answer.not_served():
                answer = request("GET", url, {"Range": "bytes=0-0"})
        except _store.PrivateAddressError:
            log.debug("external link not followed: %s is on a private network", href_host(url))
            continue
        except Exception as exc:  # somebody else's host, so this is no finding
            log.debug("external link failed: %s", shown_text(str(exc), url))
            outcomes[url] = "unreachable"
            break
        outcomes[url] = answer.outcome()
        if answer.status in _THROTTLED:
            break
    return outcomes


def _check_external_links(
    graph: CatalogGraph, base: str, heads: _HeadCache
) -> tuple[list[Finding], list[LinkCoverage]]:
    """An info for each link to another host whose page is gone, and counts for all the others.

    No such host has to meet the hosting requirements (PORTO-CORE-073).
    """
    links = _external_links(graph, base)
    by_host: dict[str, list[str]] = {}
    for url in islice(links, _MAX_EXTERNAL_LINKS):
        if href_host(url) not in heads.busy:
            by_host.setdefault(href_host(url), []).append(url)
    outcomes: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=_EXTERNAL_WORKERS) as pool:
        for found in _trace.pool_map(
            pool, lambda urls: _external_outcomes(urls, heads.prober), by_host.values()
        ):
            outcomes.update(found)
    findings: list[Finding] = []
    groups: dict[tuple[str, str], LinkCoverage] = {}
    for url, target in ((u, t) for u, targets in links.items() for t in targets):
        key = (str(target.rel), href_host(url))
        group = groups.setdefault(key, LinkCoverage(*key))
        outcome = outcomes.get(url, "not_checked")
        setattr(group, outcome, getattr(group, outcome) + 1)
        if outcome == "absent":
            findings.append(
                Finding(
                    rule_id=LIV_LINK_TARGET,
                    severity=Severity.INFO,
                    message=(
                        f"link rel:{shown_value(target.rel)!r} href '{shown_url(target.href)}':"
                        " the other host has no such page"
                    ),
                    path=str(target.node.path),
                    object_id=target.node.id,
                    json_pointer=json_pointer("links", target.index, "href"),
                    fix_hint="link to the page's current address, or remove the link",
                )
            )
    return findings, [groups[key] for key in sorted(groups)]


def _store_directories(graph: CatalogGraph) -> Iterator[PurePosixPath]:
    """The directory of each Zarr store that an asset names."""
    for node in graph.iter("collection", "item"):
        for _pointer, _key, asset in assets_of(node):
            others = asset.get("alternate")
            for place in (asset, *(others.values() if isinstance(others, dict) else ())):
                href = place.get("href") if isinstance(place, dict) else None
                path = graph.path_of(node, href) if isinstance(href, str) and href else None
                if path is not None and is_zarr_store_asset(asset):
                    yield path


def _asked_guide_links(
    graph: CatalogGraph, base: str, probed: set[str]
) -> dict[str, dict[str, GuideLink]]:
    """The URLs to ask for each guide; the asset and link checks report the ``probed`` ones."""
    declared = answered = declared_paths(graph)
    directories = set()
    if graph.selected is not None:
        # No check asks for a file of another collection, but a host need not answer for a directory.
        answered = declared_paths(graph, graph.checked(*_LINK_KINDS))
        directories = {up for path in declared.paths for up in path.parents}
        directories |= {*declared.patterns, *_store_directories(graph)}
    asked: dict[str, dict[str, GuideLink]] = {}
    for link in guide_links(graph, graph.checked("catalog", "collection")):
        url = _probe_url(graph, link.node, link.href, base)
        path = graph.local_path(link.node, link.href)
        if url is None or path is None or is_declared(path, answered):
            continue  # The metadata pass reports a link that leaves the catalog.
        if is_declared(path, declared) and (
            path not in declared.paths or path in directories or names_directory(link.href)
        ):
            continue
        url = url.split("#")[0]
        if url not in probed:
            asked.setdefault(str(link.guide), {}).setdefault(url, link)
    return asked


def _check_guide_links(
    graph: CatalogGraph, publish: _Publish, heads: _HeadCache, probed: set[str]
) -> list[Finding]:
    """HEAD the relative links of README.md and AGENTS.md that a crawl leaves unread (PTL-FIL-006)."""
    base = publish.base if graph.base_url is not None and graph.asks_guides else None
    if base is None or (host := href_host(base)) in heads.failed:
        return []
    guides = _asked_guide_links(graph, base, probed)
    heads.prefetch(host, [url for links in guides.values() for url in links])
    findings: list[Finding] = []
    first: tuple[GuideLink, str] | None = None  # Of the links that gave no clear answer.
    unknown = 0
    for links in guides.values():
        broken: list[GuideLink] = []
        for url, link in links.items():
            status = heads.status(url)
            answer = heads.response(url) or (ProbeResponse(status, {}) if status else None)
            if answer is None or answer.unreachable():
                unknown += 1
                first = first or (link, _no_answer(url, answer, heads.failed.get(host)))
                continue
            # data.source.coop answers 400 for each key that ends in a slash.
            refused = status == HTTPStatus.BAD_REQUEST and shown_url(url).endswith("/")
            if refused or answer.not_served():
                broken.append(link)
        if broken:
            message, data = broken_links(broken, "no file on the host")
            findings.append(
                Finding(
                    rule_id=GUIDE_LINK_ID,
                    severity=Severity.WARNING,
                    message=message,
                    path=str(broken[0].node.path),
                    object_id=broken[0].node.id,
                    fix_hint="correct each link, or upload its target",
                    data=data,
                )
            )
    if first is not None:
        link, reason = first
        more = f"; {unknown - 1} more without an answer" if unknown > 1 else ""
        message = f"guide link '{shown_url(link.href)}' in {link.guide}: {reason}{more}"
        findings.append(_unreachable(message, link.node, strict=publish.strict))
    return findings


def _no_answer(url: str, answer: ProbeResponse | None, error: str | None) -> str:
    """Why a HEAD says nothing about the file."""
    if answer is None:
        return f"HEAD {shown_url(url)} failed: {error}"
    if answer.failed is not None:
        return f"HEAD {shown_url(url)} redirects to {answer.failed}; unreachable"
    return f"HEAD {shown_url(url)} returned {answer.status}; unreachable"


def _check_metadata_host(
    host: str, targets: list[_LinkTarget], prober: Prober, heads: _HeadCache
) -> list[Finding]:
    """CORS on a publish host with no asset, via its first link target that answers (PORTO-CORE-086)."""
    if host in heads.failed:
        return []
    served = (t for t in targets if _store.is_success(heads.status(t.url) or 0))
    findings: list[Finding] = []
    for link in islice(served, 1 + _STAND_INS):
        rep = _Target(
            node=link.node,
            key="",
            url=link.url,
            declared_size=None,
            partial_read=False,
            strict=link.strict,
            pointer=json_pointer("links", link.index, "href"),
            subject=f"link rel:{shown_value(link.rel)!r} href '{shown_url(link.href)}'",
        )
        probed = _probe_host(host, rep, prober, heads)
        if isinstance(probed, Finding):
            return [*findings, probed, *_denied_findings(host, heads)]
        findings.extend(probed.unanswered or _check_server(rep, probed, prober, heads))
        if not probed.unanswered and not probed.ranged.access_denied():
            return findings + _denied_findings(host, heads)
    denied = _denied_findings(host, heads)
    if findings and not denied:
        skipped = f"the GET of every document tried {_NO_ANSWER}"
        message = f"CORS probes against host '{host}' did not run: {skipped}"
        findings.append(_unavailable(message, findings[0].path))
    return _distinct(findings) + denied


def _store_url(
    graph: CatalogGraph, node: Node, asset: dict[str, Any], base: str | None
) -> str | None:
    """The https URL of a Zarr store, whichever host serves it.

    Absolute https as declared, another scheme via its https alternate (PORTO-CORE-087), or relative under the base.
    """
    href = str(asset["href"])
    if is_absolute_href(href):
        url = href if is_https_href(href) else https_alternate(asset)
        named = url is not None and href_host(url).partition(":")[0] and not has_credentials(url)
        return canonical_url(url) if url is not None and named else None
    return _probe_url(graph, node, href, base)


def _zarr_stores(graph: CatalogGraph, base: str | None) -> list[tuple[Node, str, str]]:
    """Every Zarr store asset's (node, key, ``zarr.json`` URL), one per distinct store, any host.

    The profile exempts only ``source`` assets, so a store with no role is still probed.
    """
    seen: set[str] = set()
    stores: list[tuple[Node, str, str]] = []
    for node, key, asset in _assets_with_hrefs(graph):
        if not is_zarr_store_asset(asset) or is_source_asset(asset):
            continue
        url = _store_url(graph, node, asset, base)
        if url is None:
            continue
        metadata = store_member_href(url, "zarr.json")
        if metadata in seen:
            continue
        seen.add(metadata)
        stores.append((node, key, metadata))
    return stores


def _zarr_unjudged(node: Node, key: str, detail: str) -> Finding:
    """A store whose cross-origin policy the probe did not settle.

    Reported as a Zarr finding, not ``PTL-LIV-000``, so the incubating severity cap applies.
    """
    return Finding(
        rule_id=ZAR_CORS,
        severity=Severity.INFO,
        message=f"asset '{key}': {detail}",
        path=str(node.path),
        object_id=node.id,
        json_pointer=json_pointer("assets", key, "href"),
    )


def _note_store_version(
    store: tuple[Node, str, str], response: ProbeResponse, heads: _HeadCache, base: str | None
) -> None:
    """PTL-LIV-012 for a store that the publisher hosts, or that it can host without a base."""
    node, key, url = store
    if base is not None and href_host(url) != href_host(base):
        return
    rep = _Target(
        node=node,
        key=key,
        url=url,
        declared_size=None,
        partial_read=False,
        pointer=json_pointer("assets", key, "href"),
        subject=f"asset '{key}'",
        owned=base is not None,
    )
    _note_http_version(rep, response, heads)


def _dead_store(node: Node, detail: str, *, strict: bool) -> list[Finding]:
    """The error of ``--live-strict`` for a store whose metadata gets no answer."""
    return [_unreachable(f"{detail}; unreachable", node, strict=True)] if strict else []


def _check_zarr_cors(
    stores: list[tuple[Node, str, str]],
    heads: _HeadCache,
    base: str | None,
    strict_host: str | None,
) -> list[Finding]:
    """PTL-ZAR-003: each Zarr store's host permits a cross-origin metadata read.

    At most ``_MAX_ZARR_PROBES`` go out per run. On ``strict_host``, one that gets no answer is an error.
    """
    findings: list[Finding] = []
    failed: dict[str, Exception] = {}
    # The stores of the publish host come first, so the limit drops upstream ones.
    stores = sorted(stores, key=lambda s: base is not None and href_host(s[2]) != href_host(base))
    for node, key, url in stores[:_MAX_ZARR_PROBES]:
        host = href_host(url)
        if host in failed:
            continue  # the host is dead; it was reported at its first store
        named = shown_url(url)
        _trace.count("live.zarr_probes")
        try:
            response = heads.prober.get_range(url)
            heads.answered = heads.answered or response.settled()
        except Exception as exc:  # an unreachable host is reported once
            failed[host] = exc
            heads.busy.add(host)
            detail = f"the Zarr metadata {named} did not answer"
            findings.extend(_dead_store(node, detail, strict=host == strict_host))
            findings.append(
                _zarr_unjudged(
                    node, key, f"the Zarr CORS probe of {named} failed: {shown_text(str(exc), url)}"
                )
            )
            continue
        _note_store_version((node, key, url), response, heads, base)
        heads.note_busy(url, response)
        answered = (
            f"returned {response.status}"
            if response.failed is None
            else f"redirects to {response.failed}"
        )
        strict = host == strict_host and response.unreachable()
        detail = f"the Zarr metadata {named} {answered}"
        findings.extend(_dead_store(node, detail, strict=strict))
        block = _cors_block(response.redirects if response.failed is None else response.chain())
        if block is None and response.failed is not None:
            detail = (
                f"the Zarr CORS probe of {named} redirects to {response.failed},"
                " so the store's cross-origin policy was not checked"
            )
            findings.append(_zarr_unjudged(node, key, detail))
            continue
        unread = response.status >= HTTPStatus.BAD_REQUEST or response.off_https() is not None
        if block is None and unread:
            findings.append(
                _zarr_unjudged(
                    node,
                    key,
                    f"the Zarr CORS probe of {named} returned {response.status},"
                    " so the store's cross-origin policy was not checked",
                )
            )
            continue
        heads.cors_judged = True
        block = block or _cors_block((response,))
        if block is None:
            continue
        findings.append(
            Finding(
                rule_id=ZAR_CORS,
                severity=Severity.WARNING,
                message=(f"asset '{key}': a browser cannot read the store at {named}: {block[1]}"),
                path=str(node.path),
                object_id=node.id,
                json_pointer=json_pointer("assets", key, "href"),
                fix_hint="enable a read-permitting CORS policy on the store's bucket",
            )
        )
    if len(stores) > _MAX_ZARR_PROBES:
        node, key, _url = stores[_MAX_ZARR_PROBES]
        findings.append(
            _zarr_unjudged(
                node,
                key,
                f"the catalog declares {len(stores)} Zarr stores and the pass probes"
                f" at most {_MAX_ZARR_PROBES}; the limit left out {len(stores) - _MAX_ZARR_PROBES}"
                " store(s), this one first",
            )
        )
    return findings


# Their schemas reject a ``self`` link, so a root that declares one cannot have it.
_NO_SELF_LINK_PROFILES = frozenset({"v0.1.0", "v0.1.1", "v0.1.2"})


def _encoded_url(url: str) -> str:
    """``url`` with its path percent-encoded, or as it is when it has no UTF-8 form."""
    try:
        encoded = wire_url("", url)
    except UnicodeEncodeError:
        return url
    return re.sub(r"%[0-9a-fA-F]{2}", lambda escape: escape[0].upper(), encoded)


def _check_self_base(graph: CatalogGraph, base: str) -> list[Finding]:
    """The root has an absolute ``self`` link that names the base the caller named (PORTO-CORE-081).

    The two compare as URLs, so host case, a default port, or a ``./`` segment does not differ.
    """
    root = graph.root
    if root is None:
        return []
    hosted = [
        (i, containment_href(link["href"]))
        for i, link in indexed_links_of(root)
        if link.get("rel") == "self"
        and isinstance(link.get("href"), str)
        and (url := split_href(link["href"])) is not None
        and url.scheme
        and url.hostname
        and location_key(link["href"]) is not None
    ]
    published = _encoded_url(base)
    if not hosted:
        if _NO_SELF_LINK_PROFILES & {profile_version(u) for u in declared_schema_uris(root)}:
            return []
        return [
            Finding(
                rule_id=LIV_SELF_BASE,
                severity=Severity.WARNING,
                message=(
                    "root catalog has no absolute self link, but it is published under"
                    f" {shown_url(base)}"
                ),
                path=str(root.path),
                object_id=root.id,
                json_pointer=json_pointer("links"),
                fix_hint=f"set the root self link to {published}{root.path.name}",
            )
        ]
    # A link to any file of a directory, or to the directory itself, names that directory.
    places = {
        location_key(_encoded_url(url))
        for _, href in hosted
        for url in (href, href.rpartition("/")[0])
    }
    if location_key(published) in places:
        return []
    name = root.path.name
    claims = ((i, href.removesuffix(name)) for i, href in hosted if href.endswith(f"/{name}"))
    index, claimed = next(claims, hosted[0])
    return [
        Finding(
            rule_id=LIV_SELF_BASE,
            severity=Severity.WARNING,
            message=(
                f"root self link places the catalog under {shown_url(claimed)} but it is"
                f" published under {shown_url(base)}"
                + "; the link has a user name or a password"
                * has_credentials(claimed)
            ),
            path=str(root.path),
            object_id=root.id,
            json_pointer=json_pointer("links", index, "href"),
            fix_hint=(
                f"set the root self link to {published}{root.path.name}, or publish"
                " the catalog at the location the self link names"
            ),
            expected=shown_url(base),
            actual=shown_url(claimed),
        )
    ]


def _unprobeable_note(graph: CatalogGraph, base: str | None) -> list[Finding]:
    """One ``PTL-LIV-000`` note that lists the assets no probe can reach."""
    unprobeable = _unprobeable_assets(graph, base)
    if not unprobeable:
        return []
    shown = ", ".join(unprobeable[:_SHOWN])
    more = f", and {len(unprobeable) - _SHOWN} more" if len(unprobeable) > _SHOWN else ""
    return [
        Finding(
            rule_id=LIV_UNAVAILABLE,
            severity=Severity.INFO,
            message=(
                f"{len(unprobeable)} asset(s) or link(s) not probed: the href has a user name or password, or uses a"
                f" scheme other than https and the asset has no https alternate on a probed host:"
                f" {shown}{more}"
            ),
            path=".",
            fix_hint=(
                "remove the user name and the password from an https href, and give any other"
                " asset the https URL on the publish host in its alternate field"
            ),
        )
    ]


# Without a publish base, every probed host may be upstream (PORTO-CORE-073).
_NO_BASE_NOTE = Finding(
    rule_id=LIV_UNAVAILABLE,
    severity=Severity.INFO,
    message=(
        "hosting findings are warnings: without a publish base, the live pass"
        " cannot tell the catalog's own hosts from upstream copies (PORTO-CORE-073)"
    ),
    path=".",
    fix_hint=(
        "pass --live-base-url with the URL the catalog is published under,"
        " or give the root catalog an absolute self link"
    ),
)


_NO_BASE_STRICT = Finding(
    rule_id=LIV_UNAVAILABLE,
    severity=Severity.WARNING,
    message=(
        "--live-strict has no effect: without a publish base, the live pass cannot tell"
        " the catalog's own hosts from upstream copies"
    ),
    path=".",
    fix_hint=_NO_BASE_NOTE.fix_hint,
)


def _answers(url: str, heads: _HeadCache) -> list[ProbeResponse]:
    """What the host answered about the file itself: to its HEAD and to its ranged GETs."""
    held = (heads.response(url), heads.ranged.get(url), heads.middle.get(url))
    return [answer for answer in held if answer is not None]


def _outcome(url: str, heads: _HeadCache) -> str:
    """The :class:`LiveCoverage` field for a probed URL; a failed request outweighs a served file."""
    answers = _answers(url, heads)
    outcomes = [answer.outcome() for answer in answers]
    if url in heads.unanswered or not answers:  # or the host failed before this URL had its turn
        outcomes.append("unreachable")
    return max(outcomes, key=("served", "other", "unreachable", "denied", "absent").index)


def _count_assets(
    graph: CatalogGraph,
    by_host: dict[str, list[_Target]],
    heads: _HeadCache,
    coverage: LiveCoverage,
) -> None:
    """Add each declared asset to one field of ``coverage``, whichever of them share a URL."""
    readable = (node for node in graph.checked(*_LIVE_KINDS) if node.parse_error is None)
    coverage.not_probed += sum(len(assets_of(node)) for node in readable)
    for target in chain.from_iterable(by_host.values()):
        if not target.is_asset:
            continue
        coverage.not_probed -= 1
        outcome = _outcome(target.url, heads)
        setattr(coverage, outcome, getattr(coverage, outcome) + 1)
        held = heads.response(target.url)
        if id(target) in heads.compared and held is not None and _store.is_success(held.status):
            length = _store.content_length(held.header("content-length"))
            coverage.size_checked += target.declared_size is not None and length is not None
        coverage.range_checked += target.partial_read and target.url in heads.range_judged


def validate_live(  # noqa: PLR0913 - one argument for each setting of the live pass
    graph: CatalogGraph,
    prober: Prober | None = None,
    *,
    base_url: str | None = None,
    known_statuses: Mapping[str, int] | None = None,
    coverage: LiveCoverage | None = None,
    strict: bool = False,
) -> list[Finding]:
    """Probe the hosts behind the catalog's assets, and the publish host behind its links.

    ``strict`` makes a publish host that does not answer an error; ``coverage`` gets the counts.
    """
    if prober is None:
        prober = _DefaultProber()
    base, named = resolve_live_base(base_url, graph.base_url, graph.published_base())
    by_host = _targets_by_host(graph, base, strict=strict)
    heads = _HeadCache(prober, known_statuses)
    findings = _probe_all(graph, by_host, heads, _Publish(base, named, strict))
    external: list[LinkCoverage] = []
    if base is not None:
        gone, external = _check_external_links(graph, base, heads)
        findings.extend(gone)
    if coverage is not None:
        vars(coverage).update(vars(LiveCoverage()))  # the counts of an earlier run go
        coverage.external_links.extend(external)
        _count_assets(graph, by_host, heads, coverage)
        coverage.base_url = base
        coverage.checked_at = datetime.now(UTC).isoformat(timespec="seconds")
        coverage.checks.update(_checks_run(coverage, by_host, heads))
    return findings


def _extent(checked: int, eligible: int) -> str | None:
    """How much of what a check applies to it covered."""
    if not checked:
        return None
    return "run" if checked >= eligible else "sampled"


def _checks_run(
    coverage: LiveCoverage, by_host: dict[str, list[_Target]], heads: _HeadCache
) -> dict[str, str]:
    """Each hosting check that judged at least one file: on every such file, or on a sample."""
    targets = list(chain.from_iterable(by_host.values()))
    settled = heads.answered or any(heads.denied.values())
    settled = settled or any(a.settled() for t in targets for a in _answers(t.url, heads))
    assets = [_answers(t.url, heads) for t in targets if t.is_asset]
    anonymous = sum(any(a.settled() for a in answers) for answers in assets)
    sized = sum(t.is_asset and t.partial_read and t.declared_size is not None for t in targets)
    skipped = sum(group.not_checked for group in coverage.external_links)
    outcomes = ("served", "absent", "denied", "unreachable", "other")
    external = sum(getattr(g, name) for g in coverage.external_links for name in outcomes)
    status = {
        "anonymous_access": _extent(anonymous, len(assets)) or ("sampled" if settled else None),
        "content_type": _extent(*heads.types),
        "range": "sampled" if heads.range_judged else None,
        "cors": "sampled" if heads.cors_judged else None,
        "http_version": "sampled" if heads.versioned else None,
        "size": _extent(coverage.size_checked, sized),
        "links": _extent(*heads.links),
        "external_links": _extent(external, external + skipped),
    }
    return {name: value for name, value in status.items() if value is not None}


def _check_hosts(by_host: dict[str, list[_Target]], heads: _HeadCache) -> list[Finding]:
    """The checks of every asset host, which leave only hosts without a finding in ``correct``."""
    findings: list[Finding] = []
    for host in sorted(by_host):
        passed = len(heads.correct)
        found = _check_host(host, by_host[host], heads.prober, heads)
        if found:
            del heads.correct[passed:]
        findings.extend(found)
    return findings


def _check_correct_hosts(heads: _HeadCache) -> list[Finding]:
    """The requests of range readers, for each host that passed the required checks."""
    findings: list[Finding] = []
    stopped = heads.throttled()
    outdated = set(chain.from_iterable(heads.leads[host] for host in heads.old_hosts))
    for rep, ranged in heads.correct:
        hosts = {href_host(rep.url), *(href_host(a.url or rep.url) for a in ranged.chain())}
        if not hosts & {*heads.failed, *outdated, *stopped, *heads.busy}:
            findings.extend(_check_client_requests(rep, ranged, heads.prober, heads))
    return findings


def _probe_all(
    graph: CatalogGraph,
    by_host: dict[str, list[_Target]],
    heads: _HeadCache,
    publish: _Publish,
) -> list[Finding]:
    """Every check of the live pass, in report order."""
    base, named, strict = publish
    stores = _zarr_stores(graph, base)
    strict_host = href_host(base) if strict and base is not None else None
    findings = _unprobeable_note(graph, base)
    if strict and base is None:
        findings.append(_NO_BASE_STRICT)
    if not by_host and not stores:
        hint = (
            "asset probes skipped: no probeable asset hrefs"
            if base is not None
            else (
                "live pass skipped: no absolute https asset hrefs to probe"
                " (pass base_url, or give the root catalog an absolute self link,"
                " to probe relative hrefs)"
            )
        )
        findings.append(_unavailable(hint, "."))
        if base is None:
            return findings
    findings.extend(_check_hosts(by_host, heads))
    unread = _check_zarr_cors(stores, heads, base, strict_host)
    hosting = (*findings, *heads.old_hosts.values())
    if base is None and any(
        f.severity is Severity.WARNING and f.rule_id != LIV_UNAVAILABLE for f in hosting
    ):
        findings.append(_NO_BASE_NOTE)
    findings.extend(unread)
    targets: list[_Target | _LinkTarget] = list(chain.from_iterable(by_host.values()))
    if base is not None:
        base_host = href_host(base)
        links = _link_targets(graph, base, strict=strict)
        probed = {target.url for targets in by_host.values() for target in targets}
        findings.extend(_check_links(base_host, links, heads, probed))
        if base_host not in by_host:
            findings.extend(_check_metadata_host(base_host, links, heads.prober, heads))
        findings.extend(_check_guide_links(graph, publish, heads, probed | {t.url for t in links}))
        if named:
            findings.extend(_check_self_base(graph, base))
        targets.extend(chain(links, *(link.others for link in links)))
    else:
        targets.extend(_pmtiles_types(graph))
    findings.extend(_check_served_types(targets, heads))
    findings.extend(heads.old_hosts.values())  # one for each host, whichever probe found it
    findings.extend(_check_correct_hosts(heads))  # last: a host that throttles is then left alone
    return findings
