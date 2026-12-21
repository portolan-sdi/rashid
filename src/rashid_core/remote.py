"""Crawl a published catalog over https into a local tree that every pass reads unchanged.

The crawl sees only linked objects; sidecars come by convention so a wrong link cannot hide a file.
"""

from __future__ import annotations

import logging
import posixpath
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from rashid_core import _href, _json, _store, _trace
from rashid_core._href import containment_href, crawl_mirror_path, crawl_prefix
from rashid_core.catalog import ROOT_CATALOG

log = logging.getLogger(__name__)

#: Documents fetched before the crawl stops enqueuing. Past this a catalog is
#: large enough that a full remote check wants a local sync anyway, and the
#: runner says the tree was cut short rather than pretending it was whole.
DEFAULT_MAX_DOCUMENTS = 10_000

#: Concurrent fetches per level of the tree. obstore releases the GIL during a
#: request and reuses one connection pool per host, so the threads overlap the
#: network waits rather than queue on them.
_WORKERS = 32

#: Largest document body the fetcher reads. A STAC document is kilobytes; a
#: link that lands on something far larger is not a document, and reading it
#: whole would let one href fill the disk the temporary tree sits on.
MAX_BODY_BYTES = 32 * 1024 * 1024

# Files fetched beside every catalog and collection, whether linked or not.
_SIDECARS = ("AGENTS.md", "README.md")

# Links the crawl descends. ``alternate`` only when it declares JSON: the same
# rel also names HTML renderings of the object.
_DESCEND_RELS = frozenset({"child", "item"})


class FetchError(Exception):
    """A request that produced no HTTP status at all: DNS, TLS, timeout."""


@dataclass(frozen=True)
class Fetched:
    """What one GET returned: the status and, for a 2xx, the body."""

    status: int
    body: bytes = b""

    @property
    def ok(self) -> bool:
        return _store.is_success(self.status)


class Fetcher(Protocol):
    """GET one https URL. Raises :class:`FetchError` when no status came back."""

    def get(self, url: str) -> Fetched: ...


class _StoreFetcher:
    """The default fetcher: obstore, https only, redirects to https only."""

    def get(self, url: str) -> Fetched:
        try:
            body = _store.get(url, max_bytes=MAX_BODY_BYTES)
        except _store.StoreError as exc:
            if exc.status is not None:
                return Fetched(status=exc.status)
            raise FetchError(str(exc)) from exc
        return Fetched(status=200, body=body)


@dataclass
class Crawl:
    """What a crawl found: every URL asked, and how the tree was assembled.

    A fetch that raised is in ``errors``, not ``statuses``; ``capped`` means the limit stopped it.
    """

    base: str
    statuses: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    documents: int = 0
    capped: bool = False


def crawl(
    base: str,
    dest: Path,
    fetcher: Fetcher | None = None,
    *,
    max_documents: int = DEFAULT_MAX_DOCUMENTS,
) -> Crawl:
    """Fetch the tree under ``base`` into ``dest``, following links from the root.

    Files land at their href spelling, requested percent-encoded; a non-2xx document is not written.
    """
    if fetcher is None:
        fetcher = _StoreFetcher()
    result = Crawl(base=base)
    root = ROOT_CATALOG.name
    queue = _CrawlQueue(max_documents=max_documents)
    level = [root]
    depth = 0
    while level:
        log.debug("crawl depth %d: fetching %d document(s) under %s", depth, len(level), base)
        with ThreadPoolExecutor(max_workers=_WORKERS) as pool:
            outcomes = _trace.pool_map(
                pool, lambda rel: _fetch_one(fetcher, _href.wire_url(base, rel)), level
            )
        depth += 1
        next_level: list[str] = []
        for rel, outcome in zip(level, outcomes, strict=True):
            url = _href.wire_url(base, rel)
            if isinstance(outcome, str):
                result.errors[url] = outcome
                if rel == root:
                    raise FetchError(outcome)
                continue
            result.statuses[url] = outcome.status
            if not outcome.ok:
                continue
            path = containment_href(rel)
            written = _write(dest, path, outcome.body)
            if written is not None:
                result.errors[url] = written
                continue
            if not path.endswith(".json"):
                continue
            result.documents += 1
            _trace.count("crawl.documents")
            follows = _follow_paths(base, path, outcome.body)
            queue.enqueue(follows, next_level, result)
        level = next_level
    return result


@dataclass
class _CrawlQueue:
    """Track unique paths and the JSON document budget across crawl levels."""

    max_documents: int
    seen: set[str] = field(default_factory=lambda: {ROOT_CATALOG.name})
    queued_documents: int = 1  # root already queued

    def enqueue(self, follows: list[str], next_level: list[str], result: Crawl) -> None:
        for follow in follows:
            # The first URL for a document supplies its request suffix;
            # aliases must not consume the budget for distinct descendants.
            identity = containment_href(follow)
            if identity in self.seen:
                continue
            self.seen.add(identity)
            if containment_href(follow).endswith(".json"):
                if self.queued_documents >= self.max_documents:
                    result.capped = True
                    continue
                self.queued_documents += 1
            next_level.append(follow)


def _fetch_one(fetcher: Fetcher, url: str) -> Fetched | str:
    try:
        return fetcher.get(url)
    except FetchError as exc:
        return str(exc)


def _write(dest: Path, rel: str, body: bytes) -> str | None:
    """Write ``body`` at ``dest / rel``; the reason when it could not be written.

    Security: the containment check is a deliberate second guard; OS refusals return, not raise.
    """
    path = crawl_mirror_path(rel)
    if path is None:
        return "unsafe document path or encoded '/' separator cannot be mirrored"
    root = dest.resolve()
    target = root.joinpath(*path.split("/"))
    try:
        target.relative_to(root)
    except ValueError:  # pragma: no cover - guarded upstream
        return "path is not below the temporary tree"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and not target.is_file():
            return "a directory already occupies the path"
        target.write_bytes(body)
    except OSError as exc:
        return f"cannot write the document to the temporary tree: {exc.strerror or exc}"
    return None


def _follow_paths(base: str, rel: str, body: bytes) -> list[str]:
    """The paths a fetched document leads to: sidecars, then the links to descend.

    Only STAC objects lead anywhere; catalogs and collections add ``AGENTS.md`` and ``README.md``.
    """
    try:
        data = _json.loads(body)
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    stac_type = data.get("type")
    if stac_type not in ("Catalog", "Collection", "Feature"):
        return []
    directory = posixpath.dirname(rel)
    paths: list[str] = []
    if stac_type in ("Catalog", "Collection"):
        paths.extend(posixpath.join(directory, name) for name in _SIDECARS)
    raw = data.get("links")
    for link in raw if isinstance(raw, list) else []:
        if not isinstance(link, dict):
            continue
        rel_type = link.get("rel")
        if rel_type not in _DESCEND_RELS and not (
            rel_type == "alternate" and link.get("type") == "application/json"
        ):
            continue
        href = link.get("href")
        if not isinstance(href, str) or not href:
            continue
        path = crawl_prefix(base, directory, href)
        # Only a JSON document is followed and written. A child or item link
        # to anything else is not a STAC object; the live pass still HEADs it.
        if path is not None and containment_href(path).endswith(".json"):
            paths.append(path)
    return paths


__all__ = [
    "DEFAULT_MAX_DOCUMENTS",
    "MAX_BODY_BYTES",
    "Crawl",
    "FetchError",
    "Fetched",
    "Fetcher",
    "crawl",
]
