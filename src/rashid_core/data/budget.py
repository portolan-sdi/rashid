"""The download budget: which remote files the data pass reads in full, chosen before it reads any.

Range reads, such as of a footer, a column, or a file signature, do not count.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from pathlib import PurePosixPath
from typing import Any

from rashid_core import _store, _trace
from rashid_core._href import store_member_href
from rashid_core._media import is_zarr_store_asset
from rashid_core._multihash import decode_multihash
from rashid_core._stac import (
    asset_refers_to_self,
    assets_of,
    is_source_asset,
    read_target,
    roles_of,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.digests import WANT_DIGEST, server_digests
from rashid_core.data.reader import AssetReader, Locator, can_limit, plan_of
from rashid_core.data.storage import (
    check_bytes,
    check_head,
    declared_size,
    expected_format,
    has_checksum,
    reads_whole,
    unknown_hash,
    unread,
    verify_stated_digest,
    verify_stated_size,
)
from rashid_core.ids import DAT_CHECKSUM, DAT_SIZE
from rashid_core.model import Severity
from rashid_core.report import AssetIntegrity, IntegrityCoverage

# HEADs sent at once for the assets that declare no size.
_WORKERS = 32

# A presigned URL can refuse a header that its signature does not cover.
_UNSIGNED = {HTTPStatus.BAD_REQUEST, HTTPStatus.FORBIDDEN}

# One asset: the path of its object, and its key.
_Asset = tuple[PurePosixPath, str]


@dataclass(frozen=True)
class Checked:
    """Whether the declared size and checksum of an asset are right, None where not known, and how."""

    method: str  # one that rashid_core.report.AssetIntegrity names
    size: bool | None = None
    digest: bool | None = None
    deferred: bool = False  # whether the budget left the checksum unread


@dataclass
class DownloadPlan:
    """What each remote asset may download. Only the thread of its object changes an entry."""

    budget: int
    can_limit: bool = True  # whether the reader can stop a read at a byte limit
    hosted: bool = False  # whether a relative href leads to a host
    grants: dict[_Asset, int] = field(default_factory=dict)  # for the checksum and the size
    rasters: dict[_Asset, int] = field(default_factory=dict)  # for the pixels of --deep-raster
    metadata: dict[PurePosixPath, int] = field(default_factory=dict)  # for zarr.json documents
    heads: dict[_Asset, dict[str, str]] = field(default_factory=dict)  # headers, empty for none
    withheld: set[_Asset] = field(default_factory=set)  # assets with a read past the budget
    unsized: set[_Asset] = field(default_factory=set)  # assets whose full read has no known size
    larger: set[_Asset] = field(default_factory=set)  # assets with more bytes than were reserved
    checked: dict[_Asset, Checked] = field(default_factory=dict)  # assets with a result
    cut: set[PurePosixPath] = field(default_factory=set)  # objects with a zarr.json past it

    def head(self, asset: _Asset, url: str) -> dict[str, str]:
        """The headers that the host states for an asset, asked for once."""
        if asset not in self.heads:
            self.heads[asset] = _head(url)
        return self.heads[asset]

    def allows(self, granted: dict[_Asset, int], asset: _Asset, url: str) -> int | None:
        """The bytes that ``asset`` may read, or None when it got none or its host states more."""
        limit = granted.get(asset)
        if limit is None:
            return None
        length = _length(self.head(asset, url))
        if length is None or length <= limit:
            return limit
        self.larger.add(asset)
        return None

    def allows_pixels(self, node: Node, key: str, located: Locator) -> bool:
        """Whether ``--deep-raster`` may read the raster. GDAL has no limit, so its size must be known."""
        if not located.is_remote:
            return True
        asset = (node.path, key)
        allowed = self.allows(self.rasters, asset, located.source) is not None
        sized = _length(self.head(asset, located.source)) is not None
        if allowed and sized:
            return True
        self.withheld.add(asset)
        if allowed:
            self.unsized.add(asset)
        return False

    def metadata_limit(self, node: Node, url: str) -> int:
        """What is left for a ``zarr.json`` of ``node``; raises ``TooLargeError`` when it is longer."""
        limit = self.metadata.get(node.path, 0)
        length = _length(_head(url)) if limit else None
        if not limit or (length is not None and length > limit):
            raise _store.TooLargeError(url, limit, length)
        return limit


@dataclass(frozen=True)
class _Want:
    """One remote asset, its URL, and the full reads that its checks ask for."""

    asset: _Asset
    url: str
    claim: int | None  # its file:size
    whole: bool
    pixels: bool


def _head(url: str) -> dict[str, str]:
    """The headers of a HEAD that asks for a digest, or none for a host that does not answer."""
    for extra in (WANT_DIGEST, {}):
        try:
            return _store.head(url, extra)
        except (OSError, ValueError) as exc:  # the read of the asset reports it
            if getattr(exc, "status", None) not in _UNSIGNED:
                break
    return {}


def _length(headers: dict[str, str]) -> int | None:
    """The size of the file, or None when the length is that of a compressed answer."""
    compressed = _store.is_compressed(headers.get("content-encoding", ""))
    return None if compressed else _store.content_length(headers.get("content-length"))


def locate(reader: AssetReader, node: Node, href: str) -> Locator | None:
    """The remote location of ``href``, or None for a local file and for one that no reader finds."""
    try:
        located = reader.locate(node, href)
    except Exception:  # the asset's own checks report it
        return None
    return located if located is not None and located.is_remote else None


def _wants(
    nodes: Sequence[Node], graph: CatalogGraph, reader: AssetReader, *, deep_raster: bool
) -> Iterator[_Want | Node]:
    """Each remote asset that a check reads in full, and the object of each remote Zarr store."""
    for node in sorted(nodes, key=lambda node: str(node.path)):
        for _pointer, key, asset in sorted(assets_of(node), key=lambda entry: entry[1]):
            declared = asset.get("href")
            href = read_target(asset) or declared
            if (
                not isinstance(href, str)
                or not href
                or asset_refers_to_self(node, str(declared), graph)
            ):
                continue
            source = is_source_asset(asset)
            if is_zarr_store_asset(asset) and not source:
                if locate(reader, node, store_member_href(href, "zarr.json")) is not None:
                    yield node
                continue
            located = locate(reader, node, href)
            media_type = asset.get("type")
            raster = isinstance(media_type, str) and expected_format(media_type) == "tiff"
            want = (reads_whole(asset), deep_raster and raster and not source)
            if located is not None and any(want):
                size = declared_size(asset)
                claim = size if size is not None and size >= 0 else None
                yield _Want((node.path, key), located.source, claim, *want)


def make_plan(
    budget: int,
    nodes: Sequence[Node],
    graph: CatalogGraph,
    *,
    reader: AssetReader,
    deep_raster: bool,
) -> DownloadPlan:
    """Grant full reads in path order, each at its file:size, or at the length its host states.

    A read that does not fit is skipped. The Zarr stores share what is left, as no size is declared.
    """
    plan = DownloadPlan(budget, can_limit(reader), graph.base_url is not None)
    found = list(_wants(nodes, graph, reader, deep_raster=deep_raster)) if plan.can_limit else []
    wants = [want for want in found if isinstance(want, _Want)]
    unsized = [want for want in wants if want.claim is None]
    pool = ThreadPoolExecutor(_WORKERS, thread_name_prefix="data-sizes")
    try:
        asked = [(want.asset, _trace.submit(pool, _head, want.url)) for want in unsized]
        plan.heads.update((asset, head.result()) for asset, head in asked)
    finally:  # on an interrupt, the queued requests are dropped
        pool.shutdown(wait=False, cancel_futures=True)
    left = budget
    for want in wants:
        cost = _length(plan.heads.get(want.asset, {})) if want.claim is None else want.claim
        if cost is None:
            plan.unsized.add(want.asset)
        for wanted, granted in (
            (want.whole, plan.grants),
            (want.pixels, plan.rasters),
        ):
            if wanted and cost is not None and cost <= left:
                granted[want.asset] = cost
                left -= cost
    stores = [node.path for node in found if isinstance(node, Node)]
    for path in stores:
        plan.metadata[path] = plan.metadata.get(path, 0) + left // len(stores)
    return plan


def check_within_budget(
    key: str, *, asset: dict[str, Any], expected: str | None, node: Node, reader: AssetReader
) -> list[DataDefect]:
    """:func:`check_bytes`, which reads a remote asset in full only when the plan allows it."""
    plan = plan_of(reader)
    whole = partial(check_bytes, key, asset=asset, expected=expected, node=node, reader=reader)
    if plan is None:
        return whole()[0]
    name = (node.path, key)
    found = locate(reader, node, read_target(asset) or asset["href"])
    limit = None if found is None else plan.allows(plan.grants, name, found.source)
    stopped: _store.TooLargeError | None = None
    if found is None or limit is not None:
        try:
            defects, read = whole(limit=limit)
            if read:
                plan.checked[name] = _read_result(asset, defects)
            return defects
        except _store.TooLargeError as exc:  # the host stated no length, or a shorter one
            stopped = exc
            plan.larger.add(name)
            plan.rasters.pop(name, None)  # its size was wrong, and GDAL has no limit
    if found is None:  # a reader with bytes from https, and no location for them
        plan.withheld.add(name)
        plan.unsized.add(name)
        plan.checked[name] = Checked("none", deferred=has_checksum(asset))
        return []
    return _check_in_part(plan, name, asset, expected, url=found.source, stopped=stopped)


@dataclass
class _Start:
    """What one range read of the signature says about an asset."""

    defects: list[DataDefect] = field(default_factory=list)
    size: int | None = None
    reached: bool = False  # whether the host has the file, as far as rashid knows
    whole: bool = False  # whether the format takes a full read, as the host ignores ranges
    unsure: bool = False  # whether the answer was compressed, or gave no size of the file


def _read_start(
    plan: DownloadPlan, name: _Asset, expected: str | None, *, url: str, reached: bool
) -> _Start:
    try:
        length = _length(plan.heads.get(name, {}))
        defects, size = check_head(name[1], expected, url, length=length)
        return _Start(defects, size, reached=True, unsure=size is None)
    except OSError as exc:
        empty = getattr(exc, "status", None) == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE
        if empty and _length(plan.head(name, url)) == 0:
            return _Start(size=0, reached=True)
        if empty or isinstance(exc, _store.RangeIgnoredError):
            return _Start(reached=True, whole=expected is not None)
        return _Start([unread(name[1], url, exc)], reached=reached)


def _check_in_part(  # noqa: PLR0913 - what to check, and what the full read found before it stopped
    plan: DownloadPlan,
    name: _Asset,
    asset: dict[str, Any],
    expected: str | None,
    *,
    url: str,
    stopped: _store.TooLargeError | None,
) -> list[DataDefect]:
    """The checks that need no full read: headers, and one range read of the signature."""
    declared = declared_size(asset)
    headers = plan.head(name, url) if reads_whole(asset) else {}
    start = _Start(reached=bool(headers) or stopped is not None)
    stated = _length(headers)
    past = size = None  # the bytes that a GET gave, and the size that it stated
    if stopped is not None:
        past, size = (None, None) if stopped.unsure else (stopped.limit, stopped.size)
        headers = (
            {} if stopped.unsure or stated is not None else headers
        )  # the GET refuted the HEAD
        stated = None
    digest = verify_stated_digest(name[1], asset, server_digests(headers))
    if expected is not None or (
        reads_whole(asset) and (declared not in {None, stated} or not start.reached)
    ):
        start = _read_start(plan, name, expected, url=url, reached=start.reached)
        digest = None if start.unsure else digest  # the GET gave other bytes than the HEAD states
    if start.size is not None and start.size > plan.rasters.get(name, start.size):
        plan.larger.add(name)
        plan.rasters.pop(name)
    if stated is None:
        larger = start.size is not None and (past is None or start.size > past)
        size = start.size if larger else size
    elif start.size == stated or (start.size is None and declared in {None, stated}):
        size = stated
    else:
        digest = None  # no GET confirms the length of the HEAD, and some hosts state a wrong one
    unsized = declared is not None and size is None and (past is None or past < declared)
    deferred = start.reached and digest is None and has_checksum(asset)
    if deferred or start.whole or (start.reached and unsized):
        plan.withheld.add(name)
    if not reads_whole(asset) and _length(plan.heads.get(name, {})) is None:
        plan.unsized.add(name)
    sized = verify_stated_size(name[1], asset, size, past=past)
    size_ok = None if unsized or declared is None else not sized
    method = "none" if size_ok is None else "headers" if size is not None else "partial_read"
    if digest is not None and size_ok is not False:
        method = "server_digest"
    plan.checked[name] = Checked(
        method, size_ok, None if digest is None else not digest, deferred=deferred
    )
    return [*unknown_hash(name[1], asset), *(digest or ()), *sized, *start.defects]


def _read_result(asset: dict[str, Any], defects: list[DataDefect]) -> Checked:
    """What a read of every byte found."""
    wrong = {defect.rule_id for defect in defects if defect.severity is Severity.ERROR}
    return Checked(
        "full_read",
        None if declared_size(asset) is None else DAT_SIZE not in wrong,
        DAT_CHECKSUM not in wrong if has_checksum(asset) else None,
    )


def reset_integrity(integrity: IntegrityCoverage | None, budget: int | None) -> None:
    """Drop the results of an earlier run, which this one can end without replacing."""
    if integrity is not None:
        integrity.assets.clear()
        integrity.download_budget = budget or 0


def fill_integrity(
    integrity: IntegrityCoverage | None,
    nodes: Sequence[Node],
    graph: CatalogGraph,
    plan: DownloadPlan | None,
) -> None:
    """Give ``integrity`` one result for each asset that is a file of its own, in catalog order."""
    if integrity is None or plan is None:
        return
    for node in nodes:
        for _pointer, key, asset in assets_of(node):
            href = asset.get("href")
            if is_zarr_store_asset(asset) or (
                isinstance(href, str) and asset_refers_to_self(node, href, graph)
            ):
                continue
            name = (node.path, key)
            result = plan.checked.get(name, Checked("none"))
            integrity.assets.append(
                AssetIntegrity(
                    path=str(node.path),
                    asset=key,
                    status=_status(result),
                    method=result.method,
                    roles=tuple(sorted({role.strip() for role in roles_of(asset)} - {""})),
                    size_declared=declared_size(asset) is not None,
                    size_verified=result.size is True,
                    checksum_declared=decode_multihash(asset.get("file:checksum")) is not None,
                    checksum_verified=result.digest is True,
                )
            )


def _status(result: Checked) -> str:
    """One word for the asset. Only a digest of the bytes can verify it, never a size alone."""
    if result.size is False:
        return "size_mismatch"
    if result.digest is not None:
        return "verified" if result.digest else "digest_mismatch"
    return "deferred" if result.deferred else "digest_unavailable"
