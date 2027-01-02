"""Data pass: check that asset bytes match the checksum, size, format, and extent declared.

It runs by default (CLI ``--no-data`` skips it); ``reader_factory`` chooses which bytes it reads.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import PurePosixPath
from typing import Any

from rashid_core import _store, _trace
from rashid_core._href import bucket_glob, is_absolute_href, is_https_href, shown_url
from rashid_core._media import is_zarr_store_asset
from rashid_core._stac import asset_refers_to_self, assets_of, read_target, roles_of
from rashid_core.catalog import CatalogGraph, Kind, Node
from rashid_core.data import checks
from rashid_core.data._results import DataDefect
from rashid_core.data.budget import DownloadPlan, fill_integrity, locate, make_plan, reset_integrity
from rashid_core.data.reader import (
    BUCKET_PROBE,
    AssetReader,
    FilesystemHttpReader,
    Locator,
    ranges_only,
    stream_limited,
)
from rashid_core.data.storage import REFRESH_HINT
from rashid_core.ids import DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.report import IntegrityCoverage

log = logging.getLogger(__name__)


# Assets are declared on collections and items; catalogs have none.
_DATA_KINDS: tuple[Kind, ...] = ("collection", "item")

#: Objects with a remote asset checked at once. obstore and GDAL release the GIL while they wait,
#: so the threads overlap first-byte waits; checks.py turns off GDAL's GIL-holding sidecar probes.
_REMOTE_WORKERS = 32

#: Objects with only local assets checked at once. Footer parsing holds the GIL: the large ``data``
#: scenario took 36 ms on 4 threads, 43 ms on 8, and 60 ms on 32.
_LOCAL_WORKERS = 4
# Unread assets one finding names before it counts the rest.
_SHOWN = 10


# A validator inspects one object's assets, given a reader for their bytes, and
# returns the mismatches it found; an empty list means every asset matched.
Validator = Callable[[Node, AssetReader], list[DataDefect]]

# A reader is built per run, from the graph whose tree it resolves hrefs
# against; both readers' constructors are therefore factories themselves.
ReaderFactory = Callable[[CatalogGraph], AssetReader]


def default_validator(graph: CatalogGraph | None = None, *, deep_raster: bool = False) -> Validator:
    """Build the byte-verifying validator, importing the geospatial deps lazily.

    ``graph`` lets ``PTL-DAT-016`` read the collection's items; without it that check is skipped.
    """
    from rashid_core.data.formats import checks

    return partial(checks.check_node, graph=graph, deep_raster=deep_raster)


def validate_data(  # noqa: PLR0913 - one keyword for each setting of the pass
    graph: CatalogGraph,
    validator: Validator | None = None,
    *,
    reader_factory: ReaderFactory | None = None,
    deep_raster: bool = False,
    download_budget: int | None = None,
    integrity: IntegrityCoverage | None = None,
) -> list[Finding]:
    """Verify every asset's bytes against its declared metadata, as ``PTL-DAT-*`` findings.

    Objects run on threads; findings keep catalog order. ``download_budget`` limits the bytes of full remote reads, and ``integrity`` gets its result per asset.
    """
    if download_budget is not None and download_budget < 0:
        raise ValueError(f"download_budget must not be negative, got {download_budget}")
    if download_budget is not None and validator is not None:
        raise ValueError("download_budget needs the default validator; yours reads what it wants")
    reset_integrity(integrity, download_budget)
    unavailable: list[Finding] = []
    reader = (reader_factory or FilesystemHttpReader)(graph)
    nodes = [node for node in graph.iter(*_DATA_KINDS) if node.parse_error is None]
    default = validator is None
    if validator is None:
        try:
            validator = default_validator(graph, deep_raster=deep_raster)
        except ImportError:
            validator = partial(checks.check_node, graph=graph)
            unavailable = [
                Finding(
                    rule_id=DAT_UNAVAILABLE,
                    severity=Severity.WARNING,
                    message=(
                        "geospatial checks skipped: the geospatial stack could not be imported "
                        "(needs pyarrow, rasterio, rio-cogeo, pyproj, and shapely; "
                        "install rashid-core[data] or rashid, or pass --no-data / "
                        "ValidationOptions(data=False))"
                    ),
                    path=".",
                )
            ]

    findings = unavailable + _unreachable_note(nodes)
    ended = threading.Event()
    plan = None
    if download_budget is not None:
        plan = make_plan(
            download_budget,
            nodes,
            graph,
            reader=reader,
            deep_raster=deep_raster and not unavailable,
        )
    shared = _EndableReader(reader, ended, plan)
    remote = ThreadPoolExecutor(_REMOTE_WORKERS, thread_name_prefix="data-remote")
    local = ThreadPoolExecutor(_LOCAL_WORKERS, thread_name_prefix="data-local")
    done: list[Node] = []
    try:
        futures = [
            _trace.submit(remote if _reads_remote(node, reader) else local, validator, node, shared)
            for node in nodes
        ]
        for node, future in zip(nodes, futures, strict=True):
            try:
                defects = future.result()
            except Exception as exc:  # any validator failure is systemic
                findings.append(
                    Finding(
                        rule_id=DAT_UNAVAILABLE,
                        severity=Severity.WARNING,
                        message=f"data validation could not run: {exc}",
                        path=".",
                    )
                )
                fill_integrity(integrity, done, graph, plan)
                return findings
            done.append(node)
            findings.extend(_to_findings(node, defects, hosted=graph.base_url is not None))
        if default:  # a caller's validator reads what it wants
            findings.extend(_absent_note(nodes, graph, shared))
        findings.extend(_budget_note(plan))
        fill_integrity(integrity, nodes, graph, plan)
    finally:
        # Normal path: every future is done. On failure or interrupt, cancel unstarted objects and
        # return without waiting; ending the reader stops running threads at their next chunk.
        ended.set()
        for pool in (remote, local):
            pool.shutdown(wait=False, cancel_futures=True)
    return findings


class _PassEnded(BaseException):
    """A worker read after :func:`validate_data` stopped waiting; no per-asset handler catches it."""


class _EndableReader:
    """``reader``, until ``ended`` is set; then every call and chunk raises.

    GDAL's own ``/vsicurl`` reads bypass it. ``--deep-raster``, the long one, asks between blocks.
    """

    def __init__(
        self, reader: AssetReader, ended: threading.Event, plan: DownloadPlan | None = None
    ) -> None:
        self._reader = reader
        self._ended = ended
        self.download_plan = plan
        self.refused: set[tuple[PurePosixPath, str]] = set()  # by node path and href

    def check_ended(self) -> None:
        if self._ended.is_set():
            raise _PassEnded("the data pass ended before this object finished")

    def locate(self, node: Node, href: str) -> Locator | None:
        self.check_ended()
        located = self._reader.locate(node, href)
        limited = self.download_plan is not None and located is not None and located.is_remote
        return ranges_only(located) if limited and located is not None else located

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        self.check_ended()
        remote = None if self.download_plan is None else locate(self._reader, node, href)
        if self.download_plan is not None and remote is not None:
            return self._metadata(self.download_plan, node, href, url=remote.source)
        stream = self._reader.stream(node, href)
        if stream is None:
            self.refused.add((node.path, href))
            return None
        if self.download_plan is not None and self._may_be_remote(node, href):
            getattr(stream, "close", lambda: None)()
            self.download_plan.cut.add(node.path)
            raise _store.TooLargeError(href, 0)  # the reader gives no address to ask for the size
        return self._chunks(stream)

    def _may_be_remote(self, node: Node, href: str) -> bool:
        """Whether an ``href`` that the reader did not place on a host can still lead to one."""
        try:
            if self._reader.locate(node, href) is not None:
                return False
        except Exception:  # a caller's reader: no file is known
            log.debug("%s: no location for %s", node.path, shown_url(href))
        hosted = self.download_plan is not None and self.download_plan.hosted
        return hosted or is_https_href(href)

    def stream_limited(self, node: Node, href: str, limit: int) -> Iterator[bytes] | None:
        self.check_ended()
        stream = stream_limited(self._reader, node, href, limit)
        return None if stream is None else self._chunks(stream)

    def _metadata(self, plan: DownloadPlan, node: Node, href: str, *, url: str) -> Iterator[bytes]:
        """A document of a remote Zarr store, paid from what the budget left for the object."""
        try:
            limit = plan.metadata_limit(node, url)
            for chunk in self.stream_limited(node, href, limit) or ():
                plan.metadata[node.path] -= len(chunk)
                yield chunk
        except _store.TooLargeError:
            plan.cut.add(node.path)
            raise

    def _chunks(self, stream: Iterator[bytes]) -> Iterator[bytes]:
        try:
            for chunk in stream:
                self.check_ended()
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


def _reads_remote(node: Node, reader: AssetReader) -> bool:
    """Whether any asset on ``node``, or its bucket ``partition:glob``, is remote under ``reader``.

    A narrowed reader, or one that fails here, sends the object to the local pool.
    """
    hrefs = [read_target(asset) for _pointer, _key, asset in assets_of(node)]
    glob = node.data.get("partition:glob")
    if isinstance(glob, str) and bucket_glob(glob) is not None:
        hrefs.append(BUCKET_PROBE)  # the listing and the sampled reads are remote
    for href in hrefs:
        if href is not None:
            try:
                located = reader.locate(node, href)
            except Exception:  # the validator reports it
                return False
            if located is not None and located.is_remote:
                return True
    return False


def _unreachable_note(nodes: list[Node]) -> list[Finding]:
    """One ``PTL-DAT-000`` info that lists the assets whose bytes no reader can reach.

    Their hrefs use a non-https scheme such as ``s3`` with no https alternate (PORTO-CORE-087); PTL-AST-002 reports the href itself.
    """
    unreachable = [
        f"{node.path}#{pointer}"
        for node in nodes
        for pointer, _key, asset in assets_of(node)
        if isinstance(asset.get("href"), str) and asset["href"] and read_target(asset) is None
    ]
    why = "the href uses a scheme other than https and the asset has no https alternate"
    return _unread_note(unreachable, why)


def _absent_note(nodes: list[Node], graph: CatalogGraph, reader: _EndableReader) -> list[Finding]:
    """One ``PTL-DAT-000`` info that counts the assets whose local file is absent, by role.

    A catalog kept in git often leaves out its data files, so an absent file is not an error.
    """
    if graph.base_url is not None:
        return []  # the host has the files; the live pass reports one that it does not serve
    files = FilesystemHttpReader(graph)
    absent: list[str] = []
    roles: Counter[str] = Counter()
    for node in nodes:
        for pointer, _key, asset in assets_of(node):
            if _is_refused(node, asset, graph, reader, files):
                absent.append(f"{node.path}#{pointer}")
                roles.update({role.strip() for role in roles_of(asset)} - {""} or {"no role"})
    counted = ", ".join(f"{role}: {count}" for role, count in sorted(roles.items()))
    return _unread_note(
        absent, f"the href names no file in the catalog directory (by role, {counted})"
    )


def _budget_note(plan: DownloadPlan | None) -> list[Finding]:
    """A ``PTL-DAT-000`` info for each reason why an asset was not read in full."""
    if plan is None:
        return []
    budget = f"the download budget of {plan.budget} bytes"
    over, larger, unsized = (
        f"a full read would pass {budget}",
        f"the file is larger than its file:size, or than the length in its HEAD, and {budget}"
        " reserves no more",
        f"no size is known for a full read, which {budget} needs",
    )
    names: dict[str, list[str]] = {over: [], larger: [], unsized: []}
    for name in sorted(plan.withheld, key=lambda asset: (str(asset[0]), asset[1])):
        why = unsized if name in plan.unsized else larger if name in plan.larger else over
        if not plan.can_limit:
            why = "the reader has no stream_limited method to keep to the download budget"
        names.setdefault(why, []).append(f"{name[0]}#{json_pointer('assets', name[1])}")
    return [
        finding
        for why, found in names.items()
        for finding in _unread_note(found, why, verb="not fully checked")
    ]


def _is_refused(
    node: Node,
    asset: dict[str, Any],
    graph: CatalogGraph,
    reader: _EndableReader,
    files: FilesystemHttpReader,
) -> bool:
    """Whether a relative href, except a store's, names no file and ``reader`` gave no bytes."""
    href = asset.get("href")
    if not isinstance(href, str) or not href.strip() or is_absolute_href(href):
        return False
    if is_zarr_store_asset(asset) or asset_refers_to_self(node, href, graph):
        return False
    try:
        return (node.path, href) in reader.refused and not (
            reader.locate(node, href) or files.locate(node, href)
        )
    except Exception:  # the asset's own checks report it
        return False


def _unread_note(unread: list[str], why: str, *, verb: str = "not read") -> list[Finding]:
    """One info that names the first assets in ``unread`` and counts the rest."""
    if not unread:
        return []
    shown = ", ".join(unread[:_SHOWN])
    more = f", and {len(unread) - _SHOWN} more" if len(unread) > _SHOWN else ""
    message = f"{len(unread)} asset(s) {verb}: {why}: {shown}{more}"
    return [Finding(rule_id=DAT_UNAVAILABLE, severity=Severity.INFO, message=message, path=".")]


def _to_findings(node: Node, defects: list[DataDefect], *, hosted: bool = False) -> list[Finding]:
    """``defects`` as findings. The refresh hint needs the catalog on disk."""
    findings: list[Finding] = []
    for defect in defects:
        pointer = defect.json_pointer
        if pointer is None:
            pointer = json_pointer("assets", defect.asset_key)
            if defect.field is not None:
                pointer = json_pointer(defect.field, prefix=pointer)
        findings.append(
            Finding(
                rule_id=defect.rule_id,
                severity=defect.severity,
                message=defect.message,
                path=str(node.path),
                object_id=node.id,
                json_pointer=pointer,
                expected=defect.expected,
                actual=defect.actual,
                fix_hint=None if hosted and defect.fix_hint == REFRESH_HINT else defect.fix_hint,
            )
        )
    return findings
