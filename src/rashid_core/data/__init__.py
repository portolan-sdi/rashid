"""Data pass: check that asset bytes match the checksum, size, format, and extent declared.

It runs by default (CLI ``--no-data`` skips it); ``reader_factory`` chooses which bytes it reads.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from typing import TypeVar

from rashid_core import _trace
from rashid_core._href import bucket_glob
from rashid_core._stac import assets_of, read_target
from rashid_core.catalog import CatalogGraph, Kind, Node
from rashid_core.data import checks
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import BUCKET_PROBE, AssetReader, FilesystemHttpReader, Locator
from rashid_core.data.storage import REFRESH_HINT
from rashid_core.ids import DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity, json_pointer

_T = TypeVar("_T")
_R = TypeVar("_R")

# Assets are declared on collections and items; catalogs have none.
_DATA_KINDS: tuple[Kind, ...] = ("collection", "item")

#: Objects with a remote asset checked at once. obstore and GDAL release the GIL while they wait,
#: so the threads overlap first-byte waits; checks.py turns off GDAL's GIL-holding sidecar probes.
_REMOTE_WORKERS = 32

#: Objects with only local assets checked at once. Footer parsing holds the GIL: the large ``data``
#: scenario took 36 ms on 4 threads, 43 ms on 8, and 60 ms on 32.
_LOCAL_WORKERS = 4
# Partition files of one object that a full scan reads at once.
_SPREAD = 8
# Unread assets one finding names before it counts the rest.
_SHOWN = 10


# A validator inspects one object's assets, given a reader for their bytes, and
# returns the mismatches it found; an empty list means every asset matched.
Validator = Callable[[Node, AssetReader], list[DataDefect]]

# A reader is built per run, from the graph whose tree it resolves hrefs
# against; both readers' constructors are therefore factories themselves.
ReaderFactory = Callable[[CatalogGraph], AssetReader]


def default_validator(graph: CatalogGraph | None = None, *, full_scan: bool = False) -> Validator:
    """Build the byte-verifying validator, importing the geospatial deps lazily.

    ``graph`` lets ``PTL-DAT-016`` read the collection's items; without it that check is skipped.
    """
    from rashid_core.data.formats import checks

    return partial(checks.check_node, graph=graph, full_scan=full_scan)


@contextmanager
def no_grid_downloads() -> Iterator[None]:
    """Keep PROJ from fetching datum grids, which ``PROJ_NETWORK=ON`` allows."""
    try:
        from rashid_core.data.formats import spatial
    except ImportError:  # no geospatial stack, so no PROJ
        yield
        return
    with spatial.no_grid_downloads():
        yield


def validate_data(
    graph: CatalogGraph,
    validator: Validator | None = None,
    *,
    reader_factory: ReaderFactory | None = None,
    full_scan: bool = False,
) -> list[Finding]:
    """Verify every asset's bytes against its declared metadata, as ``PTL-DAT-*`` findings.

    Objects run on threads; findings keep catalog order. Validator and reader must be thread-safe.
    """
    unavailable: list[Finding] = []
    reader = (reader_factory or FilesystemHttpReader)(graph)
    nodes = [node for node in graph.checked(*_DATA_KINDS) if node.parse_error is None]
    if validator is None:
        try:
            validator = default_validator(graph, full_scan=full_scan)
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
    remote = ThreadPoolExecutor(_REMOTE_WORKERS, thread_name_prefix="data-remote")
    local = ThreadPoolExecutor(_LOCAL_WORKERS, thread_name_prefix="data-local")
    shared = _EndableReader(reader, ended, remote)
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
                return findings
            findings.extend(_to_findings(node, defects, hosted=graph.base_url is not None))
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

    GDAL's own ``/vsicurl`` reads bypass it. A full scan, the long one, asks between blocks.
    """

    def __init__(
        self, reader: AssetReader, ended: threading.Event, pool: Executor | None = None
    ) -> None:
        self._reader = reader
        self._ended = ended
        self._pool = pool

    def check_ended(self) -> None:
        if self._ended.is_set():
            raise _PassEnded("the data pass ended before this object finished")

    def spread(self, call: Callable[[_T], _R], items: list[_T]) -> Iterator[_R]:
        """``map(call, items)``, with a few calls at once on the pool.

        The caller can be on the pool too, so it runs each call that no thread has taken.
        """
        waiting: deque[tuple[_T, Future[_R]]] = deque()

        def finish() -> _R:
            item, future = waiting.popleft()
            return call(item) if future.cancel() else future.result()

        for item in items:
            self.check_ended()
            if self._pool is None:
                yield call(item)
                continue
            waiting.append((item, _trace.submit(self._pool, call, item)))
            if len(waiting) == _SPREAD:
                yield finish()
        while waiting:
            yield finish()

    def locate(self, node: Node, href: str) -> Locator | None:
        self.check_ended()
        return self._reader.locate(node, href)

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        self.check_ended()
        stream = self._reader.stream(node, href)
        return None if stream is None else self._chunks(stream)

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


def _unread_note(unread: list[str], why: str) -> list[Finding]:
    """One info that names the first assets in ``unread`` and counts the rest."""
    if not unread:
        return []
    shown = ", ".join(unread[:_SHOWN])
    more = f", and {len(unread) - _SHOWN} more" if len(unread) > _SHOWN else ""
    message = f"{len(unread)} asset(s) not read: {why}: {shown}{more}"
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
