"""Data pass: check that asset bytes match the checksum, size, format, and extent declared.

It runs by default (CLI ``--no-data`` skips it); ``reader_factory`` chooses which bytes it reads.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from rashid_core import _trace
from rashid_core._href import bucket_glob
from rashid_core._stac import assets_of, read_target
from rashid_core.catalog import CatalogGraph, Kind, Node
from rashid_core.data import checks
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import BUCKET_PROBE, AssetReader, FilesystemHttpReader, Locator
from rashid_core.ids import DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity, json_pointer

# Assets are declared on collections and items; catalogs have none.
_DATA_KINDS: tuple[Kind, ...] = ("collection", "item")

#: Objects with a remote asset checked at once. A remote asset costs several
#: requests that each wait hundreds of milliseconds for a first byte.
#: obstore releases the GIL while it waits, and so does GDAL when it opens or
#: reads a dataset. GDAL's sidecar probes run inside rasterio calls that keep
#: the GIL, which is one reason checks.py turns them off for a remote asset.
#: The threads then overlap those waits rather than queue on them.
_REMOTE_WORKERS = 32

#: Objects whose assets are all local checked at once. Parsing a footer and
#: judging row order is Python work that holds the GIL, so threads past a few
#: only contend for it: on the large ``data`` scenario the pass took 36 ms on
#: 4 threads, 43 ms on 8, and 60 ms on 32. A few still overlap file reads and
#: the hashing of large files, which release it.
_LOCAL_WORKERS = 4
# Unreachable hrefs one finding names before it counts the rest.
_SHOWN = 10


# A validator inspects one object's assets, given a reader for their bytes, and
# returns the mismatches it found; an empty list means every asset matched.
Validator = Callable[[Node, AssetReader], list[DataDefect]]

# A reader is built per run, from the graph whose tree it resolves hrefs
# against; both readers' constructors are therefore factories themselves.
ReaderFactory = Callable[[CatalogGraph], AssetReader]


def default_validator(graph: CatalogGraph | None = None) -> Validator:
    """Build the byte-verifying validator, importing the geospatial deps lazily.

    ``graph`` lets ``PTL-DAT-016`` read the collection's items; without it that check is skipped.
    """
    from rashid_core.data.formats import checks

    if graph is None:
        return checks.check_node
    return partial(checks.check_node, graph=graph)


def validate_data(
    graph: CatalogGraph,
    validator: Validator | None = None,
    *,
    reader_factory: ReaderFactory | None = None,
) -> list[Finding]:
    """Verify every asset's bytes against its declared metadata, as ``PTL-DAT-*`` findings.

    Objects run on threads; findings keep catalog order. Validator and reader must be thread-safe.
    """
    unavailable: list[Finding] = []
    if validator is None:
        try:
            validator = default_validator(graph)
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

    reader = (reader_factory or FilesystemHttpReader)(graph)
    nodes = [node for node in graph.iter(*_DATA_KINDS) if node.parse_error is None]
    findings = unavailable + _unreachable_note(nodes)
    ended = threading.Event()
    shared = _EndableReader(reader, ended)
    remote = ThreadPoolExecutor(_REMOTE_WORKERS, thread_name_prefix="data-remote")
    local = ThreadPoolExecutor(_LOCAL_WORKERS, thread_name_prefix="data-local")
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
            findings.extend(_to_findings(node, defects))
    finally:
        # Normal path: every future is done. On failure or interrupt, cancel unstarted objects and
        # return without waiting; ending the reader stops running threads at their next chunk.
        ended.set()
        for pool in (remote, local):
            pool.shutdown(wait=False, cancel_futures=True)
    return findings


class _PassEnded(Exception):
    """A worker read after :func:`validate_data` stopped waiting for it."""


class _EndableReader:
    """``reader``, until ``ended`` is set; then every call and chunk raises.

    GDAL's own ``/vsicurl`` reads bypass it, but they fetch only a header and a few tiles.
    """

    def __init__(self, reader: AssetReader, ended: threading.Event) -> None:
        self._reader = reader
        self._ended = ended

    def _check(self) -> None:
        if self._ended.is_set():
            raise _PassEnded("the data pass ended before this object finished")

    def locate(self, node: Node, href: str) -> Locator | None:
        self._check()
        return self._reader.locate(node, href)

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        self._check()
        stream = self._reader.stream(node, href)
        return None if stream is None else self._chunks(stream)

    def _chunks(self, stream: Iterator[bytes]) -> Iterator[bytes]:
        try:
            for chunk in stream:
                self._check()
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
    if not unreachable:
        return []
    shown = ", ".join(unreachable[:_SHOWN])
    more = f", and {len(unreachable) - _SHOWN} more" if len(unreachable) > _SHOWN else ""
    return [
        Finding(
            rule_id=DAT_UNAVAILABLE,
            severity=Severity.INFO,
            message=(
                f"{len(unreachable)} asset(s) not read: the href uses a scheme other than"
                f" https and the asset has no https alternate: {shown}{more}"
            ),
            path=".",
        )
    ]


def _to_findings(node: Node, defects: list[DataDefect]) -> list[Finding]:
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
                fix_hint=defect.fix_hint,
            )
        )
    return findings
