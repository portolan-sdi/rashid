"""Resolve asset hrefs to their bytes: local files and remote ``https``, streamed or seekable.

Non-fetchable hrefs resolve to ``None``; :class:`LocalOnlyReader` also declines remote ones.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar

from rashid_core import _store
from rashid_core._href import (
    bucket_glob,
    href_suffix,
    is_absolute_href,
    is_https_href,
    request_target,
    wire_url,
)
from rashid_core._stac import asset_refers_to_self, assets_of, read_target
from rashid_core.catalog import CatalogGraph, Node

_T = TypeVar("_T")
_R = TypeVar("_R")

_CHUNK = 1 << 16  # 64 KiB


# An https URL to ask a reader whether it reads remote files at all, as it
# must before a bucket partition:glob is listed.
BUCKET_PROBE = "https://bucket.invalid/"


@dataclass(frozen=True)
class Locator:
    """Where an asset's bytes live: a local path string, or an ``https`` URL."""

    is_remote: bool
    source: str
    # A size the caller already knows, such as from a bucket listing, so a
    # remote read sends no HEAD to learn it.
    size: int | None = None

    def gdal_path(self) -> str:
        """The path GDAL/rasterio opens: a local path, or a ``/vsicurl/`` URL."""
        return f"/vsicurl/{self.source}" if self.is_remote else self.source

    def open_binary(self) -> io.RawIOBase | io.BufferedIOBase:
        """A seekable binary handle: a local file, or an HTTP-range reader."""
        if self.is_remote:
            return _HttpRangeFile(self.source, self.size)
        return Path(self.source).open("rb")


class AssetReader(Protocol):
    """Resolves and reads the bytes an asset href points at."""

    def locate(self, node: Node, href: str) -> Locator | None:
        """Where the asset's bytes are, or ``None`` when not fetchable."""

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        """Yield the whole object in chunks, or ``None`` when not fetchable."""


def check_ended(reader: AssetReader) -> None:
    """Raise once the data pass that lent ``reader`` has ended, for a worker that reads on its own."""
    check = getattr(reader, "check_ended", None)
    if callable(check):
        check()


def spread(reader: AssetReader, call: Callable[[_T], _R], items: list[_T]) -> Iterator[_R]:
    """``map(call, items)``, on the threads of the data pass that lent ``reader`` if it has any."""
    method = getattr(reader, "spread", None)
    return method(call, items) if callable(method) else map(call, items)


class FilesystemHttpReader:
    """The default reader: local paths under the catalog root, plus ``https``.

    Over https (``graph.base_url`` set), a relative href resolves to its URL under the base.
    """

    def __init__(self, graph: CatalogGraph) -> None:
        self._graph = graph

    def locate(self, node: Node, href: str) -> Locator | None:  # noqa: PLR0911 - guard clauses distinguish href classes and local or remote locations
        if not href:
            return None
        if is_absolute_href(href):
            if is_https_href(href):
                return Locator(is_remote=True, source=href)
            return None  # s3/http/file: not browser-fetchable; PTL-AST-002 reports it
        rel = self._graph.local_path(node, href)
        if rel is None:
            return None
        path = self._graph.root_path / Path(*rel.parts)
        # On Windows, a backslash in the href separates two parts.
        if ".." in path.parts or not path.is_relative_to(self._graph.root_path):
            return None
        if path.is_file() and (
            self._graph.base_url is None or not href_suffix(href).startswith("?")
        ):
            return Locator(is_remote=False, source=str(path))
        target = request_target(str(self._graph.href_path(node).parent), href)
        if self._graph.base_url is not None and target is not None:
            return Locator(is_remote=True, source=wire_url(self._graph.base_url, target))
        return None

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        located = self.locate(node, href)
        if located is None:
            return None
        if located.is_remote:
            return _http_stream(located.source)
        return _file_stream(Path(located.source))


class LocalOnlyReader:
    """Resolves only assets inside the catalog tree; remote hrefs are ``None``.

    Delegates to :class:`FilesystemHttpReader`, so path resolution has one implementation.
    """

    def __init__(self, graph: CatalogGraph) -> None:
        self._graph = graph
        self._inner = FilesystemHttpReader(graph)

    def locate(self, node: Node, href: str) -> Locator | None:
        located = self._inner.locate(node, href)
        if located is None or located.is_remote:
            return None
        return located

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        if self.locate(node, href) is None:
            return None
        return self._inner.stream(node, href)

    def count_unread(self) -> tuple[int, int]:
        """The remote assets and the bucket globs that this reader leaves unread, with no request."""
        assets = globs = 0
        for node in self._graph.checked("collection", "item"):
            glob = node.data.get("partition:glob")
            globs += isinstance(glob, str) and bucket_glob(glob) is not None
            for _pointer, _key, asset in assets_of(node):
                href = read_target(asset)
                if href is None or asset_refers_to_self(node, href, self._graph):
                    continue
                with suppress(Exception):  # a URL that cannot be read, which other checks report
                    located = self._inner.locate(node, href)
                    assets += located is not None and located.is_remote
        return assets, globs


def _file_stream(path: Path) -> Iterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            yield chunk


def _http_stream(url: str) -> Iterator[bytes]:
    return _store.stream(url, _CHUNK)


PARQUET_TAIL = 8  # the footer length and the magic bytes after a Parquet footer


class _HttpRangeFile(io.RawIOBase):
    """A seekable, read-only file over HTTP range requests.

    Enough for ``pyarrow.parquet.ParquetFile`` and PMTiles to read a footer or header.
    """

    def __init__(self, url: str, size: int | None = None) -> None:
        super().__init__()
        self._url = url
        self._pos = 0
        # The last block read from the end of the file, where a Parquet footer is.
        self._tail = (0, b"")
        self._size = _store.head_size(url) if size is None else size

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:  # pragma: no cover - io guarantees one of the three
            raise ValueError(f"invalid whence: {whence}")
        return self._pos

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        if self._pos >= self._size:
            return 0
        end = min(self._pos + len(buffer), self._size)
        start, tail = self._tail
        if start <= self._pos and end <= start + len(tail):
            data = tail[self._pos - start : end - start]
        else:
            data = _store.get_range(self._url, self._pos, end)
            if end >= self._size - PARQUET_TAIL:
                # A long footer is read in two blocks, and only the first has the last bytes.
                rest = tail[end - start :] if start <= end else b""
                self._tail = (self._pos, data + rest)
        n = len(data)
        buffer[:n] = data
        self._pos += n
        return n
