"""Counted file opens and shared asset handles for the data checks."""

from __future__ import annotations

import contextlib
import glob as globmodule
import io
import math
import re
from collections.abc import Callable
from http import HTTPStatus
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import rasterio

from rashid_core import _store, _trace
from rashid_core._href import shown_text
from rashid_core.data.formats._footer import is_uncompressed
from rashid_core.data.reader import PARQUET_TAIL, Locator


def _parquet_file(located: Locator) -> tuple[Any, Any]:
    """The open handle and its ``pq.ParquetFile``, counted. Each open reads and parses the footer."""
    _trace.count("parquet.opens")
    handle: Any = located.open_binary()
    try:
        return handle, pq.ParquetFile(handle)
    except BaseException:
        handle.close()
        raise


#: GDAL reads the file alone: no sidecar, which it opens with any driver.
ALONE = {"GDAL_PAM_ENABLED": "NO", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}


class ForeignOverviewsError(ValueError):
    """The TIFF names another file, or a URL, that holds its overviews."""


def _names_overviews(src: Any) -> bool:
    """Ask as GDAL does: it ignores the letter case, and ``tags`` omits a value that is not UTF-8."""
    try:
        return src.get_tag_item("OVERVIEW_FILE", "OVERVIEWS") is not None
    except UnicodeDecodeError:
        return True


def _raster_open(path: str, *, overview_level: int | None = None) -> Any:
    """Open a TIFF, counted. Each open reads the TIFF header.

    Other GDAL formats, such as VRT, can name any URL or file, and GDAL then reads it.
    """
    _trace.count("raster.opens")
    options: dict[str, Any] = {"driver": "GTiff"}
    if overview_level is not None:
        options["overview_level"] = overview_level
    with rasterio.Env(**ALONE):
        src = rasterio.open(path, **options)
        if _names_overviews(src):  # a later call would open them
            src.close()
            raise ForeignOverviewsError("the overviews are in another file")
    return src


# A streamed column chunk is read in pieces of this size, not whole.
_STREAM_BYTES = 4 << 20

# The value of ``row_boxes`` before the check; None means that the file has no complete boxes.
NOT_READ = object()


class AssetFiles:
    """One asset's open Parquet file and raster dataset, shared by its checks.

    A failed open re-raises to each check. GTiff loads sidecars lazily: read under ``ALONE``.
    """

    def __init__(self, located: Locator) -> None:
        self.located = located
        # The row-group boxes that the GeoParquet check found; a group without them costs a read.
        self.row_boxes: Any = NOT_READ
        self.uncompressed = False  # set by ``parquet``
        self._parquet: Any = None
        self._parquet_error: Exception | None = None
        self._handle: Any = None
        self._raster: Any = None
        self._raster_error: Exception | None = None

    def parquet(self) -> Any:
        if self._parquet_error is not None:
            # Drop the traceback so each re-raise of the cached error does not grow it.
            raise self._parquet_error.with_traceback(None)
        if self._parquet is None:
            try:
                self._handle, self._parquet = _parquet_file(self.located)
                self.uncompressed = is_uncompressed(self.footer(), self._parquet.metadata)
            except Exception as exc:
                self._parquet_error = exc
                raise
        return self._parquet

    def parquet_stream(self, *dictionaries: str) -> Any:
        """The Parquet file again, for a read of a whole column in bounded memory.

        The binary columns in ``dictionaries`` keep the dictionary that the file has.
        """
        meta = self.parquet().metadata
        # With ``pre_buffer``, pyarrow would read the column chunk of a row group at once.
        return pq.ParquetFile(
            self._handle,
            metadata=meta,
            read_dictionary=[*dictionaries],
            buffer_size=_STREAM_BYTES,
            pre_buffer=False,
        )

    def footer(self) -> bytes:
        """The Parquet footer. A remote handle holds it from the open, so it sends no request."""
        self.parquet()
        self._handle.seek(-PARQUET_TAIL, io.SEEK_END)
        # ``serialized_size`` leaves out the signature of a file with encrypted columns.
        length = int.from_bytes(self._handle.read(PARQUET_TAIL)[:4], "little")
        self._handle.seek(-PARQUET_TAIL - length, io.SEEK_END)
        return bytes(self._handle.read(length))

    def raster(self) -> Any:
        if self._raster_error is not None:
            raise self._raster_error.with_traceback(None)
        if self._raster is None:
            try:
                self._raster = _raster_open(self.located.gdal_path())
            except Exception as exc:
                self._raster_error = exc
                raise
        return self._raster

    def overview(self, level: int) -> Any:
        """The dataset of one overview level, for the caller to close."""
        return _raster_open(self.located.gdal_path(), overview_level=level)

    def overview_shapes(self) -> list[tuple[int, int]]:
        """Actual (height, width) of each level; Rasterio's width-based factors are rounded.

        Opens only ambiguous levels; ordinary pyramids reuse the base dataset.
        """
        src = self.raster()
        shapes: list[tuple[int, int]] = []
        for level, factor in enumerate(src.overviews(1)):
            height, width = math.ceil(src.height / factor), math.ceil(src.width / factor)
            if (
                factor == 1
                or width <= 2 * factor + 1
                or src.width % factor
                or src.height * width != src.width * height
            ):
                # Rounding, a saturated axis, or unequal pixel scales makes the factor ambiguous.
                with self.overview(level) as overview:
                    height, width = overview.height, overview.width
            shapes.append((height, width))
        return shapes

    def reaches(self, position: int) -> bool:
        """Whether the file has a byte at ``position``. A remote file of unknown size is asked for it.

        The length that a HEAD states can be that of a compressed answer.
        """
        size = self.located.size
        if size is None and self.located.is_remote:
            try:
                url = self.located.source
                return bool(_store.get_range(url, position, position + 1, or_whole=False))
            except _store.StoreError as exc:
                if exc.status == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE:
                    return False
                raise
        return position < (Path(self.located.source).stat().st_size if size is None else size)

    def close(self) -> None:
        # One close that raises must not leave the other handles open.
        with contextlib.ExitStack() as stack:
            for opened in (self._handle, self._parquet, self._raster):
                if opened is not None:
                    stack.callback(opened.close)

    def __enter__(self) -> AssetFiles:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def partition_files(base: Path, pattern: str) -> list[tuple[str, Path]]:
    """List a locally scoped glob in stable order with POSIX message paths.

    The caller owns href applicability and containment; this only enumerates files.
    """
    # Two `**` can match one path in two ways.
    matches = sorted(set(globmodule.glob(pattern, root_dir=str(base), recursive=True)))
    return [(Path(match).as_posix(), base / match) for match in matches]


def glob_regex(pattern: str) -> re.Pattern[str]:
    """A regex that matches the keys a partition glob names.

    ``*`` and ``?`` stay in one segment, ``**`` spans segments, and ``[!...]`` negates, as in GDAL.
    """
    out: list[str] = []
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
            continue
        if pattern.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if char == "*":
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[" and (end := pattern.find("]", i + 2)) != -1:
            body = pattern[i + 1 : end]
            body = "^" + body[1:] if body.startswith("!") else body
            out.append(f"[{body.replace(chr(92), chr(92) * 2)}]")
            i = end + 1
            continue
        else:
            out.append(re.escape(char))
        i += 1
    return re.compile("".join(out))


def listing_prefix(pattern: str) -> str:
    """The directory before the glob's first wildcard: the narrowest listing that
    still returns every match."""
    literal = re.split(r"[*?\[]", pattern, maxsplit=1)[0]
    return literal.rpartition("/")[0]


def remote_partition_files(  # noqa: PLR0913 - the parts of the address, and the limits of the listing
    scheme: str,
    bucket: str,
    pattern: str,
    *,
    limit: int,
    config: dict[str, Any],
    check_ended: Callable[[], object],
) -> tuple[list[tuple[str, int]], int, bool]:
    """The ``(key, size)`` of each listed object the glob matches, sorted by key.

    Also the listing count and whether it hit ``limit``. Raises ``StoreError`` or ``re.error``.
    """
    regex = glob_regex(pattern)  # a bad pattern fails before any request
    listed, truncated = _store.list_objects(
        scheme,
        bucket,
        listing_prefix(pattern),
        limit=limit,
        config=config,
        check_ended=check_ended,
    )
    matched = sorted((key, size) for key, size in listed if regex.fullmatch(key))
    return matched, len(listed), truncated


def error_text(exc: BaseException, files: AssetFiles) -> str:
    """What ``exc`` or its cause says, without the query of the asset's URL, which can be secret."""
    url = files.located.source if files.located.is_remote else None
    # The text of a StoreError is clean; its cause gives the time that the request took.
    shown = exc if isinstance(exc, _store.StoreError) else exc.__cause__ or exc
    return shown_text(str(shown), url)
