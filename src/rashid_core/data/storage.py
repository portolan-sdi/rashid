"""Asset byte verification and format probes."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from rashid_core import _store, _trace
from rashid_core._href import is_absolute_href, shown_text
from rashid_core._media import is_tiff_media_type
from rashid_core._multihash import decode_multihash
from rashid_core._stac import is_integer, is_source_asset, read_target
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import PARQUET_TAIL, AssetReader, Locator
from rashid_core.ids import DAT_CHECKSUM, DAT_FORMAT, DAT_SIZE
from rashid_core.model import Severity

# Multihash function code -> hashlib algorithm name.
_HASH_ALGOS = {
    0x11: "sha1",
    0x12: "sha256",
    0x13: "sha512",
    0x14: "sha3_512",
    0x15: "sha3_384",
    0x16: "sha3_256",
    0x17: "sha3_224",
}

# Classic TIFF and BigTIFF, in each byte order.
TIFF_SIGNATURES = (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")
PMTILES_MAGIC = b"PMTiles"
_PMTILES_OLD_SIGNATURES = (b"PM\x01\0", b"PM\x02\0")  # versions 1 and 2
_PMTILES_VERSION = 3
_PMTILES_HEADER_BYTES = 127
# The first is a plain footer, and the second an encrypted one. A file starts and ends with it.
_PARQUET_SIGNATURES = (b"PAR1", b"PARE")
LFS_POINTER = b"version https://git-lfs.github.com/"
_LAST_POSITION = 2**63 - 2  # past it, no file system and no request can go
_HEAD_BYTES = 128  # a whole PMTiles header, which is longer than every signature

# The command updates the metadata of files inside the catalog only.
REFRESH_HINT = (
    "record the file's size and checksum again if the file itself is correct, for example with"
    " portolan check --fix"
)


@dataclass(frozen=True)
class _Read:
    """The ends of one object. ``size`` is None when only the start was read.

    ``doubt`` says why the bytes may not be the file, as in :class:`rashid_core._store.Unsure`.
    """

    head: bytes
    doubt: str = ""
    tail: bytes = b""
    size: int | None = None


def check_bytes(
    key: str,
    *,
    asset: dict[str, Any],
    expected: str | None,
    node: Node,
    reader: AssetReader,
) -> list[DataDefect]:
    """Verify checksum, size, and format, reading only what they need.

    Checksum and size read every byte, the format only both ends; declaring none means no fetch.
    """
    # An s3 href is read through its https alternate (PORTO-CORE-087).
    href = read_target(asset) or asset["href"]
    stream = reader.stream(node, href)
    if stream is None:
        return []  # not fetchable; metadata pass owns missing/foreign hrefs

    decoded = decode_multihash(asset.get("file:checksum"))
    algo, hasher = _hasher_for(decoded)
    declared_size = asset.get("file:size")
    sized = _is_byte_count(declared_size)

    if hasher is None and not sized:
        if expected is None:
            _close(stream)
            return _verify_checksum(key, decoded, algo, hasher)
        try:
            read = read_head(stream)
        except OSError as exc:
            return [_unread(key, href, exc)]
        return _verify_checksum(key, decoded, algo, hasher) + _verify_format(
            key, asset=asset, expected=expected, read=read, located=_locate(node, href, reader)
        )

    try:
        read = _consume(stream, hasher)
    except OSError as exc:
        return [_unread(key, href, exc)]

    defects: list[DataDefect] = []
    defects.extend(_verify_checksum(key, decoded, algo, hasher))
    if hasher is not None and not defects:
        # The digest proves that the fields describe these bytes.
        read = dataclasses.replace(read, doubt="")
    defects.extend(_verify_size(key, declared_size, read.size))
    if read.doubt and any(defect.severity is Severity.ERROR for defect in defects):
        defects = [defect for defect in defects if defect.severity is not Severity.ERROR]
        defects.append(_not_compared(key, read.doubt))
    located = _locate(node, href, reader)
    # A reader can take a relative href to a host.
    on_disk = located is not None and not located.is_remote and not is_absolute_href(href)
    if on_disk and any(defect.severity is Severity.ERROR for defect in defects):
        defects = [
            dataclasses.replace(defect, fix_hint=REFRESH_HINT)
            if defect.severity is Severity.ERROR
            else defect
            for defect in defects
        ]
    defects.extend(_verify_format(key, asset=asset, expected=expected, read=read, located=located))
    return defects


def _locate(node: Node, href: str, reader: AssetReader) -> Locator | None:
    try:
        return reader.locate(node, href)
    except Exception:  # a caller's reader: no file is known
        return None


def _hasher_for(decoded: tuple[int, bytes] | None) -> tuple[str | None, Any]:
    """The hashlib name and hasher for a decoded multihash, or ``(None, None)``.

    For a code outside ``_HASH_ALGOS``, :func:`_verify_checksum` reports from the code alone.
    """
    if decoded is None:
        return None, None
    algo = _HASH_ALGOS.get(decoded[0])
    return algo, hashlib.new(algo) if algo is not None else None


def _consume(stream: Iterator[bytes], hasher: Any) -> _Read:
    """Read the whole object, and keep its ends."""
    head, tail, doubt = b"", b"", ""
    count = 0
    for chunk in stream:
        doubt = chunk.why if isinstance(chunk, _store.Unsure) else doubt
        count += len(chunk)
        if len(head) < _HEAD_BYTES:
            head += chunk[: _HEAD_BYTES - len(head)]
        tail = (tail + chunk[-PARQUET_TAIL:])[-PARQUET_TAIL:]
        if hasher is not None:
            hasher.update(chunk)
    _trace.count("data.bytes_read", count)
    return _Read(head, doubt, tail, count)


def read_head(stream: Iterator[bytes]) -> _Read:
    """The object's first ``_HEAD_BYTES``, then stop pulling."""
    head, doubt = b"", ""
    try:
        for chunk in stream:
            doubt = chunk.why if isinstance(chunk, _store.Unsure) else doubt
            head += chunk[: _HEAD_BYTES - len(head)]
            if len(head) >= _HEAD_BYTES:
                break
    finally:
        _close(stream)
    return _Read(head, doubt)


def _close(stream: Iterator[bytes]) -> None:
    """Release a stream this check is done with, rather than leave it to the collector.

    ``_http_stream`` holds an open obstore response; the guard is there as streams may not close.
    """
    close = getattr(stream, "close", None)
    if callable(close):
        close()


def _unread(key: str, href: str, exc: OSError) -> DataDefect:
    """A read that failed is unverified, not nonconformant."""
    return DataDefect(
        DAT_CHECKSUM,
        Severity.INFO,
        f"asset '{key}' bytes could not be read ({shown_text(str(exc), href)}); not verified",
        key,
    )


def _not_compared(key: str, why: str) -> DataDefect:
    """The fields can describe other bytes than the answer, so a difference proves nothing."""
    message = (
        f"asset '{key}' could not be compared with its file:size and file:checksum:"
        f" the host {why}; not verified"
    )
    return DataDefect(DAT_CHECKSUM, Severity.INFO, message, key)


def _verify_checksum(
    key: str,
    decoded: tuple[int, bytes] | None,
    algo: str | None,
    hasher: Any,
) -> list[DataDefect]:
    if decoded is None:
        return []  # absent or malformed: PTL-AST-003/004 own that
    if algo is None:
        code = decoded[0]
        return [
            DataDefect(
                DAT_CHECKSUM,
                Severity.INFO,
                f"asset '{key}' file:checksum uses hash function 0x{code:x}, "
                "which rashid cannot compute; not verified",
                key,
                "file:checksum",
            )
        ]
    if hasher.digest() != decoded[1]:
        return [
            DataDefect(
                DAT_CHECKSUM,
                Severity.ERROR,
                f"asset '{key}' file:checksum does not match the bytes "
                f"(declared {hasher.name} digest differs from recomputed)",
                key,
                "file:checksum",
                expected=hasher.digest().hex(),
                actual=decoded[1].hex(),
            )
        ]
    return []


def _is_byte_count(size: Any) -> bool:
    return is_integer(size) and size >= 0


def _verify_size(key: str, declared: Any, count: int | None) -> list[DataDefect]:
    if not _is_byte_count(declared):
        return []  # PTL-AST-003 reports an absent or malformed size.
    if declared != count:
        return [
            DataDefect(
                DAT_SIZE,
                Severity.ERROR,
                f"asset '{key}' file:size is {declared} but the bytes are {count}",
                key,
                "file:size",
                expected=count,
                actual=declared,
            )
        ]
    return []


def _verify_format(
    key: str, *, asset: dict[str, Any], expected: str | None, read: _Read, located: Locator | None
) -> list[DataDefect]:
    """PTL-DAT-003: the bytes are a whole file of the declared format, as far as both ends show."""
    actual = _detect_format(read.head)
    if expected is not None and actual is not None and actual != expected:
        message = f"asset '{key}' declares {expected} but its bytes are {actual}"
        return [DataDefect(DAT_FORMAT, Severity.ERROR, message, key, "type")]
    # The COG check reports a file that is no TIFF. The format of a source asset must not fail.
    if expected is None or expected == "tiff" or is_source_asset(asset):
        return []
    try:
        fault = _format_fault(expected, read, located)
    except OSError as exc:
        url = located.source if located is not None else None
        return [_format_unchecked(key, f"its end could not be read ({shown_text(str(exc), url)})")]
    if fault is None:
        return []
    doubt = f"the host {read.doubt}" if read.doubt else ""
    if read.head.startswith(LFS_POINTER):
        doubt = "the file is a Git LFS pointer; run `git lfs pull`"
    if doubt:
        return [_format_unchecked(key, doubt)]
    message = f"asset '{key}' declares {expected} but {fault}"
    return [DataDefect(DAT_FORMAT, Severity.ERROR, message, key, "type")]


def _format_unchecked(key: str, why: str) -> DataDefect:
    message = f"asset '{key}' format could not be checked: {why}"
    return DataDefect(DAT_FORMAT, Severity.INFO, message, key)


def _format_fault(expected: str, read: _Read, located: Locator | None) -> str | None:
    """What shows that the bytes are no whole ``expected`` file, if anything does."""
    if not read.head:
        return "the file is empty"
    if expected == "pmtiles" and read.head.startswith(_PMTILES_OLD_SIGNATURES):
        return None
    if _detect_format(read.head) is None:
        return "its bytes do not start with the signature of that format"
    if expected == "parquet":
        return _parquet_fault(_with_end(read, located))
    if expected == "pmtiles":
        return _pmtiles_fault(_with_end(read, located), located)
    return None


def _with_end(read: _Read, located: Locator | None) -> _Read:
    """``read`` with the size and the last bytes of a local file. A host is not asked for them."""
    if read.size is not None or located is None or located.is_remote:
        return read
    with located.open_binary() as handle:
        size = handle.seek(0, io.SEEK_END)
        handle.seek(max(size - PARQUET_TAIL, 0))
        return dataclasses.replace(read, tail=handle.read(), size=size)


def _parquet_fault(read: _Read) -> str | None:
    """A Parquet file is a signature, the data, the footer, its length, and the signature again."""
    if read.size is None:
        return None
    footer = int.from_bytes(read.tail[:4], "little")
    whole = PARQUET_TAIL + 4  # the least that two signatures and a length take
    if read.size < whole or not read.tail.endswith(_PARQUET_SIGNATURES):
        return "the file is cut short: it does not end with a Parquet footer"
    if read.size < whole + footer:
        return f"the file is cut short: its footer has {footer} bytes, and the file {read.size}"
    return None


def _pmtiles_fault(read: _Read, located: Locator | None) -> str | None:
    """A PMTiles file holds each section that its header lists. Only version 3 is known here."""
    version = read.head[len(PMTILES_MAGIC) : len(PMTILES_MAGIC) + 1]
    if version and version[0] != _PMTILES_VERSION:
        return None
    if len(read.head) < _PMTILES_HEADER_BYTES:
        return f"the file is cut short: its header has {_PMTILES_HEADER_BYTES} bytes"
    # The root directory, the metadata, the leaf directories, and the tiles.
    numbers = struct.unpack_from("<8Q", read.head, len(PMTILES_MAGIC) + 1)
    sections = zip(numbers[::2], numbers[1::2], strict=True)
    end = max((offset + length for offset, length in sections if length), default=0)
    if not end or _reaches(end - 1, read, located):
        return None
    return f"the file is cut short: its header lists data up to byte {end}"


def _reaches(position: int, read: _Read, located: Locator | None) -> bool:
    """Whether the file has a byte at ``position``. Only a host that was not read whole is asked."""
    if read.size is not None:
        return position < read.size
    if located is None or not located.is_remote or read.doubt:
        return True  # nothing shows the contrary
    if position > _LAST_POSITION:
        return False
    try:
        return bool(_store.get_range(located.source, position, position + 1, or_whole=False))
    except _store.StoreError as exc:
        if exc.status == HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE:
            return False
        raise


# --- format probing --------------------------------------------------------


def expected_format(media_type: str) -> str | None:
    lowered = media_type.lower()
    if "parquet" in lowered:
        return "parquet"
    if is_tiff_media_type(media_type, policy="prefix"):
        return "tiff"
    if "pmtiles" in lowered:
        return "pmtiles"
    essence = lowered.partition(";")[0].strip()
    if essence == "image/png":
        return "png"
    if essence in {"image/jpeg", "image/jpg"}:
        return "jpeg"
    return None


def _detect_format(head: bytes) -> str | None:
    if head.startswith(_PARQUET_SIGNATURES):
        return "parquet"
    if head.startswith(TIFF_SIGNATURES):
        return "tiff"
    if head[: len(PMTILES_MAGIC)] == PMTILES_MAGIC:
        return "pmtiles"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    return None
