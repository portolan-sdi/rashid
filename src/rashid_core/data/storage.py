"""Asset byte verification and format probes."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Iterator
from typing import Any

from rashid_core import _store, _trace
from rashid_core._href import is_absolute_href, shown_text
from rashid_core._media import is_tiff_media_type
from rashid_core._multihash import decode_multihash
from rashid_core._stac import read_target
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import AssetReader, stream_limited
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

# Recognized formats: (magic-byte probe, media-type marker).
PMTILES_MAGIC = b"PMTiles"
_HEAD_BYTES = 16  # enough for every magic-number probe below

# The command updates the metadata of files inside the catalog only.
REFRESH_HINT = (
    "record the file's size and checksum again if the file itself is correct, for example with"
    " portolan check --fix"
)


def declared_size(asset: dict[str, Any]) -> int | None:
    """The asset's ``file:size``, when it is an integer."""
    size = asset.get("file:size")
    return size if isinstance(size, int) and not isinstance(size, bool) else None


def has_checksum(asset: dict[str, Any]) -> bool:
    """Whether the asset has a ``file:checksum`` that rashid can compute."""
    decoded = decode_multihash(asset.get("file:checksum"))
    return decoded is not None and decoded[0] in _HASH_ALGOS


def reads_whole(asset: dict[str, Any]) -> bool:
    """Whether the checksum or the size of the asset takes a read of every byte."""
    return declared_size(asset) is not None or has_checksum(asset)


def check_bytes(  # noqa: PLR0913 - one argument for each part of the check
    key: str,
    *,
    asset: dict[str, Any],
    expected: str | None,
    node: Node,
    reader: AssetReader,
    limit: int | None = None,
) -> tuple[list[DataDefect], bool]:
    """Verify checksum, size, and format magic; also say whether every byte was read.

    Only checksum and size read them all, which raises ``TooLargeError`` past ``limit``.
    """
    # An s3 href is read through its https alternate (PORTO-CORE-087).
    href = read_target(asset) or asset["href"]
    stream = (
        reader.stream(node, href) if limit is None else stream_limited(reader, node, href, limit)
    )
    if stream is None:
        return [], False  # not fetchable; metadata pass owns missing/foreign hrefs

    decoded = decode_multihash(asset.get("file:checksum"))
    algo, hasher = _hasher_for(decoded)

    if not reads_whole(asset):
        if expected is None:
            _close(stream)
            return _verify_checksum(key, decoded, algo, hasher), False
        try:
            head = _read_head(stream)
        except OSError as exc:
            return [unread(key, href, exc)], False
        defects = _verify_checksum(key, decoded, algo, hasher)
        return defects + _verify_format(key, expected, head), False

    try:
        head, count, doubt = _consume(stream, hasher)
    except _store.TooLargeError:
        raise
    except OSError as exc:
        return [unread(key, href, exc)], False

    defects = _verify_checksum(key, decoded, algo, hasher)
    if hasher is not None and not defects:
        doubt = ""  # the digest proves that the fields describe these bytes
    defects.extend(_verify_size(key, asset.get("file:size"), count))
    doubted = bool(doubt) and any(defect.severity is Severity.ERROR for defect in defects)
    if doubted:
        defects = [defect for defect in defects if defect.severity is not Severity.ERROR]
        defects.append(_not_compared(key, doubt))
    if any(defect.severity is Severity.ERROR for defect in defects) and _is_local(
        node, href, reader
    ):
        defects = [
            dataclasses.replace(defect, fix_hint=REFRESH_HINT)
            if defect.severity is Severity.ERROR
            else defect
            for defect in defects
        ]
    defects.extend(_verify_format(key, expected, head))
    return defects, not doubted


def check_head(
    key: str, expected: str | None, url: str, *, length: int | None
) -> tuple[list[DataDefect], int | None]:
    """Verify the format magic of a remote asset with one range read of ``_HEAD_BYTES``.

    Also gives the size that the answer states, or the bytes that came when it refutes ``length``.
    """
    head, size, coding = _store.get_start(url, _HEAD_BYTES)
    if size is None and length is not None and len(head) > length:
        size = len(head)
    return _verify_format(key, expected, head), None if _store.is_compressed(coding) else size


def verify_stated_size(
    key: str, asset: dict[str, Any], length: int | None, *, past: int | None = None
) -> list[DataDefect]:
    """Compare ``file:size`` with the length the host states, or with a read that went ``past`` it."""
    declared = declared_size(asset)
    right = length == declared if length is not None else past is None or past < (declared or 0)
    if declared is None or right:
        return []
    found = f"more than {past} bytes" if length is None else f"{length} bytes"
    message = f"asset '{key}' file:size is {declared} but the host serves {found}"
    return [
        DataDefect(
            DAT_SIZE, Severity.ERROR, message, key, "file:size", expected=length, actual=declared
        )
    ]


def verify_stated_digest(
    key: str, asset: dict[str, Any], stated: dict[int, bytes]
) -> list[DataDefect] | None:
    """Compare ``file:checksum`` with a digest from the host, or None when it states none."""
    decoded = decode_multihash(asset.get("file:checksum"))
    if decoded is None or decoded[0] not in stated:
        return None
    digest = stated[decoded[0]]
    why = f"declared {_HASH_ALGOS[decoded[0]]} digest differs from the one that the host states"
    return [] if digest == decoded[1] else [_digest_mismatch(key, why, digest, decoded[1])]


def unknown_hash(key: str, asset: dict[str, Any]) -> list[DataDefect]:
    """The information finding for a checksum whose hash function rashid cannot compute."""
    decoded = decode_multihash(asset.get("file:checksum"))
    known = decoded is None or decoded[0] in _HASH_ALGOS
    return [] if known else _verify_checksum(key, decoded, None, None)


def _is_local(node: Node, href: str, reader: AssetReader) -> bool:
    """Whether the href is relative and names a file on disk; a reader can take it to a host."""
    if is_absolute_href(href):
        return False
    try:
        located = reader.locate(node, href)
    except Exception:  # a caller's reader: no file is known
        return False
    return located is not None and not located.is_remote


def _hasher_for(decoded: tuple[int, bytes] | None) -> tuple[str | None, Any]:
    """The hashlib name and hasher for a decoded multihash, or ``(None, None)``.

    For a code outside ``_HASH_ALGOS``, :func:`_verify_checksum` reports from the code alone.
    """
    if decoded is None:
        return None, None
    algo = _HASH_ALGOS.get(decoded[0])
    return algo, hashlib.new(algo) if algo is not None else None


def _consume(stream: Iterator[bytes], hasher: Any) -> tuple[bytes, int, str]:
    """Read the whole object: its head, its byte count, and why the bytes may not be the file."""
    head, doubt = b"", ""
    count = 0
    for chunk in stream:
        doubt = chunk.why if isinstance(chunk, _store.Unsure) else doubt
        count += len(chunk)
        if len(head) < _HEAD_BYTES:
            head += chunk[: _HEAD_BYTES - len(head)]
        if hasher is not None:
            hasher.update(chunk)
    _trace.count("data.bytes_read", count)
    return head, count, doubt


def _read_head(stream: Iterator[bytes]) -> bytes:
    """The object's first ``_HEAD_BYTES``, then stop pulling.

    Every probe in :func:`_detect_format` reads within that prefix.
    """
    head = b""
    try:
        for chunk in stream:
            head += chunk[: _HEAD_BYTES - len(head)]
            if len(head) >= _HEAD_BYTES:
                break
    finally:
        _close(stream)
    return head


def _close(stream: Iterator[bytes]) -> None:
    """Release a stream this check is done with, rather than leave it to the collector.

    ``_http_stream`` holds an open obstore response; the guard is there as streams may not close.
    """
    close = getattr(stream, "close", None)
    if callable(close):
        close()


def unread(key: str, href: str, exc: OSError) -> DataDefect:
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
        why = f"declared {hasher.name} digest differs from recomputed"
        return [_digest_mismatch(key, why, hasher.digest(), decoded[1])]
    return []


def _digest_mismatch(key: str, why: str, digest: bytes, declared: bytes) -> DataDefect:
    message = f"asset '{key}' file:checksum does not match the bytes ({why})"
    return DataDefect(
        DAT_CHECKSUM,
        Severity.ERROR,
        message,
        key,
        "file:checksum",
        expected=digest.hex(),
        actual=declared.hex(),
    )


def _verify_size(key: str, declared: Any, count: int) -> list[DataDefect]:
    if isinstance(declared, bool) or not isinstance(declared, int):
        return []  # absent or non-integer: PTL-AST-003 owns that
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


def _verify_format(key: str, expected: str | None, head: bytes) -> list[DataDefect]:
    if expected is None:
        return []
    actual = _detect_format(head)
    if actual is None or actual == expected:
        return []
    return [
        DataDefect(
            DAT_FORMAT,
            Severity.ERROR,
            f"asset '{key}' declares {expected} but its bytes are {actual}",
            key,
            "type",
        )
    ]


# --- format probing --------------------------------------------------------


def expected_format(media_type: str) -> str | None:
    lowered = media_type.lower()
    if "parquet" in lowered:
        return "parquet"
    if is_tiff_media_type(media_type, policy="prefix"):
        return "tiff"
    if "pmtiles" in lowered:
        return "pmtiles"
    if lowered.startswith("image/png"):
        return "png"
    if lowered.startswith(("image/jpeg", "image/jpg")):
        return "jpeg"
    return None


def _detect_format(head: bytes) -> str | None:
    if head[:4] == b"PAR1":
        return "parquet"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[: len(PMTILES_MAGIC)] == PMTILES_MAGIC:
        return "pmtiles"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    return None
