"""The digests that a host states for a whole object, from the headers of a HEAD."""

from __future__ import annotations

import base64
import binascii
import re

from rashid_core._store import is_compressed

# What to send to get the digests: S3's own switch, and RFC 9530's preference list.
WANT_DIGEST = {
    "x-amz-checksum-mode": "ENABLED",
    "Want-Repr-Digest": "sha-256=10, sha-512=5",
}

# Name in a header -> multihash function code and digest length. An ETag is never a digest.
_AMZ = {"x-amz-checksum-sha256": (0x12, 32), "x-amz-checksum-sha512": (0x13, 64)}
_REPR = {"sha-256": (0x12, 32), "sha-512": (0x13, 64)}

# One member of a Repr-Digest. rashid defers on any other member, and on parameters.
_MEMBER = re.compile(r"[ \t]*(sha-256|sha-512)=:([A-Za-z0-9+/=]+):[ \t]*")


def server_digests(headers: dict[str, str]) -> dict[int, bytes]:
    """Each digest of the whole object, by multihash code; none that two headers disagree on."""
    if is_compressed(headers.get("content-encoding", "")) or "content-range" in headers:
        return {}
    stated = _amz_digests(headers)
    if "repr-digest" in headers:
        plain = _repr_digests(headers["repr-digest"])
        stated = [*stated, *plain] if plain else []  # it can contradict the other header
    found: dict[int, set[bytes]] = {}
    for code, digest in stated:
        found.setdefault(code, set()).add(digest)
    return {code: digests.pop() for code, digests in found.items() if len(digests) == 1}


def _amz_digests(headers: dict[str, str]) -> list[tuple[int, bytes]]:
    """S3's checksums. One of a multipart upload can be COMPOSITE: a digest of the part digests."""
    if headers.get("x-amz-checksum-type", "FULL_OBJECT").strip().upper() != "FULL_OBJECT":
        return []
    return [
        (code, digest)
        for name, (code, length) in _AMZ.items()
        if (digest := _decode(headers.get(name, ""))) is not None and len(digest) == length
    ]


def _repr_digests(field: str) -> list[tuple[int, bytes]]:
    """The digests of a Repr-Digest, or none when a member is not a plain SHA-256 or SHA-512."""
    found = []
    for member in map(_MEMBER.fullmatch, field.split(",")):
        code, length = _REPR[member[1]] if member else (0, 0)
        digest = _decode(member[2]) if member else None
        if digest is None or len(digest) != length:
            return []
        found.append((code, digest))
    return found


def _decode(text: str) -> bytes | None:
    """The bytes of strict base64. A part count such as ``-3`` is not base64."""
    try:
        return base64.b64decode(text.strip(), validate=True)
    except (binascii.Error, ValueError):
        return None
