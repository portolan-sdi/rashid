"""Multihash well-formedness checking (https://github.com/multiformats/multihash).

It checks only that a string decodes as one; digest verification is the data pass's job.
"""

from __future__ import annotations

# Hash-function code from the multiformats table. Portolan tooling writes
# sha2-256. The decoder accepts whatever code a producer used.
SHA2_256 = 0x12
# A varint past 64 bits is implausibly large: corrupt input.
_MAX_SHIFT = 63


def _write_varint(value: int) -> bytes:
    """Encode a non-negative int as an unsigned varint."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | 0x80 if value else byte)
        if not value:
            return bytes(out)


def _read_varint(data: bytes, offset: int) -> tuple[int, int] | None:
    """Decode an unsigned varint at ``offset``; return (value, next_offset)."""
    value = 0
    shift = 0
    while offset < len(data):
        byte = data[offset]
        value |= (byte & 0x7F) << shift
        offset += 1
        if not byte & 0x80:
            return value, offset
        shift += 7
        if shift > _MAX_SHIFT:
            return None
    return None  # ran out of bytes mid-varint


def decode_multihash(value: object) -> tuple[int, bytes] | None:
    """Decode a hex multihash into ``(hash-function code, digest bytes)``, e.g. ``0x12`` sha2-256.

    None when ``value`` is not a hex string that decodes as a complete multihash.
    """
    # fromhex skips white space, and a hex string has none.
    if not isinstance(value, str) or not value.isalnum():
        return None
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        return None
    decoded = _read_varint(raw, 0)
    if decoded is None:
        return None
    code, offset = decoded
    decoded = _read_varint(raw, offset)
    if decoded is None:
        return None
    length, offset = decoded
    digest = raw[offset:]
    if length <= 0 or len(digest) != length:
        return None
    return code, digest


def encode_multihash(code: int, digest: bytes) -> str:
    """Encode a hash-function code and digest as a hex multihash, the inverse of decode.

    Raises ValueError for a negative ``code`` or empty ``digest``, which would not decode again.
    """
    if code < 0:
        raise ValueError(f"hash-function code must be non-negative, got {code}")
    if not digest:
        raise ValueError("digest is empty")
    return (_write_varint(code) + _write_varint(len(digest)) + digest).hex()


def is_well_formed_multihash(value: object) -> bool:
    """True when ``value`` is a hex string decoding as a complete multihash."""
    return decode_multihash(value) is not None
