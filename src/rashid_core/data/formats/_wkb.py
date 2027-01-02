"""WKB decoding that a crafted file cannot use to end the process."""

from __future__ import annotations

import struct
from typing import Any, Literal

import numpy as np
import shapely

# GEOS recurses for each level of a collection, and a thread of macOS has a stack of 512 KB. 1,000
# levels overflow that stack, and 25,000 overflow one of 8 MB.
_MAX_LEVELS = 500
_HEADER = 9  # the byte order, the type, and the count
_POINT, _POLYGON = 1, 3
_LINES = frozenset({2, 8})  # a line and a circular string
# GEOS reads each part of these as any geometry, and looks at its type after that.
_NESTED = frozenset({4, 5, 6, 7, 9, 10, 11, 12})


def from_wkb(values: Any, *, on_invalid: Literal["raise", "ignore"]) -> Any:
    """``shapely.from_wkb`` of an array, where a value with too many levels is invalid."""
    deep = [index for index, value in enumerate(values) if value and _is_unsafe(value)]
    if deep:
        if on_invalid == "raise":
            raise ValueError(f"a geometry is not valid WKB of at most {_MAX_LEVELS} levels")
        values = np.array(values, dtype=object)
        values[deep] = None
    return shapely.from_wkb(values, on_invalid=on_invalid)


def _is_unsafe(value: bytes | str) -> bool:
    """Whether a long value has too many levels, or a header that is not valid WKB."""
    if len(value) <= _HEADER * _MAX_LEVELS:
        return False
    try:
        if isinstance(value, str) or value[:1] == b"0":  # shapely reads this as hexadecimal
            value = bytes.fromhex(value if isinstance(value, str) else value.decode("ascii"))
        return _levels_exceed(value)
    except (struct.error, ValueError):
        return True


def _levels_exceed(value: bytes) -> bool:
    """Read the headers as GEOS does, without recursion. An unknown one raises ValueError."""
    left = [1]  # for each open level, the parts that are still to read
    at = 0
    while left:
        if not left[-1]:
            left.pop()
            continue
        left[-1] -= 1
        order = "><"[value[at]] if value[at : at + 1] in {b"\0", b"\1"} else ""
        if not order:
            raise ValueError("unknown byte order")
        (code,) = struct.unpack_from(f"{order}I", value, at + 1)
        kind, variant = (code & 0xFFFF) % 1000, (code & 0xFFFF) // 1000
        sides = 2 + bool(code & 0x80000000 or variant in {1, 3})
        sides += bool(code & 0x40000000 or variant in {2, 3})
        at += 9 if code & 0x20000000 else 5  # the flag says that an SRID follows
        if kind == _POINT:
            at += 8 * sides
            continue
        (count,) = struct.unpack_from(f"{order}I", value, at)
        at += 4
        if kind in _LINES:
            at += 8 * sides * count
        elif kind == _POLYGON:
            for _ in range(count):
                (length,) = struct.unpack_from(f"{order}I", value, at)
                at += 4 + 8 * sides * length
        elif kind in _NESTED:
            left.append(count)
            if len(left) > _MAX_LEVELS:
                return True
        else:
            raise ValueError("unknown geometry type")
    return False
