"""The compression codecs in a Parquet footer, read from its bytes.

pyarrow ends the process when it reads an unknown codec or an inconsistent column chunk.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from itertools import repeat
from typing import Any

# Type numbers of the Thrift compact protocol.
# https://github.com/apache/thrift/blob/master/doc/specs/thrift-compact-protocol.md
_TRUE, _FALSE, _BYTE, _I16, _I32, _I64, _DOUBLE, _BINARY, _LIST = range(1, 10)
_STRUCT = 12
_FIXED = {_BYTE: 1, _DOUBLE: 8}
_LONG_LIST = 15
_CONTINUES = 0x80

# Field numbers of parquet.thrift.
_ROW_GROUPS = 4  # FileMetaData
_COLUMNS, _NUM_ROWS = 1, 3  # RowGroup
_META_DATA = 3  # ColumnChunk
_CODEC = 4  # ColumnMetaData
_UNCOMPRESSED = 0


def is_uncompressed(footer: bytes) -> bool:
    """Whether no column chunk that holds rows has a codec (PORTO-FMT-005).

    The chunk sizes cannot tell: they are also equal when a codec saves nothing.
    """
    found = False
    try:
        for group in _row_groups(io.BytesIO(footer)):
            for chunk in group[_COLUMNS] if group[_NUM_ROWS] else ():
                if chunk[_META_DATA][_CODEC] != _UNCOMPRESSED:
                    return False
                found = True
    except (EOFError, LookupError, TypeError, OverflowError, RecursionError):
        return False  # a footer that does not follow the format proves nothing
    return found


def _row_groups(stream: io.BytesIO) -> Iterator[Any]:
    for field, kind in _fields(stream):
        if field == _ROW_GROUPS and kind == _LIST:
            for item in _items(stream):
                yield _value(stream, item)
        else:
            _value(stream, kind)


def _take(stream: io.BytesIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def _varint(stream: io.BytesIO) -> int:
    value = shift = 0
    while (byte := _take(stream, 1)[0]) >= _CONTINUES:
        value |= (byte - _CONTINUES) << shift
        shift += 7
    return value | byte << shift


def _integer(stream: io.BytesIO) -> int:
    value = _varint(stream)
    return (value >> 1) ^ -(value & 1)


def _fields(stream: io.BytesIO) -> Iterator[tuple[int, int]]:
    """The number and type of each field of a struct. The caller reads each value in turn."""
    field = 0
    while head := _take(stream, 1)[0]:
        delta = head >> 4
        field = field + delta if delta else _integer(stream)
        yield field, head & 0x0F


def _items(stream: io.BytesIO) -> Iterator[int]:
    """The type of each item of a list. The caller reads each item in turn."""
    head = _take(stream, 1)[0]
    size, kind = head >> 4, head & 0x0F
    # A boolean in a list has a byte of its own.
    yield from repeat(
        _BYTE if kind in {_TRUE, _FALSE} else kind,
        _varint(stream) if size == _LONG_LIST else size,
    )


def _value(stream: io.BytesIO, kind: int) -> Any:
    """One value of a type that a Parquet footer uses."""
    if kind in {_TRUE, _FALSE}:
        return kind == _TRUE  # the type of a field holds its boolean
    if kind in {_I16, _I32, _I64}:
        return _integer(stream)
    if kind == _LIST:
        return [_value(stream, item) for item in _items(stream)]
    if kind == _STRUCT:
        return {field: _value(stream, inner) for field, inner in _fields(stream)}
    return _take(stream, _varint(stream) if kind == _BINARY else _FIXED[kind])
