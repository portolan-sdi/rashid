"""The column chunks and the key-value metadata in a Parquet footer, read from its bytes.

pyarrow ends the process on an unknown codec or a bad column chunk, and hides a repeated key.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from itertools import repeat
from typing import Any

# Type numbers of the Thrift compact protocol.
# https://github.com/apache/thrift/blob/master/doc/specs/thrift-compact-protocol.md
_TRUE, _FALSE, _BYTE, _I16, _I32, _I64, _DOUBLE, _BINARY, _LIST, _SET = range(1, 11)
_STRUCT = 12
_FIXED = {_BYTE: 1, _DOUBLE: 8}
_LONG_LIST = 15
_CONTINUES = 0x80
_FIELD_LIMIT = 1 << 15

# Field numbers of parquet.thrift.
_ROW_GROUPS, _KEY_VALUES = 4, 5  # FileMetaData
_KEY, _KEY_VALUE = 1, 2  # KeyValue
_COLUMNS, _NUM_ROWS = 1, 3  # RowGroup
_META_DATA, _CRYPTO = 3, 8  # ColumnChunk
_TYPE, _CODEC, _STATISTICS, _SIZE_STATISTICS = 1, 4, 12, 16  # ColumnMetaData
_BOUNDS = (1, 2, 5, 6)  # Statistics: max, min, max_value, min_value
_BYTE_ARRAY_BYTES, _REPETITION_LEVELS, _DEFINITION_LEVELS = 1, 2, 3  # SizeStatistics
_UNCOMPRESSED = 0
# The Type enum in order, with the width of each fixed-width type.
_WIDTHS = {"BOOLEAN": 1, "INT32": 4, "INT64": 8, "INT96": 12, "FLOAT": 4, "DOUBLE": 8}
_PHYSICAL_TYPES = (*_WIDTHS, "BYTE_ARRAY", "FIXED_LEN_BYTE_ARRAY")


class UnsafeFooterError(ValueError):
    """pyarrow would end the process when it reads the columns of this file."""


class _Leaf:
    """What the schema says about one column. pyarrow finds it slowly, so each is read once."""

    def __init__(self, column: Any) -> None:
        self.path = column.path
        self.kind = column.physical_type
        fixed = self.kind == "FIXED_LEN_BYTE_ARRAY"
        self.width = column.length if fixed else _WIDTHS.get(self.kind, 0)
        self.levels = {
            _REPETITION_LEVELS: column.max_repetition_level + 1,
            _DEFINITION_LEVELS: column.max_definition_level + 1,
        }

    def problem(self, chunk: Any) -> str | None:
        """Why pyarrow ends the process when it reads this column chunk or its statistics."""
        if _CRYPTO in chunk:
            return "is encrypted"
        meta = chunk[_META_DATA]
        if meta[_TYPE] != _PHYSICAL_TYPES.index(self.kind):
            return f"has a data type that is not the {self.kind} of the schema"
        bounds = meta.get(_STATISTICS, {})
        if any(len(bounds[field]) < self.width for field in _BOUNDS if field in bounds):
            return f"has a statistic that is too short for the type {self.kind}"
        sizes = meta.get(_SIZE_STATISTICS, {})
        for field, size in self.levels.items():
            # pyarrow reads numbers there whatever the item type is.
            counts = sizes.get(field) or [0] * size
            if len(counts) != size or not all(isinstance(count, int) for count in counts):
                return "has a level histogram of the wrong size"
        if _BYTE_ARRAY_BYTES in sizes and self.kind != "BYTE_ARRAY":
            return f"has a byte array size for the type {self.kind}"
        return None


def is_uncompressed(footer: bytes, metadata: Any) -> bool:
    """Whether no column chunk that holds rows has a codec (PORTO-FMT-005).

    ``UnsafeFooterError`` when pyarrow would abort. Chunk sizes can be equal with a codec too.
    """
    codecs = set()
    groups = 0
    try:
        schema = metadata.schema
        leaves = [_Leaf(schema.column(i)) for i in range(len(schema))]
        stream = io.BytesIO(footer)
        for group in _listed(stream, _ROW_GROUPS):
            groups += 1
            for leaf, chunk in zip(leaves, group[_COLUMNS], strict=True):
                if problem := leaf.problem(chunk):
                    raise UnsafeFooterError(f"column '{leaf.path}' {problem}")
                if group[_NUM_ROWS]:
                    codecs.add(chunk[_META_DATA][_CODEC])
        if (groups, stream.tell()) != (metadata.num_row_groups, metadata.serialized_size):
            raise ValueError("pyarrow read other values")
    except UnsafeFooterError:
        raise
    except Exception as exc:
        raise UnsafeFooterError("the Parquet footer is malformed") from exc
    return codecs == {_UNCOMPRESSED}


def key_values(footer: bytes, key: bytes) -> list[bytes | None]:
    """Each value that the file metadata gives for ``key``, of a footer that is well formed."""
    return [
        entry.get(_KEY_VALUE)
        for entry in _listed(io.BytesIO(footer), _KEY_VALUES)
        if entry.get(_KEY) == key
    ]


def _listed(stream: io.BytesIO, wanted: int) -> Iterator[Any]:
    """The items of the list in field ``wanted`` of the file metadata, read to its end."""
    for field, kind in _fields(stream):
        if field == wanted and kind == _LIST:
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
    seen = set()
    while head := _take(stream, 1)[0]:
        delta = head >> 4
        field = field + delta if delta else _integer(stream)
        # pyarrow can use another one of two values. It keeps only 16 bits of the number.
        if field in seen or not 0 < field < _FIELD_LIMIT:
            raise ValueError("a field number is not valid")
        seen.add(field)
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
    if kind in {_LIST, _SET}:
        return [_value(stream, item) for item in _items(stream)]
    if kind == _STRUCT:
        return {field: _value(stream, inner) for field, inner in _fields(stream)}
    return _take(stream, _varint(stream) if kind == _BINARY else _FIXED[kind])
