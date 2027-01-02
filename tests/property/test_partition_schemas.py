"""PTL-DAT-014 compares Parquet types, so the Arrow type that a writer used makes no difference."""

from __future__ import annotations

import decimal
import json
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any
from unittest import mock

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
from hypothesis import given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data.formats.partitions import _logical_type, check_partitions
from rashid_core.data.reader import FilesystemHttpReader
from rashid_core.ids import DAT_PARTITION_SCHEMA
from tests.integration import _data_assets as assets

#: Arrow types that one Parquet type stores, and a value that each can hold.
_FORMS: dict[str, tuple[Any, list[pa.DataType]]] = {
    "text": (
        "x",
        [
            pa.string(),
            pa.large_string(),
            pa.string_view(),
            pa.dictionary(pa.int32(), pa.string()),
        ],
    ),
    "bytes": (b"x", [pa.binary(), pa.large_binary(), pa.binary_view()]),
    "bytes of one length": (b"xy", [pa.binary(2)]),
    "another length": (b"xyz", [pa.binary(3)]),
    "int8": (1, [pa.int8()]),
    "int32": (1, [pa.int32()]),
    "uint32": (1, [pa.uint32()]),
    "int64": (1, [pa.int64(), pa.duration("s"), pa.duration("us")]),
    "float": (1.5, [pa.float32()]),
    "double": (1.5, [pa.float64()]),
    "date": (0, [pa.date32(), pa.date64()]),
    "local ms": (0, [pa.timestamp("s"), pa.timestamp("ms")]),
    "local us": (0, [pa.timestamp("us")]),
    "utc us": (0, [pa.timestamp("us", tz="UTC"), pa.timestamp("us", tz="Europe/Paris")]),
    "decimal": (decimal.Decimal("1.5"), [pa.decimal128(5, 1)]),
    "finer decimal": (decimal.Decimal("1.5"), [pa.decimal128(5, 2)]),
    "null": (None, [pa.null()]),
}
_LISTS: list[Any] = [pa.list_, pa.large_list, pa.list_view]


@st.composite
def _stored(draw: st.DrawFn, family: str, shape: str) -> Any:
    """One value of the family in one of its Arrow types, plain or nested."""
    value, kinds = _FORMS[family]
    leaf = draw(st.sampled_from(kinds))
    if shape == "list":
        return pa.array([[value]], draw(st.sampled_from(_LISTS))(leaf))
    if shape == "struct":
        return pa.array([{"a": value, "n": 1}], pa.struct({"a": leaf, "n": pa.int64()}))
    return pa.array([value], leaf)


def _differences(*tables: tuple[pa.Table, dict[str, Any]]) -> tuple[list[str], list[Any]]:
    """The schema findings for one partition file per table, and the Parquet schemas."""
    with tempfile.TemporaryDirectory() as tmp:
        schemas = []
        for index, (table, options) in enumerate(tables):
            path = Path(tmp) / f"{index}.parquet"
            pq.write_table(table, path, **options)
            with pq.ParquetFile(path) as parquet:
                schemas.append(parquet.schema)
        return _schema_findings(Path(tmp)), schemas


def _schema_findings(folder: Path) -> list[str]:
    node = Node(
        PurePosixPath("collection.json"),
        folder / "collection.json",
        "collection",
        "parts",
        {"partition:glob": "./*.parquet"},
    )
    reader = FilesystemHttpReader(CatalogGraph(folder))
    collection, _files = check_partitions(node, reader)
    return [d.message for d in collection if d.rule_id == DAT_PARTITION_SCHEMA]


_FAMILIES = st.sampled_from(sorted(_FORMS))
_COLUMNS = st.lists(
    st.tuples(_FAMILIES, st.sampled_from(["plain", "list", "struct"])), min_size=1, max_size=4
)


@given(_COLUMNS, st.data())
def test_partitions_agree_exactly_when_their_parquet_types_agree(
    columns: list[tuple[str, str]], data: st.DataObject
) -> None:
    changed = data.draw(st.none() | st.tuples(st.integers(0, len(columns) - 1), _FAMILIES))
    tables = []
    for second in (False, True):
        arrays = {}
        for index, (family, shape) in enumerate(columns):
            other = second and changed is not None and changed[0] == index
            drawn = _stored(changed[1] if other and changed else family, shape)
            arrays[f"c.{index}"] = data.draw(drawn)
        tables.append((pa.table(arrays), {"store_schema": data.draw(st.booleans())}))
    found, (first, other_schema) = _differences(*tables)
    differs = changed is not None and columns[changed[0]][0] != changed[1]
    assert first.equals(other_schema) is not differs  # pyarrow's own comparison of the files
    assert len(found) == differs
    if changed is not None and differs:
        assert f"column 'c.{changed[0]}' is " in found[0]


@pytest.mark.parametrize("kind", _FORMS["text"][1], ids=str)
def test_text_columns_of_any_arrow_type_agree(kind: pa.DataType) -> None:
    other = pa.table({"a": pa.array(["x"], kind)})
    assert _differences((pa.table({"a": ["x"]}), {}), (other, {}))[0] == []


def test_a_difference_that_arrow_does_not_show_names_the_parquet_types() -> None:
    table = pa.table({"a": pa.array([decimal.Decimal("1.5")], pa.decimal128(5, 1))})
    (message,), _ = _differences((table, {}), (table, {"store_decimal_as_integer": True}))
    assert message.endswith(
        "column 'a' is INT32 Decimal(5, 1), expected FIXED_LEN_BYTE_ARRAY(3) Decimal(5, 1)"
    )


def test_a_native_geometry_column_is_not_a_binary_column(tmp_path: Path) -> None:
    """Both have the Arrow type binary when no extension type is registered."""
    assets.write_native_geoparquet(tmp_path / "a.parquet")
    with pq.ParquetFile(tmp_path / "a.parquet") as parquet:
        table = parquet.read()
    wkb = pa.array([b""] * table.num_rows)
    pq.write_table(table.set_column(0, "geometry", wkb), tmp_path / "b.parquet")
    (message,) = _schema_findings(tmp_path)
    assert "column 'geometry' is " in message


@pytest.mark.parametrize(
    ("one", "other", "same"),
    [
        # DuckDB annotates a plain integer, and pyarrow does not.
        ({"Type": "Int", "bitWidth": 32, "isSigned": True}, {"Type": "None"}, True),
        ({"Type": "Int", "bitWidth": 32, "isSigned": False}, {"Type": "None"}, False),
        ({"Type": "Int", "bitWidth": 16, "isSigned": True}, {"Type": "None"}, False),
        (
            {"Type": "Timestamp", "timeUnit": "ms", "is_from_converted_type": True},
            {"Type": "Timestamp", "timeUnit": "ms", "is_from_converted_type": False},
            True,
        ),
    ],
)
def test_two_annotations_of_one_type_agree(
    one: dict[str, Any], other: dict[str, Any], same: bool
) -> None:
    first, second = (
        _logical_type(mock.Mock(**{"to_json.return_value": json.dumps(fields)}))
        for fields in (one, other)
    )
    assert (first == second) is same
