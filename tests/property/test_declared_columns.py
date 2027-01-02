"""The declared columns against the files (PTL-DAT-025), and the files against each other (031)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.ids import DAT_COLUMN_CLASH, DAT_COLUMN_SCHEMA
from rashid_core.model import Finding
from tests.conftest import CatalogBuilder, findings_for, table_columns

_TYPES = [
    pa.string(),
    pa.large_string(),
    pa.int8(),
    pa.int64(),
    pa.uint32(),
    pa.float16(),
    pa.float32(),
    pa.float64(),
    pa.decimal128(12, 3),
    pa.decimal128(12, 0),
    pa.bool_(),
    pa.date32(),
    pa.time64("us"),
    pa.timestamp("us"),
    pa.timestamp("ms", tz="Europe/Lisbon"),
    pa.duration("ns"),
    pa.binary(),
    pa.list_(pa.int64()),
    pa.struct([("x", pa.float64())]),
    pa.dictionary(pa.int32(), pa.string()),
]
_names = st.text(st.characters(codec="utf-8", exclude_characters="\0"), min_size=1, max_size=8)
_schemas = st.dictionaries(_names, st.sampled_from(_TYPES), min_size=1, max_size=6)


def _report(
    files: list[dict[str, Any]], columns: list[dict[str, str]], rule_id: str
) -> list[Finding]:
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        names = [f"{index}.parquet" for index in range(len(files))]
        entries = {
            n: {"href": f"./{n}", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]} for n in names
        }
        catalog.collection("roads", assets=entries, **table_columns(columns))
        catalog.write()
        for name, types in zip(names, files, strict=True):
            table = pa.table({c: pa.array([None], type=t) for c, t in types.items()})
            pq.write_table(table, Path(tmp) / "roads" / name)
        return findings_for(validate(Path(tmp)), rule_id)


def _count(files: list[dict[str, Any]], columns: list[dict[str, str]]) -> int:
    return len(_report(files, columns, DAT_COLUMN_SCHEMA))


def _list(files: list[dict[str, Any]]) -> list[dict[str, str]]:
    union = {name: str(dtype) for types in files for name, dtype in types.items()}
    return [{"name": n, "type": t, "description": "A column."} for n, t in union.items()]


@given(schema=_schemas, split=st.integers(1, 3))
def test_the_union_of_the_files_gives_no_finding(schema: dict[str, Any], split: int) -> None:
    items = list(schema.items())
    files = [dict(items[start::split]) for start in range(min(split, len(items)))]
    assert _count(files, _list(files)) == 0


@given(schema=_schemas, data=st.data())
def test_a_dropped_or_added_name_gives_one_finding(
    schema: dict[str, Any], data: st.DataObject
) -> None:
    columns = _list([schema])
    dropped = data.draw(st.integers(0, len(columns) - 1))
    # A dotted name such as "a.b" also declares its struct "a".
    others = [c["name"] for c in columns if c is not columns[dropped]]
    name = columns[dropped]["name"]
    field = pa.types.is_nested(schema[name]) and any(n.startswith(f"{name}.") for n in others)
    expected = int(not field)
    assert _count([schema], columns[:dropped] + columns[dropped + 1 :]) == expected
    added = data.draw(_names.filter(lambda n: n not in schema and "." not in n))
    assert _count([schema], [*columns, {"name": added, "description": "Absent."}]) == 1


def _kind(dtype: Any) -> str | None:
    """Text, number, boolean, or time; None for a type that clashes with nothing."""
    if pa.types.is_dictionary(dtype):
        return _kind(dtype.value_type)
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        return "number"
    if pa.types.is_boolean(dtype):
        return "boolean"
    if pa.types.is_temporal(dtype):
        return "time"
    return "text" if pa.types.is_string(dtype) or pa.types.is_large_string(dtype) else None


_tables = st.dictionaries(st.sampled_from(["id", "a/b", "geometry"]), st.sampled_from(_TYPES))


@given(files=st.lists(_tables.filter(bool), min_size=1, max_size=4))
def test_one_finding_for_each_name_with_two_kinds(files: list[dict[str, Any]]) -> None:
    kinds: dict[str, set[str]] = {}
    for types in files:
        for name, dtype in types.items():
            kinds.setdefault(name, set()).update({_kind(dtype)} - {None})  # type: ignore[arg-type]
    found = _report(files, _list(files), DAT_COLUMN_CLASH)
    assert sorted(finding.message.split("'")[1] for finding in found) == sorted(
        name for name, held in kinds.items() if len(held) > 1
    )
