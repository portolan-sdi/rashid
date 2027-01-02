"""One column name with different kinds of type in the tables of a collection (PTL-DAT-031)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.ids import DAT_COLUMN_CLASH
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for, table_columns

pytestmark = pytest.mark.integration


def _asset(name: str, **fields: Any) -> dict[str, Any]:
    return {"href": f"./{name}.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"], **fields}


def _clashes(
    root: Path, tables: dict[str, dict[str, Any]], assets: dict[str, dict[str, Any]] | None = None
) -> list[Finding]:
    """The findings for a collection with one Parquet asset for each table."""
    catalog = CatalogBuilder(root)
    catalog.collection("crosswalks", assets={**{n: _asset(n) for n in tables}, **(assets or {})})
    catalog.write()
    for name, columns in tables.items():
        pq.write_table(pa.table(columns), root / "crosswalks" / f"{name}.parquet")
    return findings_for(validate(root), DAT_COLUMN_CLASH)


def test_a_key_that_is_text_in_one_table_and_a_number_in_another(tmp_path: Path) -> None:
    """The case of the us-census crosswalks."""
    tables: dict[str, dict[str, Any]] = {
        "ua-cousub20": {"oid_ua_20": ["1"], "namelsad": ["a"]},
        "ua-county20": {"oid_ua_20": [1], "namelsad": ["a"]},
    }
    (finding,) = _clashes(tmp_path, tables)
    assert (finding.severity, finding.object_id) == (Severity.INFO, "crosswalks")
    assert finding.json_pointer == "/assets"
    assert finding.message == (
        "column 'oid_ua_20' has different types in the tables of this collection: string in"
        " 'ua-cousub20'; int64 in 'ua-county20'. A join or a union on it may need a cast"
    )


@pytest.mark.parametrize(
    ("first", "second", "count"),
    [
        (pa.array([1], pa.int32()), pa.array([1], pa.int64()), 0),
        (pa.array([1]), pa.array([1.5]), 0),
        (pa.array([1]), pa.array([Decimal("1.5")]), 0),
        (pa.array(["a"]), pa.array(["a"], pa.large_string()), 0),
        (pa.array(["a"]), pa.array(["a"]).dictionary_encode(), 0),
        (pa.array([b""]), pa.array(["a"]), 0),
        (pa.array([b""]), pa.array([1]), 0),
        (pa.array([None]), pa.array([1]), 0),
        (pa.array([[1]]), pa.array([1]), 0),
        (pa.array([date(2024, 1, 1)]), pa.array([0], pa.timestamp("us")), 0),
        (pa.array([date(2024, 1, 1)]), pa.array(["2024-01-01"]), 1),
        (pa.array([date(2024, 1, 1)]), pa.array([20240101]), 1),
        (pa.array([True]), pa.array(["true"]), 1),
        (pa.array([Decimal("1.5")]), pa.array(["1.5"]), 1),
    ],
)
def test_only_another_kind_of_type_counts(
    tmp_path: Path, first: Any, second: Any, count: int
) -> None:
    assert len(_clashes(tmp_path, {"a": {"x": first}, "b": {"x": second}})) == count


def test_a_long_list_of_tables_is_cut(tmp_path: Path) -> None:
    tables: dict[str, dict[str, Any]] = {f"t{i}": {"x": [i]} for i in range(7)}
    (finding,) = _clashes(tmp_path, {**tables, "text": {"x": ["a"]}})
    assert "int64 in 't0', 't1', 't2', 't3', 't4', and 2 more; string in 'text'" in finding.message


@pytest.mark.parametrize(
    ("fields", "count"),
    [({}, 1), ({"roles": ["source"]}, 0), ({"roles": ["visual"]}, 0), ({"type": "text/csv"}, 0)],
)
def test_a_table_that_is_not_read_counts_with_its_declared_types(
    tmp_path: Path, fields: dict[str, Any], count: int
) -> None:
    columns = table_columns([{"name": "x", "type": "string", "description": "The x."}])
    absent = _asset("absent", **{**columns, **fields})
    assert len(_clashes(tmp_path, {"a": {"x": [1]}}, {"absent": absent})) == count


def test_the_file_counts_before_its_declared_types(tmp_path: Path) -> None:
    columns = table_columns([{"name": "x", "type": "string", "description": "The x."}])
    assert (
        _clashes(tmp_path, {"a": {"x": [1]}, "b": {"x": [2]}}, {"b": _asset("b", **columns)}) == []
    )
