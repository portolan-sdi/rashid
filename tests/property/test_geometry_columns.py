"""A column's declared type decides whether its name can mark geometry (formats.md, Tabular)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core._stac import column_geometry
from tests.conftest import CatalogBuilder, default_asset, findings_for

pytestmark = pytest.mark.integration


@st.composite
def _cased(draw: st.DrawFn, text: str) -> str:
    """Names and types match in any case, with space around them."""
    pad = st.sampled_from(["", " "])
    form = draw(st.sampled_from([str.lower, str.upper, str.title]))
    return draw(pad) + form(text) + draw(pad)


_GEOMETRY_NAMES = (
    st.sampled_from(["geometry", "geom", "geography", "geog", "shape"])
    | st.from_regex(r"wkb_[a-z0-9_]{0,8}", fullmatch=True)
).flatmap(_cased)

# Written from each engine's documentation, not from the list in rashid_core.
_ARROW = (
    "string,utf8,large_string,large_utf8,string_view,int8,int16,int32,int64,uint8,uint16,uint32"
    ",uint64,halffloat,float,double,bool,date32,date32[day],date64[ms],time32[s],time64[us]"
    ",timestamp[ns],timestamp[us],timestamp [us],duration[ms],month_day_nano_interval,int96"
)
_PANDAS = (
    "str,string[pyarrow],string[python],float32,float64,datetime64[D],datetime64[ns],timedelta64[h]"
)
_DUCKDB = (
    "boolean,tinyint,smallint,integer,bigint,hugeint,utinyint,usmallint,uinteger,ubigint,real"
    ",date,time,timestamp,timestamp_s,timestamp_ms,timestamp_ns,interval,uuid"
)
_POSTGRES = (
    "text,int2,int4,int8,float4,float8,double precision,numeric,timetz,timestamptz"
    ",timestamp with time zone,timestamp(6) without time zone"
)
_OTHER_SQL = (
    "tinytext,mediumtext,longtext,int unsigned,int(10) unsigned,bigint unsigned,datetime"
    ",varchar2(50),bignumeric,char varying(9)"
)
_ESRI_AND_GDAL = (
    "esriFieldTypeString,esriFieldTypeInteger,esriFieldTypeSmallInteger,esriFieldTypeBigInteger"
    ",esriFieldTypeDouble,esriFieldTypeSingle,esriFieldTypeDate,esriFieldTypeOID,esriFieldTypeGUID"
    ",esriFieldTypeGlobalID,Integer64"
)
_SCALAR_NAMES = ",".join([_ARROW, _PANDAS, _DUCKDB, _POSTGRES, _OTHER_SQL, _ESRI_AND_GDAL]).split(
    ","
)
# Its comma is part of the name.
_SCALAR_NAMES.append("timestamp[ms, tz=America/New_York]")
_SIZED = st.builds(
    "{}({})".format,
    st.sampled_from(["varchar", "char", "nvarchar", "character varying"]),
    st.integers(1, 9999),
) | st.builds(
    "{}({}{}{})".format,
    st.sampled_from(["decimal", "numeric", "decimal128", "decimal256"]),
    st.integers(1, 38),
    st.sampled_from([",", ", "]),
    st.integers(0, 10),
)
_PLAIN_TYPES = st.sampled_from(_SCALAR_NAMES) | _SIZED
_ENUMS = st.lists(
    st.sampled_from(["county", "city (urban)", "geometry", "a, b", ""]), min_size=1, max_size=3
).map(lambda labels: "enum({})".format(", ".join(f"'{label}'" for label in labels)))


def _dictionary(values: st.SearchStrategy[str]) -> st.SearchStrategy[str]:
    """Arrow's spelling of a dictionary-encoded column."""
    return st.builds(
        "dictionary<values={}, indices={}, ordered=0>".format,
        values,
        st.sampled_from(["int8", "int32"]),
    )


_SCALAR_TYPES = (_PLAIN_TYPES | _ENUMS | _dictionary(_PLAIN_TYPES)).flatmap(_cased)

# Every name below contains a scalar type name, or builds on one, and can still hold geometry.
_NEAR_SCALARS = ["linestring", "multilinestring", "point", "interval_tree", "binary (string)"]
_NEAR_SCALARS += ["json", "object", "esriFieldTypeGeometry", "esriFieldTypeBlob", "int unsigned[]"]
_NESTED = st.builds(
    str.format,
    st.sampled_from(
        ["{}[]", "{}[2]", "list<element: {}>", "struct<x: {}, y: {}>", "struct(x {}, y {})"]
    ),
    *[st.sampled_from(["double", "float64", "string", "decimal(10, 2)", "date32"])] * 2,
)
_BYTES = ["binary", "large_binary", "varbinary(50)", "byte_array", "blob", "bytes", "wkb"]
_GEOMETRY_TYPES = ["geometry", "geography", "geometry(Point, 4326)", "string (geometry)"]
_HOLDS_GEOMETRY = st.sampled_from(_NEAR_SCALARS + _BYTES + _GEOMETRY_TYPES) | _NESTED
_CAPABLE_TYPES = (_HOLDS_GEOMETRY | _dictionary(_HOLDS_GEOMETRY)).flatmap(_cased) | st.none()

_ATTRIBUTES = st.lists(
    st.fixed_dictionaries({"name": st.sampled_from(["id", "area"]), "type": _SCALAR_TYPES}),
    max_size=2,
)


def _column(name: str, column_type: str | None) -> dict[str, Any]:
    return {"name": name} if column_type is None else {"name": name, "type": column_type}


@given(st.lists(st.tuples(_GEOMETRY_NAMES, _SCALAR_TYPES), min_size=1, max_size=3), _ATTRIBUTES)
def test_a_scalar_column_never_marks_geometry(
    named: list[tuple[str, str]], others: list[dict[str, Any]]
) -> None:
    assert column_geometry([*others, *(_column(*entry) for entry in named)]) is False


@pytest.mark.parametrize("column_type", _SCALAR_NAMES)
def test_each_documented_scalar_type_never_marks_geometry(column_type: str) -> None:
    """Random draws can miss one name of a long list, so each name also has its own case."""
    assert column_geometry([_column("geography", column_type)]) is False


@given(_GEOMETRY_NAMES, _CAPABLE_TYPES, _ATTRIBUTES)
def test_a_geometry_name_counts_unless_its_type_is_scalar(
    name: str, column_type: str | None, others: list[dict[str, Any]]
) -> None:
    assert column_geometry([*others, _column(name, column_type)]) is True


@given(_GEOMETRY_NAMES, _SCALAR_TYPES)
def test_a_tabular_collection_with_a_geometry_name_is_clean(name: str, column_type: str) -> None:
    """A table whose only geometry-like column is scalar owes no thumbnail."""
    asset = default_asset()
    asset["table:columns"] = [{"name": name, "type": column_type, "description": "Area type."}]
    with tempfile.TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp) / "catalog")
        catalog.collection("health", assets={"data": asset})
        report = validate(catalog.write(), options=ValidationOptions(data=False))
    assert findings_for(report, "PTL-VIZ-001") == []
    assert report.findings == []
