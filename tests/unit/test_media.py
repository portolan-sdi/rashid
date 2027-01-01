"""Media types and STAC geometry helpers."""

from __future__ import annotations

from typing import Any

import pytest

from rashid_core._media import media_type_essence
from rashid_core._stac import column_geometry, names_a_geometry_column

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("value", "essence"),
    [
        ("text/html", "text/html"),
        ("Text/HTML; charset=utf-8", "text/html"),
        (" application/json ;profile=x", "application/json"),
        (None, None),
        (3, None),
    ],
)
def test_media_type_essence(value: object, essence: str | None) -> None:
    assert media_type_essence(value) == essence


@pytest.mark.parametrize(
    ("columns", "found"),
    [
        ([{"name": "geography"}], True),
        ([{"name": "GEOG"}], True),
        ([{"name": "shape", "type": "GEOGRAPHY(OGC:CRS84)"}], True),
        ([{"name": "geom"}], True),
        ([{"name": "geographic_region", "type": "string"}], False),
        # Esri and GDAL/OGR default geometry column names.
        ([{"name": "Shape", "type": "binary"}], True),
        ([{"name": "wkb_geometry", "type": "binary"}], True),
        ([{"name": "WKB_GEOM"}], True),
        ([{"name": "shape_area", "type": "double"}], False),
        ([{"name": "footprint", "type": "binary"}], False),
        # A scalar type cannot hold geometry, whatever the column is called.
        ([{"name": "geography", "type": "string"}], False),
        ([{"name": "Geometry", "type": "VARCHAR(50)"}], False),
        ([{"name": "shape", "type": " character  varying (50) "}], False),
        ([{"name": "geom", "type": "decimal128(10, 2)"}], False),
        ([{"name": "geom", "type": "double precision"}], False),
        ([{"name": "geog", "type": "timestamp[us, tz=UTC]"}], False),
        ([{"name": "geog", "type": "timestamp(6) with time zone"}], False),
        ([{"name": "wkb_text", "type": "utf8"}], False),
        ([{"name": "geog", "type": "datetime64[D]"}], False),
        ([{"name": "geog", "type": "string[pyarrow]"}], False),
        ([{"name": "geog", "type": "large_str"}], False),
        ([{"name": "geog", "type": "INT96"}], False),
        ([{"name": "geog", "type": "INT(10) UNSIGNED"}], False),
        ([{"name": "Shape", "type": "esriFieldTypeString"}], False),
        ([{"name": "Shape", "type": "esriFieldTypeGeometry"}], True),
        ([{"name": "geog", "type": "JSON"}], True),
        ([{"name": "geog", "type": "CHAR VARYING(50)"}], False),
        # An apostrophe in a quoted field name does not open a label.
        (
            [{"name": "x", "type": """STRUCT("owner's" VARCHAR, l GEOMETRY('EPSG:4326'))"""}],
            True,
        ),
        ([{"name": "geog", "type": "dictionary<values=string,indices=int32,ordered=0>"}], False),
        ([{"name": "geog", "type": "f8"}], False),
        ([{"name": "geog", "type": "month_day_nano_interval"}], False),
        ([{"name": "geog", "type": "string[]"}], True),
        ([{"name": "geog", "type": "timestamp[]"}], True),
        ([{"name": "geog", "type": "date[2]"}], True),
        ([{"name": "geog", "type": "timestamp [us, tz=UTC]"}], False),
        ([{"name": "geog", "type": "ENUM('city (urban)', 'county')"}], False),
        ([{"name": "kind", "type": "ENUM ('geometry', 'geography')"}], False),
        ([{"name": "kind", "type": "STRUCT(a ENUM('geometry', 'other'))"}], False),
        ([{"name": "fp", "type": "GEOMETRY('OGC:CRS84')"}], True),
        # An Arrow dictionary is its value type.
        (
            [{"name": "geog", "type": "dictionary<values=string, indices=int32, ordered=0>"}],
            False,
        ),
        (
            [{"name": "geom", "type": "dictionary<values=binary, indices=int32, ordered=0>"}],
            True,
        ),
        # A type that is not a known scalar leaves the name to decide.
        ([{"name": "geometry", "type": "linestring"}], True),
        ([{"name": "geometry", "type": "double[]"}], True),
        ([{"name": "geometry", "type": "decimal(10, 2)[]"}], True),
        ([{"name": "geometry", "type": "list<element: double>"}], True),
        ([{"name": "geometry", "type": "struct(x double, y double)"}], True),
        ([{"name": "geometry", "type": None}], True),
        ([{"name": "label", "type": "string"}, {"name": "geom", "type": "binary"}], True),
        ([{"name": "geography", "type": "string"}, {"name": "fp", "type": "geometry"}], True),
    ],
)
def test_names_a_geometry_column(columns: list[dict[str, Any]], found: bool) -> None:
    assert names_a_geometry_column(columns) is found


@pytest.mark.parametrize("tail", ["us]", "]", ""])
def test_a_long_run_of_spaces_in_a_type_is_read_in_linear_time(tail: str) -> None:
    """Quadratic matching would take minutes on this type."""
    column_type = "timestamp " + "[" + " " * 200_000 + tail
    assert names_a_geometry_column([{"name": "geog", "type": column_type}]) is (tail != "us]")


@pytest.mark.parametrize(
    ("columns", "evidence"),
    [
        ([{"name": "Shape", "type": "binary"}], True),
        ([{"name": "wkb_geometry", "type": "binary"}], True),
        ([{"name": "id", "type": "int64"}, {"name": "geometry", "type": "binary"}], True),
        # A byte column can hold WKB geometry, so it leaves the question open.
        ([{"name": "footprint", "type": "binary"}], None),
        ([{"name": "footprint", "type": "large_binary"}], None),
        ([{"name": "footprint", "type": "BYTE_ARRAY"}], None),
        ([{"name": "footprint", "type": "blob"}], None),
        ([{"name": "id", "type": "int64"}, {"name": "year", "type": "string"}], False),
        ([{"name": "id"}], False),
        ([{"name": "geography", "type": "string"}, {"name": "fp", "type": "binary"}], None),
        ([], False),
    ],
)
def test_column_geometry(columns: list[dict[str, str]], evidence: bool | None) -> None:
    """True is a geometry column, False excludes geometry, None cannot tell."""
    assert column_geometry(columns) is evidence
