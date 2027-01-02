"""Every geometry against the declared types and bboxes (PTL-DAT-033 and 034, full scan only)."""

from __future__ import annotations

import json
import struct
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from click.testing import CliRunner
from pyproj import CRS, Transformer

from rashid_core import ValidationOptions, validate
from rashid_core.cli import main
from rashid_core.data.formats import scan
from rashid_core.data.formats._files import AssetFiles
from rashid_core.ids import DAT_GEOMETRY_BOUNDS, DAT_GEOMETRY_TYPES, DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json
from tests.integration import _data_assets as assets
from tests.integration.test_declared_crs import parquet_item

pytestmark = pytest.mark.integration

_SCAN = ValidationOptions(rules=(), structural=False, extensions=False, full_scan=True)
_HERE = "POINT (5 51)"


def _findings(root: Path, rule_id: str) -> list[Finding]:
    return findings_for(validate(root, options=_SCAN), rule_id)


def _file(root: Path) -> Path:
    return root / "roads" / "part" / "data.parquet"


def _declare(root: Path, bbox: list[float]) -> None:
    mutate_json(root / "roads" / "part" / "part.json", lambda data: data.update(bbox=bbox))


def _with_geometry(root: Path, values: list[bytes | None] | pa.Array, **entry: Any) -> Path:
    """An item with a file that holds ``values``, and with ``entry`` in its ``geo`` metadata."""
    parquet_item(root)
    array = pa.array(values, pa.binary()) if isinstance(values, list) else values
    column = {"encoding": "WKB", "geometry_types": [], **entry}
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": column}}
    table = pa.table({"geometry": array})
    metadata = {b"geo": json.dumps(geo).encode()}
    pq.write_table(table.replace_schema_metadata(metadata), _file(root), row_group_size=3)
    return root


def _wkb(text: str | None) -> bytes | None:
    if text is None:
        return None
    wkb: bytes = shapely.to_wkb(shapely.from_wkt(text), output_dimension=4, flavor="iso")
    return wkb


@pytest.mark.parametrize(
    ("rows", "declared", "others"),
    [
        (["POLYGON ((5 51, 5.1 51, 5 51.1, 5 51))"], ["Polygon"], []),
        ([_HERE, None, "LINESTRING (5 51, 5 52)"], ["Point"], ["1 LineString, first in row 2"]),
        (["POINT Z (5 51 1)"] * 4, ["Point"], ["4 Point Z, first in row 0"]),
        (["POINT Z (5 51 1)"] * 4, ["Point Z"], []),
        ([_HERE, "POINT M (5 51 1)"], ["Point"], ["1 Point M, first in row 1"]),
        (["POINT ZM (5 51 1 2)"], ["Point ZM"], []),
        (["GEOMETRYCOLLECTION (POINT (5 51))"], ["GeometryCollection"], []),
        (["GEOMETRYCOLLECTION (POINT (5 51))"], ["Point"], ["1 GeometryCollection, first in"]),
        ([_HERE, "POLYGON EMPTY", "POINT EMPTY", None], ["Point"], []),
        ([_HERE], [], []),  # the types are not known
        (["MULTIPOINT (5 51, 6 52)", _HERE], ["Polygon"], ["1 MultiPoint, first", "1 Point, fir"]),
    ],
)
def test_the_type_of_each_geometry_is_declared(
    tmp_path: Path, rows: list[str | None], declared: list[str], others: list[str]
) -> None:
    root = _with_geometry(tmp_path, [_wkb(row) for row in rows], geometry_types=declared)
    findings = _findings(root, DAT_GEOMETRY_TYPES)
    assert [f.severity for f in findings] == [Severity.WARNING] * bool(others)
    for finding in findings:
        assert all(other in finding.message for other in others)
        assert f"of {len(rows)} rows hold others" in finding.message
        assert finding.actual == declared


def test_a_type_of_extended_wkb_has_the_same_name(tmp_path: Path) -> None:
    """PostGIS marks z and an SRID with high bits."""
    point = struct.pack("<BIIddd", 1, 1 | 0x80000000 | 0x20000000, 4326, 5, 51, 1)
    assert _findings(_with_geometry(tmp_path, [point]), DAT_GEOMETRY_TYPES) == []
    root = _with_geometry(tmp_path, [point], geometry_types=["Point"])
    (finding,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert finding.expected == ["Point Z"]


def test_the_rows_outside_both_bboxes_are_counted(tmp_path: Path) -> None:
    root = parquet_item(tmp_path, geo_column={"bbox": [4.0, 50.0, 5.0, 51.0]})
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.WARNING
    assert finding.message == (
        "asset 'data' has 3 of 6 rows with a coordinate outside the bbox of column 'geometry' in"
        " the geo metadata, [4.0000, 50.0000, 5.0000, 51.0000]; for example, row 3 (counted from"
        " 0) has the point 5.2000, 51.2000"
    )
    _declare(root, [5.0, 51.0, 6.0, 52.0])
    _file_bbox, item_bbox = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "3 of 6 rows with a coordinate outside the bbox of the item" in item_bbox.message


@pytest.mark.parametrize(
    ("rows", "bbox", "count"),
    [
        # Rounding of the bbox, to two decimals and from float32.
        (["POINT (5.004 51.004)"], [5.0, 51.0, 5.0, 51.0], 0),
        (["POINT (5.02 51)"], [5.0, 51.0, 5.0, 51.0], 1),
        # A point without coordinates has no place, and one NaN hides only itself.
        (["POINT (nan nan)", "POINT EMPTY", None], [5, 51, 6, 52], 0),
        (["POINT (nan 51)"], [5, 51, 6, 52], 0),
        (["POINT (nan 60)"], [5, 51, 6, 52], 1),
        (["LINESTRING (nan nan, 5 51, 9 51)"], [5, 51, 6, 52], 1),
        (["LINESTRING (nan nan, 5 51, 6 51)"], [5, 51, 6, 52], 0),
        (["MULTIPOINT (6 nan, 5 60, nan 51)"], [5, 51, 6, 52], 1),
        (["MULTIPOINT (nan 60, 5 51, 6 51)"], [5, 51, 6, 52], 1),
        (["POINT (inf 51)"], [-180, -90, 180, 90], 1),
        (["GEOMETRYCOLLECTION (POINT (5 51), LINESTRING (5 51, 9 51))"], [5, 51, 6, 52], 1),
        # Across the antimeridian: split, in one piece, and past 180.
        (["MULTIPOINT (179 0, -179 1)"], [178, 0, -178, 1], 0),
        (["MULTIPOINT (179 0, 0 1)"], [178, 0, -178, 1], 1),
        (["MULTIPOINT (179 0, 181 1)"], [179, 0, -179, 1], 0),
        (["MULTIPOINT (179 0, -179 1)"], [179, 0, 181, 1], 0),
        (["MULTIPOINT (179 0, -179 1)"], [-180, 0, 180, 1], 0),
        # With z, and with z and m.
        (["POINT Z (5 51 900)"], [5, 51, 0, 6, 52, 1], 0),
        (["POINT ZM (5 51 900 1)"], [5, 51, 0, 0, 6, 52, 1, 1], 0),
        (["POINT ZM (7 51 900 1)"], [5, 51, 0, 0, 6, 52, 1, 1], 1),
        # No bbox that could be compared.
        (["POINT (5 51)"], [6, 52, 7], 0),
        (["POINT (5 51)"], [6, 52, "a", 53], 0),
        (["POINT (5 51)"], [6, 52, 10**400, 53], 0),
    ],
)
def test_the_bbox_of_the_file_holds_each_coordinate(
    tmp_path: Path, rows: list[str | None], bbox: list[Any], count: int
) -> None:
    root = _with_geometry(tmp_path, [_wkb(row) for row in rows], bbox=bbox)
    _declare(root, [-180, -90, 180, 90])
    found = [f for f in _findings(root, DAT_GEOMETRY_BOUNDS) if "geo metadata" in f.message]
    assert len(found) == count


@pytest.mark.parametrize(("shift", "count"), [(0, 0), (900, 0), (1100, 2)])
@pytest.mark.parametrize("side", [0, 1])
def test_a_projected_bbox_has_a_tolerance_of_one_kilometre(
    tmp_path: Path, shift: float, count: int, side: int
) -> None:
    points = [(2.0e5, 4.0e5), (2.1e5, 4.1e5), (2.0e5, 4.0e5)]
    bbox = [2.0e5, 4.0e5, 2.1e5, 4.1e5]
    bbox[side] += shift
    root = parquet_item(tmp_path, points=points, epsg=28992, geo_column={"bbox": bbox})
    _declare(root, [-180, -90, 180, 90])
    found = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert [f.message.split()[3] for f in found] == [str(count)] * bool(count)


def test_projected_rows_are_compared_with_the_item_in_wgs84(tmp_path: Path) -> None:
    xs = [2.0e5 + 1000 * i for i in range(6)]
    points = [(x, 4.0e5) for x in xs]
    lon, lat = Transformer.from_crs(28992, 4326, always_xy=True).transform(xs, [4.0e5] * 6)
    root = parquet_item(tmp_path, points=points, epsg=28992)
    _declare(root, [min(lon), min(lat), max(lon), max(lat)])
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    _declare(root, [min(lon), min(lat), lon[2], max(lat)])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "3 of 6 rows" in finding.message
    assert f"row 3 (counted from 0) has the point {lon[3]:.4f}, {lat[3]:.4f}" in finding.message


def test_rows_without_a_place_in_wgs84_are_reported_as_not_checked(tmp_path: Path) -> None:
    points = [(2.0e5, 4.0e5), (1.0e30, 1.0e30)]
    root = parquet_item(tmp_path, points=points, epsg=32631)
    _declare(root, [-180, -90, 180, 90])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert "1 of 2 rows" in finding.message
    assert "row 1 (counted" in finding.message


def test_an_infinite_coordinate_in_a_projected_file_has_no_place(tmp_path: Path) -> None:
    root = parquet_item(tmp_path, points=[(2.0e5, 4.0e5), (float("inf"), 4.0e5)], epsg=28992)
    _declare(root, [-180, -90, 180, 90])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert "1 of 2 rows" in finding.message


@pytest.mark.parametrize(
    "value",
    [b"", b"\x01\x01", b"POINT (5 51)", _wkb(_HERE)[:-1], _wkb(_HERE).hex().encode()],  # type: ignore[index, union-attr]
)
def test_a_value_that_is_no_wkb_is_reported_as_not_checked(tmp_path: Path, value: bytes) -> None:
    root = _with_geometry(tmp_path, [_wkb(_HERE), value], geometry_types=["Point"])
    assert _findings(root, DAT_GEOMETRY_TYPES) == []
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert "1 of 2 rows in column 'geometry'" in finding.message


@pytest.mark.parametrize("nested", [False, True])
def test_a_curve_does_not_stop_the_scan(tmp_path: Path, *, nested: bool) -> None:
    """Shapely refuses an array that holds one."""
    curve = struct.pack("<BIIdddddd", 1, 8, 3, 5, 51, 6, 52, 7, 51)
    if nested:
        curve = struct.pack("<BII", 1, 7, 1) + curve
    values = [_wkb(_HERE), curve, _wkb("POINT (9 51)")]
    root = _with_geometry(tmp_path, values, geometry_types=["Point"], bbox=[5, 51, 6, 52])
    _declare(root, [-180, -90, 180, 90])
    (types,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert f"1 {'GeometryCollection' if nested else 'CircularString'}, first in row 1" in (
        types.message
    )
    unread, outside = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "1 of 3 rows with a coordinate outside" in outside.message
    assert "row 2 (counted" in outside.message
    assert "row 1 (counted" in unread.message


@pytest.mark.parametrize("crs", [None, {"type": "nonsense"}])
@pytest.mark.parametrize(
    ("scale", "shift", "count"), [(1, 0.9, 0), (1, 1.1, 1), (1e5, 900, 0), (1e5, 1100, 1)]
)
def test_an_unknown_crs_leaves_the_checks_of_the_file(
    tmp_path: Path, crs: Any, scale: float, shift: float, count: int
) -> None:
    """The rows and the bbox of a column have one CRS, also when rashid cannot know it."""
    bbox = [5 * scale + shift, 51 * scale, 8 * scale, 52 * scale]
    root = _with_geometry(tmp_path, [_wkb(f"POINT ({5 * scale} {51 * scale})")], crs=crs, bbox=bbox)
    _declare(root, [-1, -1, 0, 0])
    found = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert ["in the geo metadata" in f.message for f in found] == [True] * count


@pytest.mark.parametrize(("south", "count"), [(-90, 0), (-80, 1)])
def test_a_pole_has_no_longitude(tmp_path: Path, south: int, count: int) -> None:
    """A sector of Antarctica whose apex is the pole, which PROJ places on longitude 0."""
    crs = CRS.from_epsg(3031)
    edge = Transformer.from_crs(4326, crs, always_xy=True).transform([30, 45, 60], [-75] * 3)
    sector = shapely.Polygon([(0, 0), *zip(*edge, strict=True)])
    values: list[bytes | None] = [shapely.to_wkb(sector)]
    root = _with_geometry(tmp_path, values, geometry_types=["Polygon"], crs=crs.to_json_dict())
    _declare(root, [30, south, 60, -70])
    found = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert ["-90.0000" in f.message for f in found] == [True] * count


def test_the_first_row_of_a_type_is_the_lowest_of_its_headers(tmp_path: Path) -> None:
    """A type has one WKB header for each byte order."""
    big, little = struct.pack(">BIdd", 0, 1, 5, 51), _wkb(_HERE)
    values = pa.array([little, big, little], pa.binary()).dictionary_encode()
    order = pa.DictionaryArray.from_arrays(pa.array([1, 0, 1]), values.dictionary)
    root = _with_geometry(tmp_path, order, geometry_types=["Polygon"])
    (finding,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert "3 Point, first in row 0" in finding.message


def _points(**dimensions: float) -> pa.Array:
    """GeoArrow points: one at 5, 51, a null, and one at 9, 51."""
    extra = {name: pa.array([value] * 3) for name, value in dimensions.items()}
    fields = {"x": pa.array([5.0, 7.0, 9.0]), "y": pa.array([51.0] * 3), **extra}
    mask = pa.array([False, True, False])
    return pa.StructArray.from_arrays(list(fields.values()), list(fields), mask=mask)


def _lists(array: pa.Array, offsets: list[int]) -> pa.Array:
    return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), array)


_RING = pa.StructArray.from_arrays(
    [pa.array([5.0, 6.0, 5.0, 5.0, 5.0, 9.0, 5.0, 5.0]), pa.array([51.0, 51.0, 52.0, 51.0] * 2)],
    ["x", "y"],
)


@pytest.mark.parametrize(
    ("array", "encoding", "found", "row"),
    [
        (_points(), "point", "Point", 2),
        (_points(z=1.0), "point", "Point Z", 2),
        (_points(m=1.0), "point", "Point M", 2),
        (_points(z=1.0, m=1.0), "point", "Point ZM", 2),
        (_lists(_RING, [0, 4, 4, 8]), "linestring", "LineString", 2),
        (_lists(_lists(_RING, [0, 4, 8]), [0, 1, 1, 2]), "polygon", "Polygon", 2),
        (_lists(_lists(_lists(_RING, [0, 4, 8]), [0, 1, 2]), [0, 1, 2]), "multipolygon", "M", 1),
    ],
)
def test_a_geoarrow_column_is_scanned(
    tmp_path: Path, array: pa.Array, encoding: str, found: str, row: int
) -> None:
    entry = {"encoding": encoding, "bbox": [5, 51, 6, 52], "geometry_types": ["Polygon Z"]}
    root = _with_geometry(tmp_path, array, **entry)
    _declare(root, [-180, -90, 180, 90])
    (bounds,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert f"has 1 of {len(array)} rows" in bounds.message
    assert f"row {row} (counted" in bounds.message
    (types,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert f"2 {found}" in types.message


@pytest.mark.parametrize(
    ("array", "encoding"),
    [
        (pa.array([[5.0, 51.0]], pa.list_(pa.float64(), 2)), "point"),
        (pa.array([{"x": 1, "y": 2}]), "point"),
        (pa.array([{"x": 1.0, "y": 2.0}]), "WKB"),
        (pa.array(["POINT (5 51)"]), "WKT"),
    ],
)
def test_an_encoding_that_geoparquet_does_not_have_is_named(
    tmp_path: Path, array: pa.Array, encoding: str
) -> None:
    root = _with_geometry(tmp_path, array, encoding=encoding, bbox=[5, 51, 6, 52])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert "was not scanned" in finding.message


def test_a_native_file_is_compared_with_the_item(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root))
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    _declare(root, [4.0, 50.0, 5.0, 51.0])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "3 of 6 rows" in finding.message


def test_an_empty_entry_does_not_hide_the_crs_of_a_native_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the CRS of the column type, meters would be compared with degrees."""
    root = parquet_item(tmp_path)
    points = [(600_000.0, 6_600_000.0)]
    assets.write_native_geoparquet(_file(root), points=points)
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {}}}
    table = pq.read_table(_file(root)).replace_schema_metadata({"geo": json.dumps(geo)})
    pq.write_table(table, _file(root))
    # pyarrow does not write the CRS of a native column.
    mercator = CRS.from_epsg(3857)
    monkeypatch.setattr(scan, "_resolve_native_crs", lambda _parquet, _name: mercator)
    _declare(root, [5.0, 50.0, 6.0, 51.0])
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    _declare(root, [7.0, 50.0, 8.0, 51.0])
    assert len(_findings(root, DAT_GEOMETRY_BOUNDS)) == 1


def test_a_native_column_in_a_struct_is_compared_with_the_item(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root))
    native = pq.read_table(_file(root))["geometry"].combine_chunks()
    details = pa.StructArray.from_arrays([native], names=["footprint"])
    pq.write_table(pa.table({"details": details}), _file(root))
    _declare(root, [4.0, 50.0, 5.0, 51.0])
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "3 of 6 rows" in finding.message
    assert _findings(root, DAT_UNAVAILABLE) == []


def test_a_native_column_in_a_list_is_named_as_not_scanned(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root))
    native = pq.read_table(_file(root))["geometry"].combine_chunks()
    pq.write_table(pa.table({"parts": _lists(native, [*range(len(native) + 1)])}), _file(root))
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert finding.message.endswith("was not scanned: it is inside a list or a map")
    assert _findings(root, DAT_UNAVAILABLE) == []


def test_a_second_geometry_column_has_its_own_bbox(tmp_path: Path) -> None:
    """Only the primary column is the footprint of the item."""
    point = struct.pack("<BIdd", 1, 1, 100.0, 10.0)
    root = parquet_item(tmp_path, columns={"label": pa.array([point] * 6, pa.binary())})
    entry = {"encoding": "WKB", "geometry_types": ["Point"], "bbox": [100.0, 10.0, 100.0, 10.0]}
    assets.edit_geo(_file(root), lambda geo: geo["columns"].update(label=entry))
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    entry["bbox"] = [0.0, 0.0, 1.0, 1.0]
    assets.edit_geo(_file(root), lambda geo: geo["columns"].update(label=entry))
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "6 of 6 rows" in finding.message
    assert "column 'label'" in finding.message


def _with_covering(root: Path, lines: list[str], boxes: list[Any]) -> Path:
    """Rows of ``lines`` whose covering holds ``boxes``, two in each row group."""
    corners = ("xmin", "ymin", "xmax", "ymax")
    paths = {corner: ["bbox", corner] for corner in corners}
    _with_geometry(root, [_wkb(line) for line in lines], covering={"bbox": paths})
    kind = pa.struct([(corner, pa.float32()) for corner in corners])
    values = [None if box is None else dict(zip(corners, box, strict=True)) for box in boxes]
    table = pq.read_table(_file(root)).append_column("bbox", pa.array(values, kind))
    pq.write_table(table, _file(root), row_group_size=2)
    _declare(root, [-180, -90, 180, 90])
    return root


def test_a_covering_that_a_row_does_not_fit_is_reported(tmp_path: Path) -> None:
    """A reader that skips the row group by its statistics does not find the row."""
    lines = ["LINESTRING (5 51, 6 52)"] * 5
    boxes: list[Any] = [(5, 51, 6, 52)] * 5
    assert _findings(_with_covering(tmp_path, lines, boxes), DAT_GEOMETRY_BOUNDS) == []
    boxes[2:4] = [(5, 51, 5.5, 52)] * 2
    (finding,) = _findings(_with_covering(tmp_path, lines, boxes), DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.WARNING
    assert (
        "2 of 5 rows with a coordinate outside the covering statistics of its row group for column"
        " 'geometry', [5.0000, 51.0000, 5.5000, 52.0000]; for example, row 2 (counted from 0)"
    ) in finding.message


def test_a_covering_does_not_apply_to_a_row_across_the_antimeridian(tmp_path: Path) -> None:
    split = "MULTILINESTRING ((179 0, 180 1), (-180 1, -179 2))"
    root = _with_covering(tmp_path, ["POINT (10 1)", split], [(10, 1, 10, 1), (179, 0, -179, 2)])
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []


@pytest.mark.parametrize("line", ["LINESTRING (-170 1, 170 1)", "LINESTRING (-170 60, 170 60)"])
def test_only_the_longitude_of_a_wide_row_is_left_out(tmp_path: Path, line: str) -> None:
    """The antimeridian says nothing about latitude, where a reader skips the row group too."""
    root = _with_covering(tmp_path, [line], [(10, 0, 20, 2)])
    found = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert len(found) == ("60" in line)


def test_a_covering_is_compared_as_plain_numbers(tmp_path: Path) -> None:
    """A reader that filters on -170 does not find 190, although both are one meridian."""
    root = _with_covering(tmp_path, ["POINT (-170 1)"], [(190, 1, 190, 1)])
    assert "1 of 1 rows" in _findings(root, DAT_GEOMETRY_BOUNDS)[0].message


@pytest.mark.parametrize("half", [180, 200])
@pytest.mark.parametrize("side", [1, -1])
def test_a_row_in_one_piece_across_the_antimeridian_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, half: int, side: int
) -> None:
    """GeoParquet then asks for a covering whose xmin is larger than its xmax. 200 is in grads."""
    if half == 200:
        monkeypatch.setattr(scan, "_geo_crs", lambda _geo: CRS.from_epsg(4807))
    line = f"LINESTRING ({side * (half - 1)} 1, {side * (half + 1)} 1)"
    lines = [line, f"POINT ({side * 170} 1)"]
    boxes = [(half - 1, 1, 1 - half, 1), (side * 170, 1, side * 170, 1)]
    assert _findings(_with_covering(tmp_path, lines, boxes), DAT_GEOMETRY_BOUNDS) == []
    lines[0] = f"LINESTRING ({side * (half - 2)} 1, {side * (half - 1)} 1)"
    found = _findings(_with_covering(tmp_path, lines, boxes), DAT_GEOMETRY_BOUNDS)
    assert ["covering statistics" in f.message for f in found] == [True]


def test_the_other_sides_of_a_box_without_an_end_are_compared(tmp_path: Path) -> None:
    lines = ["POINT (5 51)", "POINT (7 51)", "POINT (5 51)"]
    boxes = [(5, 51, 5, float("inf"))] * 2 + [(7, 51, 7, 51)]
    (finding,) = _findings(_with_covering(tmp_path, lines, boxes), DAT_GEOMETRY_BOUNDS)
    assert "2 of 3 rows" in finding.message


def test_native_statistics_that_a_row_does_not_fit_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root), points=[(5.0, 51.0), (6.0, 51.0)])
    _declare(root, [-180, -90, 180, 90])
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    monkeypatch.setattr(scan, "_native_bboxes", lambda *_: ([(5.0, 51.0, 5.0, 51.0)], [0]))
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "1 of 2 rows with a coordinate outside the native statistics" in finding.message


@pytest.mark.parametrize("what", ["covering", "native"])
def test_statistics_that_cannot_be_read_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str
) -> None:
    """Other checks read them only for the primary column, and the native ones not always."""

    def fail(*_: Any) -> None:
        raise OSError("damaged")

    root = _with_covering(tmp_path, ["POINT (5 51)"], [(5, 51, 5, 51)])
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    monkeypatch.setattr(scan, f"_{what}_bboxes", fail)
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert (
        f"{what} statistics for column 'geometry', and none of them were compared with the rows:"
        " damaged"
    ) in finding.message


@pytest.mark.parametrize("types", [["Point"], []])
def test_a_covering_without_a_usable_box_is_reported_for_a_second_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, types: list[str]
) -> None:
    """Its rows are read only if the metadata says something else to compare them with."""
    read: list[str] = []
    batches = scan._batches

    def watched(files: AssetFiles, parquet: Any, name: str) -> Any:
        read.append(name)
        return batches(files, parquet, name)

    monkeypatch.setattr(scan, "_batches", watched)
    root = _with_covering(tmp_path, ["POINT (5 51)"], [(5, 51, 5, 51)])
    table = pq.read_table(_file(root))
    pq.write_table(table.append_column("label", table["geometry"]), _file(root))
    paths = {corner: ["absent", corner] for corner in ("xmin", "ymin", "xmax", "ymax")}
    entry = {"encoding": "WKB", "geometry_types": types, "covering": {"bbox": paths}}
    assets.edit_geo(_file(root), lambda geo: geo["columns"].update(label=entry))
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert (
        "covering statistics for column 'label', and none of them were compared" in finding.message
    )
    assert finding.message.endswith("the covering does not name four number columns of the file")
    assert read == ["geometry", "label"][: 1 + len(types)]


@pytest.mark.parametrize("groups", [0, 1])
def test_a_covering_of_a_file_without_rows_is_not_reported(tmp_path: Path, groups: int) -> None:
    root = _with_covering(tmp_path, ["POINT (5 51)"], [(5, 51, 5, 51)])
    empty = pq.read_table(_file(root)).slice(0, 0)
    with pq.ParquetWriter(_file(root), empty.schema) as writer:
        if groups:
            writer.write_table(empty)
    assert pq.read_metadata(_file(root)).num_row_groups == groups
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []


def test_native_statistics_of_only_some_row_groups_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root), points=[(5.0, 51.0)])
    _declare(root, [-180, -90, 180, 90])
    monkeypatch.setattr(scan, "_native_bboxes", lambda *_: None)
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "native statistics for column 'geometry', and none of them were" in finding.message


@pytest.mark.parametrize(("usable", "amount"), [(0, "none"), (1, "not all")])
def test_a_box_that_is_not_a_number_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, usable: int, amount: str
) -> None:
    root = _with_covering(tmp_path, ["POINT (5 51)"] * 4, [(5, 51, 5, 51)] * 4)
    boxes = [(5.0, float("nan"), 5.0, 51.0), (5.0, 51.0, 5.0, 51.0)][: usable + 1]
    monkeypatch.setattr(scan, "_covering_bboxes", lambda *_: (boxes, [*range(usable + 1)]))
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.message.endswith(
        f"{amount} of them were compared with the rows: a box has a side that is not a number"
    )


def test_one_row_group_without_a_box_leaves_the_others_uncompared(tmp_path: Path) -> None:
    """The info says so, because the first group does not fit its box."""
    lines = ["POINT (5 51)"] * 4
    root = _with_covering(tmp_path, lines, [(7, 51, 7, 51)] * 2 + [None] * 2)
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert finding.message.endswith(
        "none of them were compared with the rows: a row group has no usable box"
    )


def test_native_statistics_without_an_end_hold_an_infinite_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inf = float("inf")
    root = parquet_item(tmp_path)
    assets.write_native_geoparquet(_file(root), points=[(5.0, 51.0), (inf, 51.0)])
    monkeypatch.setattr(scan, "_native_bboxes", lambda *_: ([(5.0, 51.0, inf, 51.0)], [0]))
    messages = [f.message for f in _findings(root, DAT_GEOMETRY_BOUNDS)]
    assert not any("native statistics" in message for message in messages)


def test_empty_rows_are_counted_beside_the_types(tmp_path: Path) -> None:
    rows = [_wkb(text) for text in (_HERE, None, "POINT EMPTY", "POINT (5 52)")]
    root = _with_geometry(tmp_path, rows, geometry_types=["Polygon"])
    (finding,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert "2 Point, first in row 0 (rows count from 0; 2 are null or empty)" in finding.message


def test_each_partition_file_is_scanned(tmp_path: Path) -> None:
    builder = CatalogBuilder(tmp_path)
    builder.collection("roads", assets={}, **{"partition:glob": "parts/*.parquet"})
    parts = builder.write() / "roads" / "parts"
    parts.mkdir()
    for index in range(3):
        wrong = {"geometry_types": ["Polygon"]} if index else {}
        assets.write_geoparquet(parts / f"{index}.parquet", geo_column=wrong)
    (finding,) = _findings(tmp_path, DAT_GEOMETRY_TYPES)
    assert finding.message.startswith("2 of 3 partition files")


def _no_stream(_files: AssetFiles, _column: str) -> Any:
    raise AssertionError("the default run must not read the geometry column")


def test_only_the_option_runs_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A read of every row is too slow for the default run."""
    root = parquet_item(tmp_path, geo_column={"geometry_types": ["Polygon"]})
    run: Callable[..., Any] = CliRunner().invoke
    assert DAT_GEOMETRY_TYPES in run(main, ["check", str(root), "--full-scan"]).output
    monkeypatch.setattr(AssetFiles, "parquet_stream", _no_stream)
    report = validate(root)
    assert not findings_for(report, DAT_GEOMETRY_TYPES) + findings_for(report, DAT_UNAVAILABLE)


def _largest_batch(root: Path, patch: pytest.MonkeyPatch) -> tuple[int, int]:
    """Scan, and return the number of batches and the most Arrow memory that one held."""
    pool = pa.default_memory_pool()
    sizes: list[int] = []
    real = scan._wkb_batch

    def watched(array: Any, index: Any) -> Any:
        sizes.append(pool.bytes_allocated() - before)
        return real(array, index)

    patch.setattr(scan, "_wkb_batch", watched)
    before = pool.bytes_allocated()
    assert _findings(root, DAT_GEOMETRY_BOUNDS) == []
    return len(sizes), max(sizes)


def _line(shift: float) -> bytes | None:
    """A line of 40 kB."""
    points = [[4 + (i % 7919) / 7919 + shift, 50 + i / 2500] for i in range(2500)]
    wkb: bytes = shapely.to_wkb(shapely.linestrings(points))
    return wkb


@pytest.mark.parametrize("different", [1000, 10])
def test_a_large_row_group_is_read_in_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, different: int
) -> None:
    """A group of 40 MB, or of 10 lines that 2,000 rows share, which would take 80 MB."""
    lines = [_line(k / 1e6) for k in range(different)]
    rows = lines if different == 1000 else lines * 200
    root = _with_geometry(tmp_path, pa.array(rows, pa.large_binary()), bbox=[4, 50, 6, 52])
    pq.write_table(pq.read_table(_file(root)), _file(root), compression="none")
    batches, size = _largest_batch(root, monkeypatch)
    assert batches >= (4 if different == 1000 else 1)
    assert size < 30 << 20


@pytest.mark.parametrize(
    "encoding", ["PLAIN", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY", "RLE_DICTIONARY"]
)
def test_each_parquet_encoding_is_read(tmp_path: Path, encoding: str) -> None:
    root = parquet_item(tmp_path, geo_column={"geometry_types": ["Polygon"]})
    how: dict[str, Any] = (
        {} if encoding == "RLE_DICTIONARY" else {"column_encoding": {"geometry": encoding}}
    )
    table = pq.read_table(_file(root))
    pq.write_table(table, _file(root), use_dictionary=not how, **how)
    assert encoding in pq.read_metadata(_file(root)).row_group(0).column(0).encodings
    assert len(_findings(root, DAT_GEOMETRY_TYPES)) == 1
    assert _findings(root, DAT_UNAVAILABLE) == []


def test_shared_lines_in_a_large_group_are_read_in_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the dictionary, the small size of the group in the file says nothing."""
    monkeypatch.setattr(scan, "_DICTIONARY_BYTES", 0)
    monkeypatch.setattr(scan, "_MAX_PLAIN_ROWS", 100)
    root = _with_geometry(tmp_path, [_line(0)] * 2000, bbox=[4, 50, 6, 52])
    pq.write_table(pq.read_table(_file(root)), _file(root))
    batches, size = _largest_batch(root, monkeypatch)
    assert batches == 20
    assert size < 30 << 20


def test_only_numbers_take_eight_bytes_for_each_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Many rows that share a few geometries are small, so they keep the dictionary."""
    monkeypatch.setattr(scan, "_DICTIONARY_BYTES", 20_000)
    root = _with_geometry(tmp_path, [_wkb(_HERE)] * 3000, bbox=[5, 51, 6, 52])
    pq.write_table(pq.read_table(_file(root)), _file(root))
    assert _largest_batch(root, monkeypatch)[0] == 1


def test_values_that_are_no_geometry_are_reported_without_a_bbox(tmp_path: Path) -> None:
    curve = struct.pack("<BIIdddddd", 1, 8, 3, 5, 51, 6, 52, 7, 51)
    values = [_wkb(_HERE), b"text", curve]
    root = _with_geometry(tmp_path, values, crs=None, geometry_types=["Point", "CircularString"])
    assert _findings(root, DAT_GEOMETRY_TYPES) == []
    (finding,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert finding.severity is Severity.INFO
    assert "1 of 3 rows" in finding.message


def test_rows_that_share_a_geometry_are_each_counted(tmp_path: Path) -> None:
    rows = [_wkb(text) for text in (None, "POINT (9 51)", _HERE, "POINT (9 51)", None)]
    root = _with_geometry(tmp_path, rows, geometry_types=["Polygon"], bbox=[5, 51, 6, 52])
    _declare(root, [-180, -90, 180, 90])
    (bounds,) = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "2 of 5 rows" in bounds.message
    assert "row 1 (counted from 0) has the point 9.0000, 51.0000" in bounds.message
    (types,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert "3 Point, first in row 1" in types.message


def test_a_crs_of_another_planet_leaves_the_checks_of_the_file(tmp_path: Path) -> None:
    mars = CRS.from_user_input("IAU_2015:49900").to_json_dict()
    wrong = {"crs": mars, "bbox": [0, 0, 1, 1], "geometry_types": ["Polygon"]}
    root = parquet_item(tmp_path, geo_column=wrong)
    assert len(_findings(root, DAT_GEOMETRY_TYPES)) == 1
    unplaced, outside = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "6 of 6 rows with a coordinate outside the bbox of column" in outside.message
    assert unplaced.severity is Severity.INFO
    assert "6 of 6 rows" in unplaced.message


def _damage(path: Path, *, group: int) -> None:
    """Overwrite the pages of the geometry column in one row group."""
    meta = pq.read_metadata(path).row_group(group)
    chunks = [meta.column(j) for j in range(meta.num_columns)]
    (chunk,) = (chunk for chunk in chunks if chunk.path_in_schema == "geometry")
    start = chunk.dictionary_page_offset or chunk.data_page_offset
    data = bytearray(path.read_bytes())
    data[start : start + chunk.total_compressed_size] = b"\xff" * chunk.total_compressed_size
    path.write_bytes(data)


def test_a_read_that_fails_halfway_keeps_what_the_first_rows_say(tmp_path: Path) -> None:
    rows = [_wkb("POINT (9 51)"), b"text", _wkb(_HERE)] * 2
    root = _with_geometry(tmp_path, rows, geometry_types=["Polygon"], bbox=[5, 51, 6, 52])
    _declare(root, [-180, -90, 180, 90])
    _damage(_file(root), group=1)
    (types,) = _findings(root, DAT_GEOMETRY_TYPES)
    assert "but 2 of the first 3 rows hold others: 2 Point, first in row 0" in types.message
    lost, outside = _findings(root, DAT_GEOMETRY_BOUNDS)
    assert "has 1 of the first 3 rows with a coordinate outside" in outside.message
    assert "has 1 of the first 3 rows in column 'geometry'" in lost.message
    unread = [f.message for f in _findings(root, DAT_UNAVAILABLE) if "column" in f.message]
    assert len(unread) == 1
    assert "was read only for its first 3 of 6 rows, and the rest was not checked: " in unread[0]


def test_damaged_pages_do_not_hide_the_findings_of_the_footer(tmp_path: Path) -> None:
    builder = CatalogBuilder(tmp_path)
    builder.collection("roads", assets={}, **{"partition:glob": "parts/*.parquet"})
    parts = builder.write() / "roads" / "parts"
    parts.mkdir()
    path = parts / "0.parquet"
    assets.write_geoparquet(path, geo_column={"bbox": [6, 52, 5, 51]})
    before = _rules(tmp_path, full_scan=False)
    _damage(path, group=0)
    assert before
    assert before - _rules(tmp_path, full_scan=True) == set()
    (finding,) = _findings(tmp_path, DAT_UNAVAILABLE)
    assert "geometry column 'geometry' data validation could not run" in finding.message


def _rules(root: Path, *, full_scan: bool) -> set[str]:
    report = validate(root, options=replace(_SCAN, full_scan=full_scan))
    return {f.rule_id for f in report.findings}
