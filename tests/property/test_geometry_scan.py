"""A scan finds exactly the rows that the metadata does not describe (PTL-DAT-033 and 034)."""

from __future__ import annotations

import json
import math
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from unittest import mock

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from hypothesis import assume, example, given
from hypothesis import strategies as st
from pyproj import CRS, Transformer

from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats import scan
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_GEOMETRY_BOUNDS, DAT_GEOMETRY_TYPES

_KINDS = {
    "Point": lambda p: shapely.Point(p[0]),
    "LineString": shapely.LineString,
    "Polygon": lambda p: shapely.Polygon([*p, p[0]]),
    "MultiPoint": shapely.MultiPoint,
    "MultiLineString": lambda p: shapely.MultiLineString([p, p]),
    "MultiPolygon": lambda p: shapely.MultiPolygon([shapely.Polygon([*p, p[0]])]),
    "GeometryCollection": lambda p: shapely.GeometryCollection([shapely.LineString(p)]),
}
# Thousandths of a degree, so that no coordinate is on the edge of the tolerance by rounding.
_lon = st.integers(-180_000, 180_000).map(lambda value: value / 1000)
_lat = st.integers(-90_000, 90_000).map(lambda value: value / 1000)
_geometry = st.builds(
    lambda kind, points: (kind, [(*p[:2], 7.0) for p in points] if kind.endswith("Z") else points),
    st.sampled_from([*_KINDS, *(f"{kind} Z" for kind in _KINDS)]),
    st.lists(st.tuples(_lon, _lat), min_size=3, max_size=5, unique=True),
)
# Some rows repeat, because rows that share a geometry are read from a dictionary.
_rows = st.lists(st.one_of(st.none(), st.just("empty"), _geometry), max_size=12).map(
    lambda rows: rows + rows[:4]
)


def _wkb(row: Any) -> bytes | None:
    if row is None:
        return None
    shape: Any = shapely.Polygon()
    if row != "empty":
        shape = _KINDS[row[0].removesuffix(" Z")](row[1])
    wkb: bytes = shapely.to_wkb(shape, flavor="iso")
    return wkb


def _scan(
    array: pa.Array,
    entry: dict[str, Any],
    item: list[float] | None = None,
    *,
    size: int = 8 << 20,
    covering: pa.Array | None = None,
) -> list[DataDefect]:
    """What the scan says about a file of ``array``, read in batches of ``size`` bytes."""
    geo = {
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {"geometry": {"encoding": "WKB", "geometry_types": [], **entry}},
    }
    columns = {"geometry": array} if covering is None else {"geometry": array, "bbox": covering}
    table = pa.table(columns).replace_schema_metadata({"geo": json.dumps(geo)})
    data = {} if item is None else {"bbox": item}
    node = Node(PurePosixPath("i.json"), Path("i.json"), "item", "i", data)
    with TemporaryDirectory() as tmp, mock.patch.object(scan, "_BATCH_BYTES", size):
        path = Path(tmp) / "data.parquet"
        pq.write_table(table, path, row_group_size=5)
        with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
            return scan.check_geometries(
                node, "data", files, subject="the file", check_ended=lambda: None
            )


def _outside(row: Any, bbox: list[float]) -> bool:
    """Is a point of the row outside, by a walk from the west side to the east?"""
    west, south, east, north = bbox
    if row is None or row == "empty":
        return False
    points = row[1][:1] if row[0].startswith("Point") else row[1]
    for lon, lat, *_ in points:
        turned = [lon + turn for turn in (-720, -360, 0, 360, 720)]
        reach = east + 360 if east < west else east
        if not south - 0.01 <= lat <= north + 0.01:
            return True
        if not any(west - 0.01 <= x <= reach + 0.01 for x in turned):
            return True
    return False


def _count(defects: list[DataDefect], rule_id: str) -> int:
    """The rows that the one finding of a rule counts; 0 without one."""
    messages = [defect.message for defect in defects if defect.rule_id == rule_id]
    assert len(messages) <= 1
    return sum(int(text.split(" of ")[0].split()[-1]) for text in messages)


@given(rows=_rows, dropped=st.integers(0, 20), size=st.sampled_from([1, 200, 8 << 20]))
def test_the_rows_of_an_undeclared_type_are_counted(
    rows: list[Any], dropped: int, size: int
) -> None:
    held = [row[0] for row in rows if row is not None and row != "empty"]
    kinds = sorted(set(held))
    array = pa.array([_wkb(row) for row in rows], pa.binary())
    assert _scan(array, {"geometry_types": kinds}, size=size) == []
    assume(len(kinds) > 1)
    gone = kinds[dropped % len(kinds)]
    declared = [kind for kind in kinds if kind != gone]
    defects = _scan(array, {"geometry_types": declared}, size=size)
    assert _count(defects, DAT_GEOMETRY_TYPES) == held.count(gone)
    (defect,) = defects
    first = next(i for i, row in enumerate(rows) if isinstance(row, tuple) and row[0] == gone)
    assert f"{gone}, first in row {first} " in defect.message


@given(
    rows=_rows,
    west=_lon,
    east=_lon,
    sides=st.tuples(_lat, _lat).map(sorted),
    size=st.sampled_from([1, 200, 8 << 20]),
)
@example(rows=[("Point", [(0.0, 1.0)])], west=-1.0, east=1.0, sides=[0.0, 0.5], size=1)
@example(rows=[("Point", [(-180.0, 0.0)])], west=170.0, east=180.0, sides=[0.0, 0.0], size=1)
@example(rows=[("Point", [(0.005, 0.0)])], west=0.0, east=-0.001, sides=[0.0, 0.0], size=1)
def test_the_rows_outside_a_bbox_are_counted(
    rows: list[Any], west: float, east: float, sides: list[float], size: int
) -> None:
    """The bbox of the file and of the item mean the same, also across the antimeridian."""
    bbox = [west, sides[0], east, sides[1]]
    expected = [i for i, row in enumerate(rows) if _outside(row, bbox)]
    array = pa.array([_wkb(row) for row in rows], pa.binary())
    for defects in (_scan(array, {"bbox": bbox}, size=size), _scan(array, {}, bbox, size=size)):
        assert _count(defects, DAT_GEOMETRY_BOUNDS) == len(expected)
        for defect in defects:
            assert f"row {expected[0]} (counted" in defect.message


def _bounds(shapes: Any) -> list[float]:
    bounds: list[float] = shapely.total_bounds(shapes).tolist() if len(shapes) else [math.nan]
    return [0.0] * 4 if math.isnan(bounds[0]) else bounds


@given(rows=_rows)
def test_the_bounds_of_the_rows_give_no_finding(rows: list[Any]) -> None:
    array = pa.array([_wkb(row) for row in rows], pa.binary())
    bbox = _bounds(shapely.from_wkb(array.to_numpy(zero_copy_only=False)))
    assert _scan(array, {"bbox": bbox}, bbox) == []
    # A file in Web Mercator holds the same places, which the item gives in degrees.
    crs = json.loads(CRS.from_epsg(3857).to_json())
    far = Transformer.from_crs(4326, 3857, always_xy=True)
    low = [row for row in rows if not isinstance(row, tuple) or max(abs(p[1]) for p in row[1]) < 85]
    shapes = shapely.from_wkb([_wkb(row) for row in low])
    bbox = _bounds(shapes)
    moved = shapely.transform(shapes, lambda c: np.column_stack(far.transform(c[:, 0], c[:, 1])))
    assert _scan(pa.array(shapely.to_wkb(moved).tolist(), pa.binary()), {"crs": crs}, bbox) == []


@given(
    points=st.lists(st.one_of(st.none(), st.tuples(_lon, _lat)), max_size=12),
    bbox=st.tuples(_lon, _lat, _lon, _lat).map(lambda b: [b[0], *sorted((b[1], b[3])), b[2]]),
)
def test_geoarrow_points_and_wkb_points_give_the_same_findings(
    points: list[tuple[float, float] | None], bbox: list[float]
) -> None:
    west, south, north, east = bbox
    entry = {"bbox": [west, south, east, north], "geometry_types": ["Polygon"]}
    wkb = [None if p is None else shapely.to_wkb(shapely.Point(p)) for p in points]
    kind = pa.struct([("x", pa.float64()), ("y", pa.float64())])
    arrow = pa.array([None if p is None else {"x": p[0], "y": p[1]} for p in points], kind)
    assert _scan(pa.array(wkb, pa.binary()), entry) == _scan(arrow, {**entry, "encoding": "point"})


@given(
    points=st.lists(st.one_of(st.none(), st.tuples(_lon, _lat)), min_size=1, max_size=20),
    moved=st.sets(st.integers(0, 19)),
)
def test_the_rows_outside_the_statistics_of_their_row_group_are_counted(
    points: list[tuple[float, float] | None], moved: set[int]
) -> None:
    """Row groups hold five rows. A moved row lies north of each box, which the covering keeps."""
    corners = ("xmin", "ymin", "xmax", "ymax")
    boxes = [None if p is None else dict(zip(corners, (*p, *p), strict=True)) for p in points]
    covering = pa.array(boxes, pa.struct([(corner, pa.float64()) for corner in corners]))
    entry = {"covering": {"bbox": {corner: ["bbox", corner] for corner in corners}}}
    placed = [
        None if p is None else shapely.to_wkb(shapely.Point(p[0], 95 if i in moved else p[1]))
        for i, p in enumerate(points)
    ]
    defects = _scan(pa.array(placed, pa.binary()), entry, covering=covering)
    wrong = [i for i in sorted(moved) if i < len(points) and points[i] is not None]
    assert _count(defects, DAT_GEOMETRY_BOUNDS) == len(wrong)
