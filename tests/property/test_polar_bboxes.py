"""PTL-DAT-005 on polar stereographic files: the point nearest the pole sets the extreme latitude."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from pyproj import CRS, Transformer

from rashid_core.catalog import Node
from rashid_core.data.formats.spatial import (
    Geo,
    Wgs84Bounds,
    bbox_within,
    check_collection_extent,
    wgs84_bounds,
)

_KM = 1000.0
#: NSIDC north and Antarctic south, which both draw their pole at (0, 0).
_EPSG = st.sampled_from([3413, 3031])
_TO_WGS84 = {epsg: Transformer.from_crs(epsg, 4326, always_xy=True) for epsg in (3413, 3031)}


def _bounds(box: list[float], epsg: int, tight: bool) -> Wgs84Bounds:
    bounds = wgs84_bounds(Geo(bbox=box, epsg=epsg, crs=CRS.from_epsg(epsg), tight=tight))
    assert bounds is not None
    return bounds


def _latitude(epsg: int, radius: float) -> float:
    return float(_TO_WGS84[epsg].transform(0.0, radius)[1])


def _nearest_distance(box: list[float]) -> float:
    minx, miny, maxx, maxy = box
    return math.hypot(max(minx, 0.0, -maxx), max(miny, 0.0, -maxy))


def _latitudes(box: list[float], epsg: int) -> tuple[float, float]:
    """The latitude range of a box, from the nearest and farthest distance to the pole."""
    minx, miny, maxx, maxy = box
    farthest = math.hypot(max(-minx, maxx), max(-miny, maxy))
    edges = sorted((_latitude(epsg, _nearest_distance(box)), _latitude(epsg, farthest)))
    return edges[0], edges[1]


@st.composite
def _boxes(draw: st.DrawFn) -> list[float]:
    """A box in metres, at most 3000 km from the pole on each axis, at least 100 km wide."""
    west, south = draw(st.integers(-3000, 2900)), draw(st.integers(-3000, 2900))
    east = draw(st.integers(west + 100, 3000))
    north = draw(st.integers(south + 100, 3000))
    return [west * _KM, south * _KM, east * _KM, north * _KM]


def _arc(box: list[float], epsg: int) -> tuple[float, float]:
    """The longitudes of a box clear of the pole, as angles at the pole; east can pass 180."""
    minx, miny, maxx, maxy = box
    sign, origin = (-1, -45) if epsg == 3413 else (1, 0)

    def longitude(x: float, y: float) -> float:
        return origin + math.degrees(math.atan2(x, sign * y))

    centre = longitude((minx + maxx) / 2, (miny + maxy) / 2)
    turns = [
        (longitude(x, y) - centre + 180) % 360 - 180 for x in (minx, maxx) for y in (miny, maxy)
    ]
    west = (centre + min(turns) + 180) % 360 - 180
    return west, west + max(turns) - min(turns)


@settings(max_examples=200)
@given(_boxes(), _EPSG, st.booleans())
def test_a_polar_box_matches_its_exact_bbox(box: list[float], epsg: int, tight: bool) -> None:
    minx, miny, maxx, maxy = box
    south, north = _latitudes(box, epsg)
    west, east = -180.0, 180.0
    clear = not (minx < 0 < maxx and miny < 0 < maxy)
    if clear:
        # Next to the pole, two samples of one edge can be half a turn apart.
        assume(_nearest_distance(box) > max(maxx - minx, maxy - miny) / 20)
        west, east = _arc(box, epsg)
        assume(min(abs(west + 180), abs(east - 180)) > 0.01)
    bounds = wgs84_bounds(Geo(bbox=box, epsg=epsg, crs=CRS.from_epsg(epsg), tight=tight))
    if east > 180:
        assert bounds is None  # it crosses the antimeridian
        return
    assert bounds is not None
    assert bbox_within([west, south, east, north], bounds)
    if clear and west > -179:
        assert not bbox_within([west - 1, south, east, north], bounds)
    for error in (-0.5, 0.5):
        beyond = [west, south + min(error, 0), east, north + max(error, 0)]
        assert not bbox_within(beyond, bounds)


@given(
    _EPSG,
    st.lists(st.tuples(st.integers(-3000, 3000), st.integers(-3000, 3000)), min_size=2, max_size=6),
)
@example(3413, [(100, -2100), (100, 2300), (100, 0), (2500, 0)])
def test_sparse_points_match_their_own_latitudes(epsg: int, points: list[tuple[int, int]]) -> None:
    """Each edge of a tight box touches a point, which can be the one nearest the pole."""
    xs, ys = [x * _KM for x, _ in points], [y * _KM for _, y in points]
    assume(min(xs) < max(xs) and min(ys) < max(ys))
    box = [min(xs), min(ys), max(xs), max(ys)]
    bounds = wgs84_bounds(Geo(bbox=box, epsg=epsg, crs=CRS.from_epsg(epsg)))
    if bounds is None:
        return  # it crosses the antimeridian
    assert bounds.inner is not None
    lats = _TO_WGS84[epsg].transform(xs, ys)[1]
    assert min(lats) <= bounds.inner[1] + 1e-9
    assert max(lats) >= bounds.inner[3] - 1e-9
    assert bounds.outer[1] - 1e-9 <= min(lats)
    assert max(lats) <= bounds.outer[3] + 1e-9


@pytest.mark.parametrize(("declared", "matches"), [((-90, 90), True), ((120, 130), False)])
@pytest.mark.parametrize("box", [(-1000, 0, 1000, 1000), (-1000, 0, 2000, 0.01)])
def test_a_raster_with_the_pole_on_its_edge_covers_half_a_turn(
    box: tuple[float, ...], declared: tuple[int, int], matches: bool
) -> None:
    bounds = _bounds([value * _KM for value in box], 3031, tight=False)
    assert bbox_within([declared[0], -85.0, declared[1], -82.0], bounds) is matches


def test_a_geometry_box_that_holds_a_pole_pins_latitudes_only() -> None:
    bounds = _bounds([-1000 * _KM, -1000 * _KM, 1000 * _KM, 1000 * _KM], 3031, tight=True)
    north = _latitude(3031, 1100 * _KM)
    assert bbox_within([10.0, -90.0, 20.0, north], bounds)
    assert bbox_within([-180.0, -90.0, 180.0, north], bounds)
    assert not bbox_within([-180.0, -90.0, 180.0, -89.0], bounds)


def test_a_pole_drawn_as_a_line_keeps_the_longitudes() -> None:
    to_plate = Transformer.from_crs(4326, 4087, always_xy=True)
    box = [*to_plate.transform(10.0, 50.0), *to_plate.transform(20.0, 90.0)]
    bounds = _bounds(box, 4087, tight=True)
    assert bbox_within([10.0, 50.0, 20.0, 90.0], bounds)
    assert not bbox_within([12.0, 50.0, 18.0, 90.0], bounds)


@pytest.mark.parametrize(
    ("epsg", "box"),
    [
        (6933, [0.0, 0.0, 1.0e6, 7314540.83]),  # a cylindrical CRS draws the pole as a line
        (32633, [2.0e5, 8.0e6, 8.0e5, 9.0e6]),
        (32633, [7.0e5, -3.0e6, 8.0e5, 3.0e6]),  # its western edge is westernmost at the equator
    ],
)
def test_a_pole_elsewhere_does_not_widen_the_bounds(epsg: int, box: list[float]) -> None:
    minx, miny, maxx, maxy = box
    exact = Transformer.from_crs(epsg, 4326, always_xy=True).transform_bounds(
        minx, miny, maxx, maxy, densify_pts=1000
    )
    assert _bounds(box, epsg, tight=False).outer == pytest.approx(exact, abs=0.01)


def test_a_collection_with_points_around_a_pole_matches_their_min_max() -> None:
    """The pole inside the box gives it every longitude, which no point has to hold."""
    to_3031 = Transformer.from_crs(4326, 3031, always_xy=True)
    points = [to_3031.transform(lon, -88.0) for lon in (-150, -60, 40, 130)]
    xs, ys = [x for x, _ in points], [y for _, y in points]
    groups = [(x, y, x, y) for x, y in points]
    box = [min(xs), min(ys), max(xs), max(ys)]
    geo = Geo(bbox=box, epsg=3031, crs=CRS.from_epsg(3031), parts=lambda: groups)
    polar = wgs84_bounds(geo)
    assert polar is not None
    other = _bounds([1000 * _KM, 1000 * _KM, 1001 * _KM, 1001 * _KM], 3031, tight=False)
    data = {"extent": {"spatial": {"bbox": [[-150.0, -88.0, 130.0, other.outer[3]]]}}}
    node = Node(PurePosixPath("c.json"), Path("c.json"), "collection", "c", data)
    assert not check_collection_extent(node, [polar, other])
