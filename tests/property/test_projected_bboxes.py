"""The WGS84 bbox of the points in a file is right in every CRS, and a moved one is wrong."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import numpy as np
from hypothesis import assume, example, given
from hypothesis import strategies as st
from pyproj import CRS, Transformer

from rashid_core.data.formats.spatial import Geo, bbox_within, wgs84_bounds

_Area = tuple[float, float, float, float]
_Point = tuple[float, float]

#: A window in degrees inside the area of use of each CRS.
_AREAS: dict[str, _Area] = {
    "EPSG:3857": (-180, -80, 180, 80),
    "EPSG:6933": (-179, -80, 179, 80),
    "EPSG:3035": (-15, 33, 40, 70),
    "EPSG:5070": (-125, 25, -67, 49),
    "EPSG:3978": (-140, 42, -53, 83),
    "EPSG:3577": (113, -43, 153, -10),
    "EPSG:32633": (10, 0, 20, 80),
    "EPSG:2193": (166, -47, 179, -34),
    "EPSG:28992": (3.3, 50.7, 7.2, 53.5),
    "EPSG:3832": (120, -40, 179.9, 40),
    "EPSG:4267": (-170, 20, -60, 70),  # NAD27, in degrees but not WGS84
    "EPSG:4807": (-5, 42, 9, 51),  # NTF (Paris), in grads from another meridian
    "ESRI:54009": (-100, -70, 100, 70),
}
#: A wide box can have corners off the oval map, or past 180 degrees, and then gives no bounds.
_UNCHECKED = {"ESRI:54009", "EPSG:2193"}
_UNIT = st.floats(0, 1)


@st.composite
def _windows(draw: st.DrawFn) -> tuple[str, list[_Point]]:
    """A CRS, and points in a window of its area that can be small or the whole area."""
    name = draw(st.sampled_from(sorted(_AREAS)))
    west, south, east, north = _AREAS[name]
    size = draw(st.sampled_from([0.03, 0.3, 1.0]))
    left, bottom = draw(_UNIT) * (1 - size), draw(_UNIT) * (1 - size)
    fractions = draw(st.lists(st.tuples(_UNIT, _UNIT), min_size=1, max_size=12))
    return name, [
        (west + (left + x * size) * (east - west), south + (bottom + y * size) * (north - south))
        for x, y in fractions
    ]


def _envelope(x: Any, y: Any) -> list[float]:
    return [float(np.min(x)), float(np.min(y)), float(np.max(x)), float(np.max(y))]


def _stored(name: str, points: list[_Point]) -> tuple[list[float], list[float], Transformer]:
    """The bbox of the points in the CRS, their WGS84 bbox, and the way back to WGS84."""
    crs = CRS.from_user_input(name)
    lon, lat = np.array(points).T
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
    back = Transformer.from_crs(crs, 4326, always_xy=True)
    return _envelope(x, y), _envelope(*back.transform(x, y)), back


def _accepts(name: str, native: list[float], declared: list[float]) -> bool | None:
    """The verdict of rashid, which sees only the bbox of the file; None without one."""
    crs = CRS.from_user_input(name)
    bounds = wgs84_bounds(Geo(bbox=native, epsg=crs.to_epsg(), crs=crs))
    return None if bounds is None else bbox_within(declared, bounds)


@given(data=_windows())
@example(data=("EPSG:3035", [(-15, 33), (10, 70), (40, 33)]))
@example(data=("EPSG:5070", [(-125, 49), (-96, 49), (-67, 49), (-96, 25)]))
@example(data=("EPSG:3978", [(-95, 83), (-95, 42), (-140, 60), (-53, 60)]))
def test_the_bbox_of_the_points_is_right(data: tuple[str, list[_Point]]) -> None:
    name, points = data
    native, declared, _ = _stored(name, points)
    assert _accepts(name, native, declared) is not False
    if name not in _UNCHECKED:
        assert _accepts(name, native, declared)


@given(
    data=_windows(),
    side=st.integers(0, 3),
    inward=st.booleans(),
    extra=st.floats(0.05, 5),
)
@example(data=("EPSG:3857", [(5, 50), (6, 51)]), side=0, inward=False, extra=1)
@example(data=("EPSG:28992", [(4, 51), (6, 53)]), side=3, inward=True, extra=0.05)
@example(data=("EPSG:3832", [(170, -20), (179, -15)]), side=2, inward=True, extra=1)
def test_a_side_that_is_moved_past_what_the_file_allows_is_wrong(
    data: tuple[str, list[_Point]], side: int, inward: bool, extra: float
) -> None:
    """Each edge of the stored box touches a point, which can be anywhere on that edge."""
    name, points = data
    native, declared, back = _stored(name, points)
    minx, miny, maxx, maxy = native
    along_x, along_y = np.linspace(minx, maxx, 200), np.linspace(miny, maxy, 200)
    edges = [
        _envelope(*back.transform(x, y))
        for x, y in (
            (np.full(200, minx), along_y),
            (np.full(200, maxx), along_y),
            (along_x, np.full(200, miny)),
            (along_x, np.full(200, maxy)),
        )
    ]
    assume(np.isfinite(edges).all())
    low, other = side < 2, (side + 2) % 4
    if inward:  # past the whole of the nearest edge
        nearest = (min if low else max)(edge[other] for edge in edges)
        declared[side] = nearest + (extra if low else -extra)
        assume(declared[0] <= declared[2] and declared[1] <= declared[3])
    else:
        declared[side] = (min if low else max)(edge[side] for edge in edges)
        declared[side] -= extra if low else -extra
    assume(declared[0] >= -180 and declared[2] <= 180)
    assert not _accepts(name, native, declared)
