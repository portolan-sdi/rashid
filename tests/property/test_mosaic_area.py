"""PTL-VIZ-007: a box has an area only when it is a valid box, and the area is its own."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from rashid_core.rules.viz import _bbox_area

_DEGREES = st.integers(-8, 8).map(lambda step: 50 * step)


@given(west=_DEGREES, south=_DEGREES, east=_DEGREES, north=_DEGREES)
def test_a_box_has_an_area_only_with_a_width_and_a_height(
    west: int, south: int, east: int, north: int
) -> None:
    width = east - west if east >= west else east - west + 360
    area = width * (north - south) if width > 0 and north > south else None
    assert _bbox_area([west, south, east, north]) == area
