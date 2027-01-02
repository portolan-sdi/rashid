"""PTL-DAT-005 compares longitudes on a circle: whole-degree boxes against sets of degree cells."""

from __future__ import annotations

import math
import random
from pathlib import Path, PurePosixPath

from hypothesis import example, given
from hypothesis import strategies as st
from pyproj import CRS, Transformer

from rashid_core.catalog import Node
from rashid_core.data.formats.spatial import (
    Geo,
    Wgs84Bounds,
    bbox_union,
    bbox_within,
    check_collection_extent,
    shortest_arc_union,
    wgs84_bounds,
    wrapped_bbox,
)

_SOUTH, _NORTH = -10.0, 10.0


_PDC = Transformer.from_crs(3832, 4326, always_xy=True)


def _from_150(longitude: int) -> float:
    """PROJ takes input longitudes within half a turn of the central meridian."""
    return float(longitude - 360 if longitude > 180 else longitude)


def _box(west: float, width: float) -> list[float]:
    return [float(west), _SOUTH, float(west + width), _NORTH]


#: A file box: west in range, east past 180 when it crosses.
_FILES = st.builds(_box, st.integers(-180, 179), st.integers(1, 360))
#: A box wide of the antimeridian, as a plain min/max comparison handles it.
_PLAIN = (
    st.tuples(st.integers(-179, 179), st.integers(-179, 179))
    .filter(lambda edges: edges[0] < edges[1])
    .map(lambda edges: _box(edges[0], edges[1] - edges[0]))
)
_TIGHT = st.booleans()


def _cells(box: list[float]) -> set[int]:
    """The one-degree cells a whole-degree box covers."""
    west, _, east, _ = box
    width = round(east - west) % 360 if east < west else round(east - west)
    return {(round(west) + i) % 360 for i in range(width)}


def _bounds(box: list[float], tight: bool, epsg: int = 4326) -> Wgs84Bounds:
    bounds = wgs84_bounds(Geo(bbox=box, epsg=epsg, crs=CRS.from_epsg(epsg), tight=tight))
    assert bounds is not None
    return bounds


def _collection_matches(declared: list[float], boxes: list[Wgs84Bounds]) -> bool:
    data = {"type": "Collection", "extent": {"spatial": {"bbox": [declared]}}}
    node = Node(PurePosixPath("c.json"), Path("c.json"), "collection", "c", data)
    return not check_collection_extent(node, boxes)


def _hides_a_split(declared: list[float], file: list[float]) -> bool:
    """A min/max box in [-180, 180] whose data may lie on both sides of the antimeridian."""
    west, east = declared[0], declared[2]
    if file[2] - file[0] < 360:  # a bbox can end at the antimeridian that the file starts at
        west, east = 180 if west == -180 else west, -180 if east == 180 else east
    return (
        file[2] <= 180
        and east < west <= file[2]
        and east >= file[0]
        and len(_cells(declared)) < len(_cells(file))
    )


@given(_FILES, _TIGHT, st.sampled_from([4326, 4269, 4322]), st.integers(-1, 0))
@example(_box(0, 359.985), False, 4326, 0)
def test_a_file_matches_its_own_wrapped_bbox(
    file: list[float], tight: bool, epsg: int, turns: int
) -> None:
    west, _, east, _ = file
    turned = _box(west + 360 * turns, east - west)
    declared = [west, _SOUTH, east - 360 if east > 180 else east, _NORTH]
    if east - west >= 359.98:
        declared = [-180.0, _SOUTH, 180.0, _NORTH]
    assert bbox_within(declared, _bounds(turned, tight, epsg))


@given(_FILES, _FILES)
def test_a_loose_file_accepts_exactly_the_boxes_inside_it(
    declared: list[float], file: list[float]
) -> None:
    """Wide boxes that pass 180 are left out: a 0 to 360 file can also hide a split at 0."""
    declared = wrapped_bbox(declared)
    if file[2] > 180 and file[2] - file[0] > 180:
        file = _box(file[0], 180)
    expected = _cells(declared) <= _cells(file) or _hides_a_split(declared, file)
    assert bbox_within(declared, _bounds(file, tight=False)) is expected


@given(_FILES, _FILES)
def test_a_tight_file_accepts_only_its_own_footprint(
    declared: list[float], file: list[float]
) -> None:
    declared = wrapped_bbox(declared)
    if file[2] > 180 and file[2] - file[0] > 180:
        file = _box(file[0], 180)
    expected = _cells(declared) == _cells(file) or _hides_a_split(declared, file)
    assert bbox_within(declared, _bounds(file, tight=True)) is expected


@given(_FILES, _FILES, _TIGHT, st.integers(-2, 2))
@example(_box(170, 20), _box(-175, 350), True, 1)
def test_whole_turns_of_the_file_do_not_change_the_verdict(
    declared: list[float], file: list[float], tight: bool, turns: int
) -> None:
    turned = _box(file[0] + 360 * turns, file[2] - file[0])
    declared = wrapped_bbox(declared)
    assert bbox_within(declared, _bounds(file, tight)) is bbox_within(
        declared, _bounds(turned, tight)
    )


@given(st.integers(-29, 328), st.data())
def test_a_projected_file_is_checked_unless_it_crosses(west: int, data: st.DataObject) -> None:
    """PDC Mercator runs from 30W east to 330E, so its boxes cross the antimeridian in one piece."""
    east = data.draw(st.integers(west + 1, 329))
    x0, x1 = _PDC.transform([_from_150(west), _from_150(east)], [0, 0], direction="INVERSE")[0]
    native = [x0, -1_113_194.9, x1, 1_113_194.9]
    bounds = wgs84_bounds(Geo(bbox=native, epsg=3832, crs=CRS.from_epsg(3832)))
    if west < 180 < east:
        assert bounds is None
    elif 180 not in (west, east):
        assert bounds is not None
        _, south, _, north = bounds.outer
        turn = 360 if west > 180 else 0
        assert bbox_within([west - turn, south, east - turn, north], bounds)
        assert not bbox_within([west - turn - 1, south, east - turn, north], bounds)
        assert not bbox_within([west - turn, south, east - turn + 1, north], bounds)


@given(st.integers(1, 359))
def test_a_bbox_that_ends_at_180_does_not_match_a_world_file(width: int) -> None:
    """It touches both edges of the file only because they are one meridian."""
    world = _bounds([-180.0, _SOUTH, 180.0, _NORTH], tight=True)
    assert not bbox_within([180.0 - width, _SOUTH, 180.0, _NORTH], world)
    assert not bbox_within([-180.0, _SOUTH, -180.0 + width, _NORTH], world)


@given(st.sampled_from([-180, 0]), st.integers(181, 359))
def test_a_bbox_across_the_gap_of_a_min_max_file_matches(west: int, width: int) -> None:
    """Two rows at the ends of the file lie in the short bbox, even when it ends at the seam."""
    file = [float(west), _SOUTH, float(west + width), _NORTH]
    short = wrapped_bbox([file[2] - 360, _SOUTH, file[0], _NORTH])
    assert bbox_within(short, _bounds(file, tight=True))


@given(_FILES)
def test_a_file_bbox_that_says_it_crosses_hides_no_split(file: list[float]) -> None:
    """A west > east file bbox is exact, so the same bbox with swapped edges is wrong."""
    west, south, east, north = wrapped_bbox(file)
    if west > east:
        bounds = _bounds([west, south, east, north], tight=True)
        assert bbox_within([west, south, east, north], bounds)
        assert not bbox_within([east, south, west, north], bounds)


@given(_PLAIN, _PLAIN, _TIGHT)
def test_plain_boxes_compare_as_plain_numbers(
    declared: list[float], file: list[float], tight: bool
) -> None:
    inside = file[0] <= declared[0] and declared[2] <= file[2]
    expected = declared == file if tight else inside
    assert bbox_within(declared, _bounds(file, tight)) is expected


@given(
    st.lists(_PLAIN.filter(lambda box: box[2] - box[0] <= 90), min_size=1, max_size=4),
    _FILES,
    st.tuples(st.integers(-3, 3), st.integers(-3, 3)),
)
@example([_box(-120, 10), _box(60, 10)], _box(-120, 190), (0, 0))
def test_row_groups_allow_the_min_max_or_a_shortest_arc(
    groups: list[list[float]], declared: list[float], errors: tuple[int, int]
) -> None:
    """Row groups show where the data is, so a bbox that misses one or claims more is wrong."""
    plain, arc = list(bbox_union(groups)), shortest_arc_union(groups)
    geo = Geo(bbox=plain, epsg=4326, crs=CRS.from_epsg(4326), parts=lambda: groups)
    bounds = wgs84_bounds(geo)
    assert bounds is not None
    held = set().union(*map(_cells, groups))
    near = _box(arc[0] + errors[0], max(1, arc[2] - arc[0] + errors[1] - errors[0]))
    for box in (declared, near):
        cells = _cells(box)
        shortest = held <= cells and len(cells) == len(_cells(arc))
        assert bbox_within(wrapped_bbox(box), bounds) is (shortest or cells == _cells(plain))


@given(st.lists(_FILES, min_size=1, max_size=5), st.randoms(use_true_random=False))
def test_the_union_leaves_out_exactly_the_widest_gap(
    boxes: list[list[float]], rng: random.Random
) -> None:
    union = shortest_arc_union(boxes)
    held = set().union(*map(_cells, boxes))
    widest = run = 0
    for cell in range(720):
        run = 0 if cell % 360 in held else run + 1
        widest = max(widest, run)
    assert held <= _cells(union)
    assert len(_cells(union)) == 360 - widest
    assert _cells(shortest_arc_union([union])) == _cells(union)
    shuffled = rng.sample(boxes, len(boxes))
    assert len(_cells(shortest_arc_union(shuffled))) == 360 - widest


@given(st.lists(_FILES, min_size=1, max_size=5), _TIGHT)
def test_a_collection_accepts_the_shortest_arc_of_its_assets(
    boxes: list[list[float]], tight: bool
) -> None:
    bounds = [_bounds(box, tight) for box in boxes]
    assert _collection_matches(wrapped_bbox(shortest_arc_union(boxes)), bounds)
    if any(wrapped_bbox(box)[0] > wrapped_bbox(box)[2] for box in boxes):
        assert _collection_matches([-180.0, _SOUTH, 180.0, _NORTH], bounds)


@given(st.lists(_PLAIN, min_size=1, max_size=5), _PLAIN, _TIGHT)
def test_a_plain_collection_keeps_the_min_max_verdict(
    boxes: list[list[float]], other: list[float], tight: bool
) -> None:
    bounds = [_bounds(box, tight) for box in boxes]
    union = list(bbox_union(boxes))
    assert _collection_matches(union, bounds)
    if tight:
        assert _collection_matches(other, bounds) is (other == union)
    else:
        inside = union[0] <= other[0] and other[2] <= union[2]
        meets = any(other[0] <= box[2] and box[0] <= other[2] for box in boxes)
        assert _collection_matches(other, bounds) or not (inside and meets)
        assert meets or not _collection_matches(other, bounds)


@given(
    st.integers(-180, 179),
    st.lists(st.tuples(st.integers(0, 60), st.integers(1, 60)), min_size=1, max_size=4),
    st.sampled_from(["west", "east"]),
    st.integers(-20, 20).filter(bool),
)
def test_a_collection_rejects_an_extent_with_one_wrong_edge(
    origin: int, parts: list[tuple[int, int]], side: str, error: int
) -> None:
    """Wherever the assets lie, a tight extent that is off by a degree or more is reported."""
    boxes = [_box(origin + start, width) for start, width in parts]
    west, _, east, _ = shortest_arc_union(boxes)
    west, east = (west + error, east) if side == "west" else (west, east + error)
    if west < east:
        declared = wrapped_bbox([west, _SOUTH, east, _NORTH])
        assert not _collection_matches(declared, [_bounds(box, tight=True) for box in boxes])


@given(st.sampled_from([math.inf, -math.inf, math.nan, 1e17, -1e17, 1e300]), st.integers(0, 3))
def test_a_bbox_with_an_edge_that_is_no_coordinate_never_matches(value: float, edge: int) -> None:
    declared = [170.0, _SOUTH, -170.0, _NORTH]
    declared[edge] = value
    for file in (_box(200, 100), _box(160, 40), _box(-180, 360)):
        assert not bbox_within(declared, _bounds(file, tight=False))
        assert not bbox_within(declared, _bounds(file, tight=True))


@st.composite
def _spread(draw: st.DrawFn) -> list[list[float]]:
    """One to four boxes that together span at most 160 degrees, counted from longitude 0."""
    boxes = []
    for _ in range(draw(st.integers(1, 4))):
        west, south = draw(st.floats(0, 120)), draw(st.floats(-85, 70))
        width, height = draw(st.floats(0, 40)), draw(st.floats(0, 15))
        boxes.append([west, south, west + width, south + height])
    return boxes


def _turned(box: list[float], angle: float) -> list[float]:
    """The box further east, as a writer states it: west > east when it then crosses."""
    west, south, east, north = box[0] + angle, box[1], box[2] + angle, box[3]
    return [west - 360 * (west > 180), south, east - 360 * (east > 180), north]


@given(
    boxes=_spread(),
    angle=st.floats(-180, 180),
    side=st.integers(0, 3),
    error=st.floats(0.05, 4),
    outward=st.booleans(),
)
@example([[0, 0, 10, 10], [15, 0, 20, 10]], 168.0, 2, 1.0, True)
@example([[0, 0, 10, 10]], 175.0, 1, 1.0, False)
@example([[0, 0, 10, 10]], 180.0, 0, 1.0, False)
def test_an_extent_is_right_or_wrong_at_every_longitude(
    boxes: list[list[float]], angle: float, side: int, error: float, outward: bool
) -> None:
    bounds = [_bounds(_turned(box, angle), tight=True) for box in boxes]
    union = [f(box[i] for box in boxes) for i, f in enumerate((min, min, max, max))]
    assert _collection_matches(_turned(union, angle), bounds)
    union[side] += error if outward is (side >= 2) else -error
    if union[0] <= union[2] and union[1] <= union[3]:
        assert not _collection_matches(_turned(union, angle), bounds)
