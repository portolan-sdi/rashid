"""The ``geo`` bbox is right exactly when it is the extent of the rows (PTL-DAT-026)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from hypothesis import assume, given
from hypothesis import strategies as st

from rashid_core import validate
from rashid_core.ids import DAT_GEO_BBOX
from tests.conftest import findings_for
from tests.integration.test_declared_crs import parquet_item

_Point = tuple[float, float]


def _wrapped(longitude: float) -> float:
    return longitude - 360 if longitude > 180 else longitude


def _count(
    points: list[_Point],
    stated: list[float],
    epsg: int = 4326,
    rows: int = 2,
    bboxes: list[tuple[float, float, float, float]] | None = None,
) -> int:
    with TemporaryDirectory() as tmp:
        root = parquet_item(
            Path(tmp),
            points=points,
            epsg=epsg,
            row_group_size=rows,
            bboxes=bboxes,
            geo_column={"bbox": stated},
        )
        return len(findings_for(validate(root), DAT_GEO_BBOX))


@st.composite
def _clusters(draw: st.DrawFn) -> tuple[list[_Point], list[float]]:
    """Points inside an arc of less than half a turn, and their bbox as GeoParquet writes it."""
    west = draw(st.floats(-180, 180))
    offsets = draw(st.lists(st.floats(0, 170), min_size=1, max_size=8))
    lats = draw(st.lists(st.floats(-89, 89), min_size=len(offsets), max_size=len(offsets)))
    points = [(_wrapped(west + o), lat) for o, lat in zip(offsets, lats, strict=True)]
    sides = [_wrapped(west + min(offsets)), _wrapped(west + max(offsets))]
    return points, [sides[0], min(lats), sides[1], max(lats)]


@given(data=_clusters(), rows=st.integers(1, 8))
def test_the_extent_of_the_rows_is_never_reported(
    data: tuple[list[_Point], list[float]], rows: int
) -> None:
    points, stated = data
    assert _count(points, stated, rows=rows) == 0
    plain = [min(x for x, _ in points), stated[1], max(x for x, _ in points), stated[3]]
    assert _count(points, plain, rows=rows) == 0


@given(
    west=st.floats(-180, 180),
    rows=st.lists(st.tuples(st.floats(0, 160), st.floats(0.1, 20)), min_size=1, max_size=8),
    size=st.integers(1, 8),
)
def test_rows_that_cross_the_antimeridian_never_make_a_right_bbox_wrong(
    west: float, rows: list[_Point], size: int
) -> None:
    """Each row has its own box, and one that crosses has xmin > xmax."""
    boxes = [(_wrapped(west + a), 0.0, _wrapped(west + a + width), 1.0) for a, width in rows]
    sides = min(a for a, _ in rows), max(a + width for a, width in rows)
    points = [(box[0], 0.0) for box in boxes]
    stated = [_wrapped(west + sides[0]), 0.0, _wrapped(west + sides[1]), 1.0]
    assert _count(points, stated, rows=size, bboxes=boxes) == 0
    if 180 > stated[0] > stated[2] > -180:
        assert _count(points, [-180.0, 0.0, 180.0, 1.0], rows=size, bboxes=boxes) == 0


@given(data=_clusters(), shift=st.floats(1, 80), side=st.sampled_from([1, 3]))
def test_a_shifted_latitude_is_always_reported(
    data: tuple[list[_Point], list[float]], shift: float, side: int
) -> None:
    points, stated = data
    stated[side] += shift if side == 3 else -shift
    assert _count(points, stated) == 1


@given(
    corners=st.lists(st.tuples(st.floats(-2e6, 2e6), st.floats(-2e6, 2e6)), min_size=1, max_size=6),
    shift=st.floats(-1e6, 1e6),
    side=st.integers(0, 3),
)
def test_a_projected_bbox_is_reported_past_one_kilometre(
    corners: list[_Point], shift: float, side: int
) -> None:
    assume(abs(abs(shift) - 1000) > 1)
    xs, ys = zip(*corners, strict=True)
    stated = [min(xs), min(ys), max(xs), max(ys)]
    stated[side] += shift
    assert _count(corners, stated, epsg=32631) == (abs(shift) > 1000)
