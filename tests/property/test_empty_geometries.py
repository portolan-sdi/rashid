"""An empty geometry has no position, whether its covering box is null or NaN."""

from __future__ import annotations

import math
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.data.formats import geoparquet
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import Locator
from tests.integration import _data_assets as assets

_ROWS = 400


def _findings(path: Path) -> list[tuple[str, str]]:
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        defects = geoparquet.check_geoparquet("data", files)
    return [(d.rule_id, d.severity.value) for d in defects]


@given(
    empty=st.sets(st.integers(0, _ROWS - 1), max_size=40),
    empty_groups=st.sets(st.integers(0, 9), max_size=10),
    ordered=st.booleans(),
    group_size=st.sampled_from([40, 400]),
)
@example(empty={k * 40 for k in range(10)}, empty_groups=set(), ordered=False, group_size=400)
@example(empty=set(), empty_groups={3}, ordered=True, group_size=40)
def test_nan_and_null_boxes_give_the_same_findings(
    empty: set[int], empty_groups: set[int], ordered: bool, group_size: int
) -> None:
    points = assets.scattered_points(_ROWS)
    points = assets.hilbert_sorted(points) if ordered else points
    rows = empty | {row for group in empty_groups for row in range(group * 40, group * 40 + 40)}
    with tempfile.TemporaryDirectory() as tmp:
        null, nan = Path(tmp) / "null.parquet", Path(tmp) / "nan.parquet"
        assets.write_geoparquet(null, points=points, row_group_size=group_size, null_rows=rows)
        assets.write_geoparquet(nan, points=points, row_group_size=group_size, nan_rows=rows)
        assert _findings(nan) == _findings(null)


@given(st.integers(0, 3))
def test_one_nan_corner_makes_a_box_no_box(corner: int) -> None:
    box = [4.0, 50.0, 5.0, 51.0]
    box[corner] = math.nan
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        west, south, east, north = box
        bboxes = [(west, south, east, north), (4.0, 50.0, 5.0, 51.0)]
        assets.write_geoparquet(path, points=[(4.5, 50.5)] * 2, bboxes=bboxes)
        with pq.ParquetFile(path) as parquet:
            geo = geoparquet.geo_metadata(parquet)
            assert isinstance(geo, dict)
            found = geoparquet._covering_row_bboxes(parquet, geo)
        assert found == [None, (4.0, 50.0, 5.0, 51.0)]


@pytest.mark.parametrize(
    ("corners", "expected"),
    [
        (["4.5"] * 4, [(4.5, 4.5, 4.5, 4.5)]),
        (["west"] * 4, None),
        ([None, "west", "west", "west"], [None]),
    ],
)
def test_covering_leaves_that_hold_text(
    tmp_path: Path, corners: list[str | None], expected: object
) -> None:
    """Text that is a number is a corner; other text leaves the row boxes unreadable."""
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=[(4.5, 4.5)])
    table = pq.read_table(path)
    names = ["xmin", "ymin", "xmax", "ymax"]
    leaves = pa.StructArray.from_arrays([pa.array([c], pa.string()) for c in corners], names=names)
    pq.write_table(table.set_column(table.schema.get_field_index("bbox"), "bbox", leaves), path)
    with pq.ParquetFile(path) as parquet:
        geo = geoparquet.geo_metadata(parquet)
        assert isinstance(geo, dict)
        assert geoparquet._covering_row_bboxes(parquet, geo) == expected


@pytest.mark.parametrize("ordered", [True, False])
def test_a_shuffled_file_with_a_nan_box_in_each_chunk_is_not_ordered(
    tmp_path: Path, ordered: bool
) -> None:
    """A NaN chunk box makes every comparison false, which must not read as a perfect order."""
    points = assets.scattered_points(_ROWS)
    points = assets.hilbert_sorted(points) if ordered else points
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(
        path, points=points, row_group_size=_ROWS, nan_rows={k * 40 for k in range(10)}
    )
    warned = [f for f in _findings(path) if f == ("PTL-DAT-006", "warning")]
    assert bool(warned) is not ordered


class _Reads:
    """A Parquet file that records each row group read."""

    def __init__(self, path: Path) -> None:
        self._file = pq.ParquetFile(path)
        self.groups: list[int] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._file, name)

    def read_row_group(self, group: int, **options: Any) -> Any:
        self.groups.append(group)
        return self._file.read_row_group(group, **options)


def _covering(path: Path) -> tuple[Any, list[int]]:
    with closing(_Reads(path)) as parquet:
        geo = geoparquet.geo_metadata(parquet)
        assert isinstance(geo, dict)
        return geoparquet._covering_bboxes(parquet, geo), parquet.groups


def test_only_a_row_group_without_statistics_is_read(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    points = assets.ordered_points(12)
    assets.write_geoparquet(path, points=points, nan_rows={0, 4, 5})
    found, read = _covering(path)
    assert found is not None
    assert found[1] == [0, 1, 3, 4, 5]
    assert read == [2]
    assets.write_geoparquet(path, points=points, nan_rows={0}, null_rows={4, 5})
    assert _covering(path)[1] == []


@given(st.sets(st.integers(0, 11), max_size=11))
def test_real_boxes_without_statistics_still_fail(empty: set[int]) -> None:
    """Every row group here lacks statistics, and at least one of them holds a real box."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        assets.write_geoparquet(path, points=assets.ordered_points(12), nan_rows=empty)
        pq.write_table(pq.read_table(path), path, row_group_size=2, write_statistics=False)
        assert _covering(path)[0] is None
        assert ("PTL-DAT-007", "error") in _findings(path)


@given(
    st.lists(
        st.lists(st.sampled_from([4.5, math.nan, None]), min_size=4, max_size=4),
        min_size=1,
        max_size=4,
    )
)
@example([[4.5, 4.5, 4.5, 4.5], [math.nan] * 4])
@example([[math.nan, 4.5, 4.5, 4.5], [4.5, 4.5, 4.5, None]])
def test_a_row_group_is_empty_when_each_box_lacks_a_corner(rows: list[list[float | None]]) -> None:
    names = ["xmin", "ymin", "xmax", "ymax"]
    leaves = [pa.array(column, pa.float64()) for column in zip(*rows, strict=True)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        pq.write_table(pa.table({"bbox": pa.StructArray.from_arrays(leaves, names=names)}), path)
        with pq.ParquetFile(path) as parquet:
            found = geoparquet._holds_no_box(parquet, 0, [f"bbox.{n}" for n in names])
    assert found is not any(row == [4.5] * 4 for row in rows)


def test_a_column_named_like_a_covering_leaf_is_not_a_corner(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    names = ["xmin", "ymin", "xmax", "ymax"]
    box = pa.StructArray.from_arrays([pa.array([4.5])] * 4, names=names)
    pq.write_table(pa.table({"bbox": box, "bbox.xmin": [math.nan]}), path)
    paths = [f"bbox.{name}" for name in names]
    with pq.ParquetFile(path) as parquet:
        assert not geoparquet._holds_no_box(parquet, 0, paths)


def test_an_unreadable_row_group_does_not_prove_it_empty() -> None:
    assert geoparquet._holds_no_box(None, 0, ["bbox.xmin"]) is False
