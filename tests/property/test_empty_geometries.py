"""An empty geometry has no position, whether its covering box is null or NaN."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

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
    empty=st.sets(st.integers(0, _ROWS - 1), max_size=39),
    ordered=st.booleans(),
    group_size=st.sampled_from([40, 400]),
)
@example(empty={k * 40 for k in range(10)}, ordered=False, group_size=400)
def test_nan_and_null_boxes_give_the_same_findings(
    empty: set[int], ordered: bool, group_size: int
) -> None:
    points = assets.scattered_points(_ROWS)
    points = assets.hilbert_sorted(points) if ordered else points
    with tempfile.TemporaryDirectory() as tmp:
        null, nan = Path(tmp) / "null.parquet", Path(tmp) / "nan.parquet"
        assets.write_geoparquet(null, points=points, row_group_size=group_size, null_rows=empty)
        assets.write_geoparquet(nan, points=points, row_group_size=group_size, nan_rows=empty)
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
