"""A native row group of null or empty geometries has no position, so it needs no statistics."""

from __future__ import annotations

import re
import struct
import tempfile
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.data.formats import geoparquet
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_ORDERING, DAT_ROWGROUP_STATS
from rashid_core.model import Severity
from tests.integration import _data_assets as assets

_REAL = shapely.to_wkb(shapely.Point(4.5, 50.5))
#: Every form of a row with no position, in the WKB that common writers give.
_EMPTY = (
    None,
    *(
        shapely.to_wkb(shapely.from_wkt(f"{kind} EMPTY"))
        for kind in ("POINT", "LINESTRING", "POLYGON", "MULTIPOLYGON", "GEOMETRYCOLLECTION")
    ),
)
_GROUP = 3
_ROWS = st.lists(st.sampled_from([_REAL, *_EMPTY]), min_size=_GROUP, max_size=_GROUP)


def _write(path: Path, rows: list[bytes | None], *, statistics: bool = True) -> None:
    storage = pa.array(rows, type=pa.binary())
    geometry = pa.ExtensionArray.from_storage(assets._wkb_geometry_type(), storage)
    table = pa.table({"geometry": geometry})
    pq.write_table(table, path, row_group_size=_GROUP, write_statistics=statistics)


def _errors(path: Path) -> list[str]:
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        defects = geoparquet.check_geoparquet("data", files)
    return [d.rule_id for d in defects if d.severity is Severity.ERROR]


@given(st.lists(_ROWS, min_size=1, max_size=4))
@example([[_EMPTY[1]] * _GROUP])
@example([[_EMPTY[3]] * _GROUP, [_REAL] * _GROUP])
@example([[None, _EMPTY[1], _EMPTY[3]]])
def test_a_group_without_a_position_is_left_out(groups: list[list[bytes | None]]) -> None:
    groups = [*groups, [_REAL] * _GROUP]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        _write(path, [row for group in groups for row in group])
        assert _errors(path) == []
        with pq.ParquetFile(path) as parquet:
            found = geoparquet._native_bboxes(parquet, {"primary_column": "geometry"})
    assert found is not None
    assert found[1] == [i for i, group in enumerate(groups) if _REAL in group]


@given(st.lists(st.sampled_from(_EMPTY), min_size=1, max_size=3 * _GROUP) | st.just(_EMPTY * 50))
def test_a_file_without_any_position_has_no_finding(rows: list[bytes | None]) -> None:
    """Its rows have no spatial order, so they are not read again to judge it."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        _write(path, rows)
        with (
            AssetFiles(Locator(is_remote=False, source=str(path))) as files,
            mock.patch.object(geoparquet, "_row_bboxes", side_effect=AssertionError),
        ):
            assert geoparquet.check_geoparquet("data", files) == []


@pytest.mark.parametrize("rows", [3, 300])
def test_a_second_column_without_statistics_does_not_give_the_first_one_an_order(
    tmp_path: Path, rows: int
) -> None:
    path = tmp_path / "a.parquet"
    storage: dict[str, list[bytes | None]] = {
        "geometry": [_EMPTY[1]] * rows,
        "other": [_REAL] * rows,
    }
    columns = {
        name: pa.ExtensionArray.from_storage(
            assets._wkb_geometry_type(), pa.array(values, pa.binary())
        )
        for name, values in storage.items()
    }
    pq.write_table(pa.table(columns), path, write_statistics=["geometry"])
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = geoparquet.check_geoparquet("data", files)
    assert [(d.rule_id, d.severity) for d in found] == [(DAT_ROWGROUP_STATS, Severity.ERROR)]


def test_the_ordering_warning_numbers_the_groups_of_the_file(tmp_path: Path) -> None:
    """A group left out does not shift the numbers of the groups after it."""
    path = tmp_path / "a.parquet"
    points = [struct.pack("<BIdd", 1, 1, x, y) for x, y in assets.interleaved_points(8 * _GROUP)]
    _write(path, [_EMPTY[1]] * _GROUP + points)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        (warning,) = [
            d for d in geoparquet.check_geoparquet("data", files) if d.rule_id == DAT_ORDERING
        ]
    named = re.search(r"largest boxes are row groups ([\d, ]+), counted", warning.message)
    assert named is not None, warning.message
    assert "0" not in named[1].split(", ")


@given(_ROWS)
@example([_REAL, None, None])
def test_only_a_group_without_a_position_needs_no_statistics(rows: list[bytes | None]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        _write(path, rows)
        with pq.ParquetFile(path) as parquet:
            assert geoparquet._holds_no_geometry(parquet, 0, "geometry") is (_REAL not in rows)


@given(_ROWS)
def test_a_real_geometry_without_statistics_is_an_error(rows: list[bytes | None]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        _write(path, [*rows, _REAL], statistics=False)
        assert _errors(path) == [DAT_ROWGROUP_STATS]


@pytest.mark.parametrize("blob", [b"", b"not WKB", _REAL[:-1]])
def test_bytes_that_are_not_wkb_do_not_prove_a_group_empty(tmp_path: Path, blob: bytes) -> None:
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"geometry": pa.array([None, blob], pa.binary())}), path)
    with pq.ParquetFile(path) as parquet:
        assert geoparquet._holds_no_geometry(parquet, 0, "geometry") is False
