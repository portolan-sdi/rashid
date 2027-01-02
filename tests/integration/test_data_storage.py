"""Cloud-native storage rules: COG validity and statistics, and GeoParquet layout.

Drives the checks on generated assets: a conformant one is clean, each variant raises its rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import warnings
from collections.abc import Iterator
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")
pytest.importorskip("rio_cogeo")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import rasterio.shutil
from click.testing import CliRunner
from pyproj import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_bounds

from rashid_core.catalog import Kind, Node
from rashid_core.cli import main
from rashid_core.data import checks as core_checks
from rashid_core.data._results import DataDefect, DataResults
from rashid_core.data.formats import checks, geoparquet, partitions, raster
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import AssetReader, Locator
from rashid_core.data.storage import check_bytes
from rashid_core.ids import (
    DAT_CLASS_COLORS,
    DAT_COG,
    DAT_COG_STATS,
    DAT_COLUMN_DESCRIPTIONS,
    DAT_GEOPARQUET_VERSION,
    DAT_ORDERING,
    DAT_OVERVIEW_FORMAT,
    DAT_OVERVIEWS,
    DAT_PARTITION_SCHEMA,
    DAT_ROWGROUP_SIZE,
    DAT_ROWGROUP_STATS,
    DAT_SCENE_MASK,
    DAT_SIZE,
    DAT_TABULAR,
    DAT_TILE_SIZE,
    DAT_UNAVAILABLE,
    DAT_VALID_PERCENT,
    DAT_VECTOR_COLUMNS,
)
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, resolve_pointer
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def _loc(path: Path) -> Locator:
    return Locator(is_remote=False, source=str(path))


def _files(path: Path) -> AssetFiles:
    return AssetFiles(_loc(path))


class _FileReader:
    """An asset reader backed by one local file, for driving check_node."""

    def __init__(self, href: str, path: Path) -> None:
        self._href = href
        self._path = path

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        return iter([self._path.read_bytes()]) if href == self._href else None

    def locate(self, node: Node, href: str) -> Locator | None:
        return _loc(self._path) if href == self._href else None


def _node_with_asset(asset: dict) -> Node:
    return Node(
        path=PurePosixPath("layers/scene/scene.json"),
        abs_path=Path("/nowhere/scene.json"),
        kind="item",
        id="scene",
        data={"type": "Feature", "bbox": [4.0, 50.0, 6.0, 52.0], "assets": {"a": asset}},
    )


def _geo(parquet: pq.ParquetFile) -> dict[str, Any]:
    """The parsed ``geo`` metadata, ``{}`` when absent; malformed metadata fails the test."""
    parsed = geoparquet.geo_metadata(parquet) or {}
    assert isinstance(parsed, dict), parsed
    return parsed


def _gpq(path: Path) -> list:
    return geoparquet.check_geoparquet("data", _files(path))


def _errors(defects: list) -> list:
    return [d for d in defects if d.severity is Severity.ERROR]


def _warnings(defects: list) -> list:
    return [d for d in defects if d.severity is Severity.WARNING]


def _ordering(defects: list) -> list:
    return [d for d in defects if d.rule_id == DAT_ORDERING]


def test_a_chunk_with_no_boxed_row_contributes_no_box() -> None:
    boxes: list = [(float(i), 0.0, float(i), 1.0) for i in range(20)]
    boxes[4] = boxes[5] = None
    assert len(geoparquet._chunked_bboxes(boxes)[0]) == 9


def test_a_row_without_a_box_stays_in_its_chunk() -> None:
    """A null covering value keeps its slot and does not extend the chunk's box."""
    boxes: list = [(float(i), 0.0, float(i), 1.0) for i in range(20)]
    boxes[3] = None  # would have closed chunk 1 at x=3
    boxes[19] = None
    chunks, weights = geoparquet._chunked_bboxes(boxes)
    assert len(chunks) == 10
    assert chunks[1] == (2.0, 0.0, 2.0, 1.0)
    assert chunks[9] == (18.0, 0.0, 18.0, 1.0)
    assert weights[1] == 1.0  # the null row keeps its slot but adds no weight
    assert weights[9] == 1.0


@pytest.mark.parametrize(("sort", "verdict"), [(True, []), (False, [Severity.WARNING])])
def test_a_small_file_with_enough_rows_gets_a_verdict(
    tmp_path: Path, sort: bool, verdict: list[Severity]
) -> None:
    """No size floor: a kilobyte file with 400 rows is judged by the row check.

    Row order decides, not size, so the sorted copy passes and the shuffled one fails.
    """
    points = assets.scattered_points(400)
    if sort:
        points = assets.hilbert_sorted(points)
    path = tmp_path / "small.parquet"
    assets.write_geoparquet(path, points=points, row_group_size=len(points))
    assert path.stat().st_size < 5_000_000
    defects = _gpq(path)
    assert [d.severity for d in defects] == verdict
    if verdict:
        assert "split into 10 chunks in file order" in defects[0].message


def test_a_whole_chunk_of_null_boxes_is_left_out_and_said_so(tmp_path: Path) -> None:
    """Chunk 2 of ten holds only geometry-less rows: nine boxes, a nine-cell
    reference, and the message says how many chunks carried a box."""
    points = assets.scattered_points(2000)
    path = tmp_path / "chunk_of_nulls.parquet"
    assets.write_geoparquet(
        path, points=points, row_group_size=len(points), null_rows=set(range(400, 600))
    )
    defects = _gpq(path)
    assert [d.severity for d in defects] == [Severity.WARNING]
    assert "split into 10 chunks in file order, 9 of which carry a box" in defects[0].message
    assert "sized 10% of the chunk it lands in" in defects[0].message


def test_chunk_boundaries_follow_the_spec_for_an_uneven_row_count() -> None:
    """PORTO-FMT-006 pins chunk k to floor(k*N/10) <= i < floor((k+1)*N/10).

    ``numpy.array_split`` and ceil slices cut 23 rows differently; each row's box is its index.
    """
    boxes: list[tuple[float, float, float, float] | None] = [
        (float(i), 0.0, float(i), 1.0) for i in range(23)
    ]
    chunks, _ = geoparquet._chunked_bboxes(boxes)
    ranges = [(int(a), int(c)) for a, _, c, _ in chunks]
    assert ranges == [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 8),
        (9, 10),
        (11, 12),
        (13, 15),
        (16, 17),
        (18, 19),
        (20, 22),
    ]
    assert ranges == [(k * 23 // 10, (k + 1) * 23 // 10 - 1) for k in range(10)]


@pytest.mark.parametrize("groups", [1, 2, 4, 7])
def test_curve_sorted_rows_are_clean_below_the_row_group_floor(tmp_path: Path, groups: int) -> None:
    """The same rows spatially sorted pass, so the check above is not vacuous."""
    rows = 6300  # divisible by 1, 2, 4, and 7
    path = tmp_path / f"sorted_{groups}.parquet"
    points = assets.hilbert_sorted(assets.scattered_points(rows))
    assets.write_geoparquet(path, points=points, row_group_size=rows // groups)
    assert pq.ParquetFile(path).metadata.num_row_groups == groups
    defects = _gpq(path)
    assert _errors(defects) == []
    assert [d.severity for d in defects] == ([Severity.INFO] if groups > 1 else [])


def test_eight_row_groups_ordered_is_clean(tmp_path: Path) -> None:
    """The first count the row-group check judges, on rows that satisfy it."""
    path = tmp_path / "eight_groups.parquet"
    assets.write_geoparquet(path, points=assets.ordered_points(16))
    assert pq.ParquetFile(path).metadata.num_row_groups == 8
    assert _gpq(path) == []


def test_footer_verdict_settles_a_file_the_row_check_would_fail(tmp_path: Path) -> None:
    """One file, one verdict: at the floor the footer decides (PORTO-FMT-050).

    Row groups are tight clusters but file-order chunks span far corners, so only the footer passes.
    """
    groups = 20
    rows_per_group = 300

    def cell(k: int) -> tuple[float, float]:
        return (k % 5) * 40.0 - 80.0, (k // 5) * 30.0 - 45.0

    order = [(i // 2) if i % 2 == 0 else (groups - 1 - i // 2) for i in range(groups)]
    points: list[tuple[float, float]] = []
    for group, k in enumerate(order):
        cx, cy = cell(k)
        points.extend(
            (x * 2.0 / 9.0 + cx, y * 2.0 / 9.0 + cy)
            for x, y in assets.scattered_points(rows_per_group, seed=group)
        )
    path = tmp_path / "footer_pass_rows_fail.parquet"
    assets.write_geoparquet(path, points=points, row_group_size=rows_per_group)
    parquet = pq.ParquetFile(path)
    geo = _geo(parquet)
    found, _ = geoparquet._rowgroup_stat_defects("data", parquet, geo)
    assert found is not None
    footer = geoparquet._pruning_score(found[0])
    assert footer.efficiency == pytest.approx(0.92, abs=0.01)
    assert not footer.below_bar

    rows = geoparquet._row_ordering_defects("data", parquet, geo, (len(points), groups))
    assert [d.severity for d in rows] == [Severity.WARNING]
    assert ", under the 0.65 bar)" in rows[0].message

    assert _gpq(path) == []


@pytest.mark.parametrize("groups", [2, 4, 7])
def test_row_group_layout_is_reported_not_judged_below_the_floor(
    tmp_path: Path, groups: int
) -> None:
    """Between two and seven row groups the numbers are reported at INFO.

    spatial-order.md forbids a verdict from so few boxes; one row group is the extent, so silent.
    """
    rows = 6300  # divisible by 1, 2, 4, and 7
    path = tmp_path / f"sorted_{groups}.parquet"
    assets.write_geoparquet(
        path,
        points=assets.hilbert_sorted(assets.scattered_points(rows)),
        row_group_size=rows // groups,
    )
    infos = [d for d in _ordering(_gpq(path)) if d.severity is Severity.INFO]
    assert len(infos) >= 1
    message = infos[0].message
    assert f"has {groups} row groups, under the 8 the footer check needs" in message
    assert "its rows are judged instead" in message
    assert "reads" in message
    assert "of the bytes" in message
    area_sum = re.search(r"the boxes sum to (\d+\.\d\d) of the extent", message)
    assert area_sum is not None


@pytest.mark.parametrize("groups", [1, 2, 4, 7])
def test_row_ordering_is_judged_below_the_row_group_floor(tmp_path: Path, groups: int) -> None:
    """Every file under eight row groups takes the row check.

    Scattered rows fail at every count; the verdict comes from file-order chunks, never the boxes.
    """
    rows = 6300  # divisible by 1, 2, 4, and 7
    path = tmp_path / f"scattered_{groups}.parquet"
    points = assets.scattered_points(rows)
    assets.write_geoparquet(path, points=points, row_group_size=rows // groups)
    assert pq.ParquetFile(path).metadata.num_row_groups == groups
    defects = _gpq(path)
    errors = _warnings(defects)
    assert [d.rule_id for d in errors] == [DAT_ORDERING]
    message = errors[0].message
    assert f"{rows} rows in {groups} row group" in message
    assert "split into 10 chunks in file order" in message
    assert "under the 0.65 bar" in message


@pytest.mark.parametrize("groups", [3, 5, 7])
def test_low_footer_efficiency_below_eight_groups_takes_the_row_check(
    tmp_path: Path, groups: int
) -> None:
    """Every box spans the extent, footer efficiency 0.00, yet no footer verdict.

    The rows decide: corner-to-corner rows fail the row check, and the message names the chunks.
    """
    rows = 210 * groups
    path = tmp_path / f"interleaved_{groups}.parquet"
    assets.write_geoparquet(
        path, points=assets.interleaved_points(rows), row_group_size=rows // groups
    )
    parquet = pq.ParquetFile(path)
    assert parquet.metadata.num_row_groups == groups
    found, _ = geoparquet._rowgroup_stat_defects("data", parquet, _geo(parquet))
    assert found is not None
    assert geoparquet._pruning_score(found[0]).efficiency == pytest.approx(0.0)
    errors = _warnings(_gpq(path))
    assert [d.rule_id for d in errors] == [DAT_ORDERING]
    assert "split into 10 chunks in file order" in errors[0].message
    assert "across its" not in errors[0].message


def test_seven_interleaved_row_groups_with_few_rows_get_no_verdict(tmp_path: Path) -> None:
    """Fourteen corner-to-corner rows in seven groups: too few rows to judge.

    The boxes score 0.00, but spatial-order.md forbids judging them; the row check needs 200 rows.
    """
    path = tmp_path / "seven_groups.parquet"
    assets.write_geoparquet(path, points=assets.interleaved_points(14))
    assert pq.ParquetFile(path).metadata.num_row_groups == 7
    defects = _gpq(path)
    assert [d.severity for d in defects] == [Severity.INFO]
    assert "too few rows to judge" in defects[0].message


@pytest.mark.parametrize(("rows", "why"), [(16, "too few rows to judge"), (400, "undefined")])
def test_an_undefined_footer_efficiency_takes_the_row_check(
    tmp_path: Path, rows: int, why: str
) -> None:
    """Eight groups at one point: the boxes give no efficiency, so the rows
    decide. Rows at one point give no efficiency either, which is no verdict."""
    path = tmp_path / "one_point.parquet"
    assets.write_geoparquet(path, points=[(5.0, 51.0)] * rows, row_group_size=rows // 8)
    assert pq.ParquetFile(path).metadata.num_row_groups == 8
    defects = _gpq(path)
    assert [d.severity for d in defects] == [Severity.INFO]
    assert why in defects[0].message
    assert "could not be evaluated" in defects[0].message


def test_seven_middling_row_groups_withhold_the_pass(tmp_path: Path) -> None:
    """Under eight groups and with fourteen rows there is no verdict, and the finding says so.

    specs/incubating/spatial-order.md: the boxes give no verdict and the row check needs more rows.
    """
    path = tmp_path / "seven_sorted_groups.parquet"
    assets.write_geoparquet(path, points=assets.ordered_points(14))
    assert pq.ParquetFile(path).metadata.num_row_groups == 7
    defects = _gpq(path)
    assert _errors(defects) == []
    assert [d.severity for d in _ordering(defects)] == [Severity.INFO]
    assert "could not be evaluated" in defects[-1].message


def test_single_row_group_has_no_layout_to_report(tmp_path: Path) -> None:
    rows = 6000
    path = tmp_path / "one_group_sorted.parquet"
    points = assets.hilbert_sorted(assets.scattered_points(rows))
    assets.write_geoparquet(path, points=points, row_group_size=rows)
    assert _gpq(path) == []


def test_the_row_group_floor_is_one_constant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Floor 8 against bar 0.65 is the open decision; flipping it is one line."""
    monkeypatch.setattr(geoparquet, "_MIN_ORDERING_ROW_GROUPS", 5)
    path = tmp_path / "five_groups.parquet"
    assets.write_geoparquet(path, points=assets.interleaved_points(10))
    assert pq.ParquetFile(path).metadata.num_row_groups == 5
    assert [d.severity for d in _gpq(path)] == [Severity.WARNING]


def _raster(path: Path, asset: dict | None = None) -> list:
    asset = asset or {}
    defects = raster.check_raster("data", asset, _loc(path), _files(path))
    # Every class finding's pointer resolves in a document that has the asset.
    for defect in defects:
        if defect.rule_id == DAT_CLASS_COLORS:
            assert defect.json_pointer is not None
            resolve_pointer({"assets": {"data": asset}}, defect.json_pointer)
    return defects


# --- GeoParquet ------------------------------------------------------------


def test_compliant_geoparquet_is_clean(tmp_path: Path) -> None:
    """Six rows in three row groups: too few rows for the row check.

    The only finding is an INFO, so a clean run tells "ordered" from "not measured".
    """
    path = tmp_path / "ok.parquet"
    assets.write_geoparquet(path)
    defects = _gpq(path)
    assert [(d.rule_id, d.severity) for d in defects] == [(DAT_ORDERING, Severity.INFO)]
    assert "6 rows in 3 row groups" in defects[0].message
    assert "too few rows to judge" in defects[0].message
    assert "needs 200 rows with a bounding box" in defects[0].message
    assert "could not be evaluated" in defects[0].message


def test_unordered_rows_flag_dat_006(tmp_path: Path) -> None:
    """Sixteen corner-to-corner rows in eight groups: the first count judged."""
    path = tmp_path / "unordered.parquet"
    assets.write_geoparquet(path, points=assets.interleaved_points())
    assert pq.ParquetFile(path).metadata.num_row_groups == geoparquet._MIN_ORDERING_ROW_GROUPS
    defects = _gpq(path)
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert defects[0].severity is Severity.WARNING
    message = defects[0].message
    assert "rows are not spatially ordered across its 8 row groups" in message
    assert "reads 100% of the bytes against 14% for an ideal tiling" in message
    assert "(efficiency 0.00, under the 0.65 bar)" in message
    assert "windows at 1% and 25% read 100% and 100%" in message
    assert "the boxes sum to 8.00 of the extent" in message
    assert "the largest boxes are row groups" in message


@pytest.mark.parametrize("is_sorted", [True, False])
def test_many_row_groups_use_only_footer_for_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_sorted: bool
) -> None:
    """At the floor the row-group boxes decide and no row is read (PORTO-FMT-050)."""
    path = tmp_path / "footer_only.parquet"
    points = assets.scattered_points(6000)
    points = assets.hilbert_sorted(points) if is_sorted else points
    assets.write_geoparquet(path, points=points, row_group_size=100)
    parquet = pq.ParquetFile(path)
    assert parquet.metadata.num_row_groups == 60

    reads: list[int] = []

    class _FooterOnlyParquet:
        metadata = parquet.metadata
        schema_arrow = parquet.schema_arrow

        def read(self, *_args: object, **_kwargs: object) -> None:
            reads.append(1)
            raise AssertionError("PTL-DAT-006 read row data")

    monkeypatch.setattr(pq, "ParquetFile", lambda source: _FooterOnlyParquet())

    assert [defect.rule_id for defect in _gpq(path)] == ([] if is_sorted else [DAT_ORDERING])
    assert reads == []


@pytest.mark.parametrize("groups", [8, 10, 13])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_hilbert_sorted_rows_pass_where_the_criteria_apply(
    tmp_path: Path, groups: int, seed: int
) -> None:
    """The first counts the row-group check judges (formats.md:38).

    Hilbert rows score 0.89 at five groups, 0.96 at eight; the floor of eight spares sorted files.
    """
    rows = 6240  # divisible by 8, 10, and 13
    path = tmp_path / f"hilbert_{groups}_{seed}.parquet"
    points = assets.hilbert_sorted(assets.scattered_points(rows, seed=seed))
    assets.write_geoparquet(path, points=points, row_group_size=rows // groups)
    assert pq.ParquetFile(path).metadata.num_row_groups == groups
    assert _gpq(path) == []


@pytest.mark.parametrize("groups", [8, 10, 13])
def test_unsorted_rows_still_fail_where_the_criteria_apply(tmp_path: Path, groups: int) -> None:
    """The floor does not let genuinely poor ordering through at the counts it judges."""
    rows = 6240
    path = tmp_path / f"scattered_{groups}.parquet"
    assets.write_geoparquet(
        path, points=assets.scattered_points(rows), row_group_size=rows // groups
    )
    assert pq.ParquetFile(path).metadata.num_row_groups == groups
    defects = _gpq(path)
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert defects[0].severity is Severity.WARNING


def test_single_row_group_unordered_rows_flag_dat_006(tmp_path: Path) -> None:
    """The plain stac-geoparquet writer emits one row group at any row count.

    With one box there is nothing to compare, so the MUST passes vacuously on unsorted data.
    """
    path = tmp_path / "one_group.parquet"
    points = assets.scattered_points(5000)
    assets.write_geoparquet(path, points=points, row_group_size=len(points))
    defects = _gpq(path)
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert defects[0].severity is Severity.WARNING


def test_single_row_group_curve_sorted_rows_are_clean(tmp_path: Path) -> None:
    """The same rows, spatially sorted: nearby features are nearby in the file."""
    path = tmp_path / "one_group_sorted.parquet"
    points = assets.hilbert_sorted(assets.scattered_points(5000))
    assets.write_geoparquet(path, points=points, row_group_size=len(points))
    assert _gpq(path) == []


def test_small_single_row_group_collection_is_not_judged(tmp_path: Path) -> None:
    """Too few rows for chunking to mean anything: no verdict, and it says so.

    A silent skip reads as a pass, so the INFO names both floors.
    """
    path = tmp_path / "small.parquet"
    points = assets.local_points(20)
    assets.write_geoparquet(path, points=points, row_group_size=len(points))
    defects = _gpq(path)
    assert [(d.rule_id, d.severity) for d in defects] == [(DAT_ORDERING, Severity.INFO)]
    assert "20 rows in 1 row group" in defects[0].message
    assert "the row check needs 200 rows with a bounding box" in defects[0].message
    assert "could not be evaluated" in defects[0].message


def test_null_geometry_rows_do_not_cost_a_sorted_file_its_check(tmp_path: Path) -> None:
    """A geometry-less row has no position, so it cannot be out of spatial order.

    Null covering boxes are skipped row by row, not taken to mean the column is unreadable.
    """
    points = assets.hilbert_sorted(assets.scattered_points(5000))
    path = tmp_path / "sorted_with_nulls.parquet"
    assets.write_geoparquet(
        path,
        points=points,
        row_group_size=len(points),
        null_rows={4997, 4998, 4999},
    )
    assert _gpq(path) == []


def test_null_geometry_rows_do_not_mask_unordered_rows(tmp_path: Path) -> None:
    """Skipping them must not turn the check off: bad ordering still fails."""
    points = assets.scattered_points(5000)
    path = tmp_path / "scattered_with_nulls.parquet"
    assets.write_geoparquet(
        path,
        points=points,
        row_group_size=len(points),
        null_rows={4997, 4998, 4999},
    )
    defects = _gpq(path)
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert defects[0].severity is Severity.WARNING


def test_one_surviving_box_is_unevaluated_not_a_crash(tmp_path: Path) -> None:
    """A single box leaves no consecutive pair, so the criteria cannot divide.

    The rows pass the guard, but one box survives the NULL skip and must not divide by zero.
    """
    points = assets.hilbert_sorted(assets.scattered_points(300))
    path = tmp_path / "one_box.parquet"
    assets.write_geoparquet(
        path,
        points=points,
        row_group_size=len(points),
        null_rows=set(range(1, len(points))),
    )
    defects = _gpq(path)
    ordering = [d for d in defects if d.rule_id == DAT_ORDERING]
    assert [d.severity for d in ordering] == [Severity.INFO]
    assert "1 carries a bounding box" in ordering[0].message
    assert "could not be evaluated" in ordering[0].message


def test_a_handful_of_boxes_is_unevaluated_not_an_error(tmp_path: Path) -> None:
    """Below the floor the sample says nothing, so it must not fault the file."""
    points = assets.hilbert_sorted(assets.scattered_points(300))
    keep = {0, 50, 100, 150, 200, 250}
    # The surviving boxes are wide and overlap each other, the shape the
    # criteria reject. Six of them still describe nothing about 300 rows.
    boxes = [
        (-80.0, -40.0, 80.0, 40.0) if i in keep else (x, y, x, y) for i, (x, y) in enumerate(points)
    ]
    path = tmp_path / "six_boxes.parquet"
    assets.write_geoparquet(
        path,
        points=points,
        bboxes=boxes,
        row_group_size=len(points),
        null_rows=set(range(len(points))) - keep,
    )
    defects = _gpq(path)
    ordering = [d for d in defects if d.rule_id == DAT_ORDERING]
    assert [d.severity for d in ordering] == [Severity.INFO]
    assert "6 carry a bounding box" in ordering[0].message


def test_all_null_geometry_is_never_faulted_as_disorder(tmp_path: Path) -> None:
    """No row carries a box, so there is nothing to measure and nothing to fault.

    An empty covering column is PTL-DAT-007's; ordering must not be reported as violated.
    """
    points = assets.hilbert_sorted(assets.scattered_points(5000))
    path = tmp_path / "all_null.parquet"
    assets.write_geoparquet(
        path,
        points=points,
        row_group_size=len(points),
        null_rows=set(range(len(points))),
    )
    parquet = pq.ParquetFile(path)
    assert geoparquet._row_bboxes(parquet, _geo(parquet)) is None
    ordering = [d for d in _gpq(path) if d.rule_id == DAT_ORDERING]
    assert [d for d in ordering if d.severity is Severity.ERROR] == []


def test_single_row_group_without_readable_row_boxes_reports_unevaluated() -> None:
    """Honest silence, not a false pass, when the row boxes cannot be read.

    Neither a covering nor a WKB geometry gives a box, so the check reports ordering unmeasured.
    """
    defects = geoparquet._row_ordering_defects("data", object(), {}, (5000, 1))
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert defects[0].severity is Severity.INFO
    assert "cannot be read from a covering or a WKB geometry" in defects[0].message
    assert "could not be evaluated" in defects[0].message


@pytest.mark.parametrize(
    "geo",
    [
        pytest.param({}, id="no-columns"),
        pytest.param({"primary_column": "g", "columns": {"g": {}}}, id="no-covering"),
        pytest.param(
            {"primary_column": "g", "columns": {"g": {"covering": {"bbox": {"xmin": ["b", "x"]}}}}},
            id="incomplete-corners",
        ),
        pytest.param(
            {
                "primary_column": "g",
                "columns": {
                    "g": {
                        "covering": {
                            "bbox": {
                                "xmin": ["b", "deep", "x"],
                                "ymin": ["b", "deep", "y"],
                                "xmax": ["b", "deep", "X"],
                                "ymax": ["b", "deep", "Y"],
                            }
                        }
                    }
                },
            },
            id="nested-deeper-than-one-struct",
        ),
        pytest.param(
            {
                "primary_column": "g",
                "columns": {
                    "g": {
                        "covering": {
                            "bbox": {
                                "xmin": ["lo", "x"],
                                "ymin": ["lo", "y"],
                                "xmax": ["hi", "x"],
                                "ymax": ["hi", "y"],
                            }
                        }
                    }
                },
            },
            id="corners-split-across-two-structs",
        ),
    ],
)
def test_row_bboxes_declines_coverings_it_cannot_read(geo: dict) -> None:
    assert geoparquet._row_bboxes(object(), geo) is None


def test_missing_rowgroup_stats_flag_dat_007(tmp_path: Path) -> None:
    path = tmp_path / "no_covering.parquet"
    assets.write_geoparquet(path, covering=False)
    defects = _gpq(path)
    assert [d.rule_id for d in defects] == [DAT_ROWGROUP_STATS, DAT_ORDERING]
    assert defects[0].severity is Severity.ERROR
    # Without per-row-group boxes the row check runs, and says why it cannot.
    assert defects[1].severity is Severity.INFO
    assert "could not be evaluated" in defects[1].message


def test_missing_rowgroup_stats_send_the_file_to_the_row_check(tmp_path: Path) -> None:
    """A covering column without statistics: no footer boxes, so the rows decide."""
    path = tmp_path / "no_stats.parquet"
    assets.write_geoparquet(path, points=assets.scattered_points(400), row_group_size=400)
    table = pq.read_table(path)
    unstated = tmp_path / "no_stats_written.parquet"
    pq.write_table(table, unstated, write_statistics=False)
    defects = _gpq(unstated)
    assert [(d.rule_id, d.severity) for d in defects] == [
        (DAT_ROWGROUP_STATS, Severity.ERROR),
        (DAT_ORDERING, Severity.WARNING),
    ]
    assert "split into 10 chunks in file order" in defects[1].message


# --- native GeospatialStatistics (GeoParquet 2.x / Parquet GEOMETRY) ---------
# The [data] extra cannot write them yet, so these fake row-group metadata shaped like pyarrow's.


class _FakeGeoStats:
    def __init__(self, box: tuple[float, float, float, float]) -> None:
        self.xmin, self.ymin, self.xmax, self.ymax = box


class _FakeColumn:
    def __init__(self, path: str, geo: _FakeGeoStats | None) -> None:
        self.path_in_schema = path
        self.geo_statistics = geo


class _FakeRowGroup:
    def __init__(self, columns: list[_FakeColumn]) -> None:
        self._columns = columns
        self.num_columns = len(columns)
        self.num_rows = 1

    def column(self, j: int) -> _FakeColumn:
        return self._columns[j]


class _FakeParquet:
    """Duck-types what _rowgroup_stat_defects touches: itself its own .metadata."""

    def __init__(self, groups: list[_FakeRowGroup]) -> None:
        self.metadata = self
        self._groups = groups
        self.num_row_groups = len(groups)

    def row_group(self, i: int) -> _FakeRowGroup:
        return self._groups[i]


_GEO_2X = {"version": "2.0.0", "primary_column": "geometry", "columns": {"geometry": {}}}


def test_native_geo_statistics_satisfy_dat_007() -> None:
    ordered = [(0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 2.0, 2.0), (2.0, 2.0, 3.0, 3.0)]
    groups = [_FakeRowGroup([_FakeColumn("geometry", _FakeGeoStats(b))]) for b in ordered]
    boxes, defects = geoparquet._rowgroup_stat_defects("data", _FakeParquet(groups), _GEO_2X)
    assert boxes == (ordered, [0, 1, 2])
    # The MUST is satisfied, but the covering column stays RECOMMENDED for
    # 2.x files even where native statistics exist (formats.md) — a WARNING.
    assert [d.severity for d in defects] == [Severity.WARNING]
    assert defects[0].rule_id == DAT_ROWGROUP_STATS
    assert "covering column" in defects[0].message


def test_absent_native_statistics_still_error() -> None:
    groups = [_FakeRowGroup([_FakeColumn("geometry", None)])]
    boxes, defects = geoparquet._rowgroup_stat_defects("data", _FakeParquet(groups), _GEO_2X)
    assert boxes is None
    assert [d.severity for d in defects] == [Severity.ERROR]
    assert defects[0].rule_id == DAT_ROWGROUP_STATS


class _OldPyarrowColumn:
    """pyarrow < 21 column metadata: no geo_statistics attribute at all."""

    def __init__(self, path: str) -> None:
        self.path_in_schema = path


def test_old_pyarrow_without_geo_statistics_attr_still_errors() -> None:
    """On pyarrow < 21 the attribute is missing entirely; the reader must fall
    through to "no native source" (ERROR), not crash on the absent attribute."""
    groups = [_FakeRowGroup([_OldPyarrowColumn("geometry")])]  # type: ignore[list-item]
    boxes, defects = geoparquet._rowgroup_stat_defects("data", _FakeParquet(groups), _GEO_2X)
    assert boxes is None
    assert [d.severity for d in defects] == [Severity.ERROR]
    assert defects[0].rule_id == DAT_ROWGROUP_STATS


def test_oversized_rowgroup_flags_dat_008(tmp_path: Path) -> None:
    path = tmp_path / "big.parquet"
    assets.write_geoparquet(path, points=assets.ordered_points(150_001), row_group_size=200_000)
    defects = _gpq(path)
    assert DAT_ROWGROUP_SIZE in [d.rule_id for d in defects]
    assert next(d for d in defects if d.rule_id == DAT_ROWGROUP_SIZE).severity is Severity.ERROR


def test_sorted_file_split_for_the_ceiling_stays_clean(tmp_path: Path) -> None:
    """The shape PTL-DAT-008 forces on a file just over the ceiling.

    150,001 rows in groups of 50,000 make four row groups, under the floor, so the rows decide.
    """
    path = tmp_path / "ceiling.parquet"
    points = assets.hilbert_sorted(assets.scattered_points(150_001))
    assets.write_geoparquet(path, points=points, row_group_size=50_000)
    assert pq.ParquetFile(path).metadata.num_row_groups == 4
    defects = _gpq(path)
    assert _errors(defects) == []
    assert [d.severity for d in defects] == [Severity.INFO]
    assert "has 4 row groups, under the 8 the footer check needs" in defects[0].message


def test_plain_parquet_is_skipped(tmp_path: Path) -> None:
    # No 'geo' metadata key: legitimate tabular Parquet, not GeoParquet. The
    # storage rules must not fire (media type alone cannot tell them apart).
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False, points=assets.interleaved_points())
    assert _gpq(path) == []


# --- native-geo Parquet: GEOMETRY logical type, no geo key (PORTO-FMT-004) ---
# The spec's third form, DuckDB's Iceberg output: storage rules run, and the crs has its own rules.


def test_native_geo_columns_are_detected(tmp_path: Path) -> None:
    native = tmp_path / "native.parquet"
    assets.write_native_geoparquet(native)
    parquet = pq.ParquetFile(native)
    assert geoparquet._native_geo_columns(parquet) == ["geometry"]
    plain = tmp_path / "plain.parquet"
    assets.write_geoparquet(plain, geo=False)
    assert geoparquet._native_geo_columns(pq.ParquetFile(plain)) == []


def test_native_geo_unordered_rows_flag_dat_006(tmp_path: Path) -> None:
    # The shuffled Iceberg file: with no geo key, native GeospatialStatistics supply the
    # row-group boxes, so the footer check judges it.
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path, points=assets.interleaved_points())
    defects = _gpq(path)
    assert [d.severity for d in _ordering(defects)] == [Severity.WARNING]


def test_native_geo_ordered_rows_without_a_geo_key_pass(tmp_path: Path) -> None:
    # PORTO-FMT-008 recommends a covering column for GeoParquet 2.x. A native
    # file with no geo key is not GeoParquet, so it gets no covering warning.
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path, points=assets.ordered_points(16))
    assert pq.ParquetFile(path).metadata.num_row_groups == 8
    assert _gpq(path) == []


def test_native_geo_missing_geo_key_is_not_a_version_error(tmp_path: Path) -> None:
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path)
    assert DAT_GEOPARQUET_VERSION not in [d.rule_id for d in _gpq(path)]


@pytest.mark.parametrize(("sort", "errors"), [(True, []), (False, [DAT_ORDERING])])
def test_native_geometry_without_a_covering_is_judged_from_its_geometry(
    tmp_path: Path, sort: bool, errors: list[str]
) -> None:
    """No geo key and no covering: the row check boxes each row from its WKB.

    Four row groups send the file to spatial-order.md's row check, and the geometry boxes each row.
    """
    points = assets.scattered_points(400)
    if sort:
        points = assets.hilbert_sorted(points)
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path, points=points, row_group_size=100)
    parquet = pq.ParquetFile(path)
    assert parquet.metadata.num_row_groups == 4
    assert geoparquet.geo_metadata(parquet) is None
    defects = _gpq(path)
    assert [d.rule_id for d in _ordering(_warnings(defects))] == errors
    if errors:
        assert "split into 10 chunks in file order" in _ordering(_warnings(defects))[0].message


@pytest.mark.parametrize(("sort", "errors"), [(True, []), (False, [DAT_ORDERING])])
def test_a_geo_key_without_a_covering_is_judged_from_its_geometry(
    tmp_path: Path, sort: bool, errors: list[str]
) -> None:
    """A GeoParquet file with a geo key and no covering column also takes its
    row boxes from the geometry. PTL-DAT-007 still faults the missing stats."""
    points = assets.scattered_points(400)
    if sort:
        points = assets.hilbert_sorted(points)
    path = tmp_path / "no_covering.parquet"
    assets.write_geoparquet(path, points=points, covering=False, row_group_size=len(points))
    defects = _gpq(path)
    assert [d.rule_id for d in _errors(defects)] == [DAT_ROWGROUP_STATS]
    assert [d.rule_id for d in _warnings(defects)] == errors


def test_null_and_empty_geometries_keep_their_place_and_miss_the_floor(tmp_path: Path) -> None:
    """A null or empty geometry has no box. It keeps its chunk position and
    does not count toward the 200 boxed-row floor."""
    points = assets.hilbert_sorted(assets.scattered_points(210))
    path = tmp_path / "null_and_empty.parquet"
    assets.write_geoparquet(
        path, points=points, covering=False, row_group_size=len(points), null_rows={0, 1, 2, 3, 4}
    )
    table = pq.read_table(path)
    empty = struct.pack("<BIdd", 1, 1, float("nan"), float("nan"))  # POINT EMPTY
    wkb = table.column("geometry").to_pylist()
    for i in range(200, 210):
        wkb[i] = empty
    table = table.set_column(0, "geometry", pa.array(wkb, type=pa.binary()))
    pq.write_table(table, path)
    parquet = pq.ParquetFile(path)
    boxes = geoparquet._row_bboxes(parquet, _geo(parquet))
    assert boxes is not None
    assert len(boxes) == 210
    assert [i for i, b in enumerate(boxes) if b is None] == [*range(5), *range(200, 210)]
    assert boxes[5] == (points[5][0], points[5][1], points[5][0], points[5][1])
    ordering = _ordering(_gpq(path))
    assert [d.severity for d in ordering] == [Severity.INFO]
    assert "210 rows in 1 row group of which 195 carry a bounding box" in ordering[0].message
    assert "too few rows to judge" in ordering[0].message


def test_geometry_that_is_not_wkb_gives_no_row_boxes(tmp_path: Path) -> None:
    """A GeoArrow native encoding is not decoded: the row check says so."""
    path = tmp_path / "native_encoding.parquet"
    table = pa.table({"geometry": pa.array([{"x": 1.0, "y": 2.0}] * 3)})
    pq.write_table(table, path)
    parquet = pq.ParquetFile(path)
    assert geoparquet._row_bboxes(parquet, {"primary_column": "geometry"}) is None
    assert geoparquet._row_bboxes(parquet, {"primary_column": "missing"}) is None
    assert geoparquet._row_bboxes(parquet, {}) is None


def test_native_geo_footprint_reaches_the_consistency_check(tmp_path: Path) -> None:
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path)
    geo = geoparquet.geo_from_parquet(_files(path))
    assert geo is not None
    assert geo.bbox == [4.0, 50.0, 6.0, 52.0]
    assert geo.epsg == 4326  # absent crs is OGC:CRS84 by definition


def test_native_geo_file_is_not_tabular(tmp_path: Path) -> None:
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path)
    assert _tabular(_tabular_collection(), path) == []


def test_native_vector_collection_without_table_columns_flags_dat_017(tmp_path: Path) -> None:
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path)
    defects = _vector(_tabular_collection(), path)
    assert [d.rule_id for d in defects] == [DAT_VECTOR_COLUMNS]


# --- the native crs (PTL-DAT-023) --------------------------------------------
# PORTO-FMT-081 is a SHOULD, so findings warn; pyarrow 25 cannot write a crs, so fakes stand in.


class _FakeLogicalType:
    def __init__(self, payload: str) -> None:
        self._payload = payload

    def to_json(self) -> str:
        return self._payload


class _FakeSchemaColumn:
    def __init__(self, name: str, payload: str | None) -> None:
        self.name = self.path = name
        self.logical_type = _FakeLogicalType(payload) if payload is not None else None


class _FakeSchema:
    def __init__(self, columns: list[_FakeSchemaColumn]) -> None:
        self._columns = columns

    def __len__(self) -> int:
        return len(self._columns)

    def column(self, i: int) -> _FakeSchemaColumn:
        return self._columns[i]


class _FakeFileMeta:
    def __init__(self, schema: _FakeSchema, kv: dict[bytes, bytes] | None) -> None:
        self.schema = schema
        self.metadata = kv
        self.num_row_groups = 0


class _NativeCrsParquet:
    """Duck-types what the native-CRS check touches."""

    def __init__(self, crs: str | None, kv: dict[bytes, bytes] | None = None) -> None:
        body: dict[str, str] = {"Type": "Geometry"}
        if crs is not None:
            body["crs"] = crs
        payload = json.dumps(body)
        self.metadata = _FakeFileMeta(_FakeSchema([_FakeSchemaColumn("geometry", payload)]), kv)


def _crs_defects(crs: str | None, kv: dict[bytes, bytes] | None = None) -> list:
    return geoparquet._check_native_crs("data", _NativeCrsParquet(crs, kv), ["geometry"])


@pytest.mark.parametrize("crs", [None, "", "OGC:CRS84"])
def test_absent_or_default_native_crs_is_clean(crs: str | None) -> None:
    assert _crs_defects(crs) == []


def test_inline_projjson_native_crs_is_clean() -> None:
    assert _crs_defects('{"type": "GeographicCRS", "name": "WGS 84"}') == []


@pytest.mark.parametrize("crs", ["EPSG:4326", "srid:3857"])
def test_registry_code_native_crs_warns(crs: str) -> None:
    defects = _crs_defects(crs)
    assert [d.rule_id for d in defects] == ["PTL-DAT-023"]
    assert [d.severity for d in defects] == [Severity.WARNING]
    assert crs in defects[0].message


def test_projjson_reference_resolves_against_file_metadata() -> None:
    assert _crs_defects("projjson:my_crs", {b"my_crs": b'{"type": "GeographicCRS"}'}) == []


def test_projjson_reference_to_a_missing_key_warns() -> None:
    defects = _crs_defects("projjson:my_crs", {})
    assert [d.severity for d in defects] == [Severity.WARNING]
    assert "my_crs" in defects[0].message


def test_projjson_reference_to_a_non_json_key_warns() -> None:
    defects = _crs_defects("projjson:my_crs", {b"my_crs": b"not json"})
    assert [d.severity for d in defects] == [Severity.WARNING]


def test_undefined_native_crs_form_warns() -> None:
    defects = _crs_defects("a free-text datum description")
    assert [d.severity for d in defects] == [Severity.WARNING]


def test_broken_inline_projjson_warns() -> None:
    defects = _crs_defects("{not projjson")
    assert [d.severity for d in defects] == [Severity.WARNING]


def test_native_detection_shrugs_off_unhelpful_schemas() -> None:
    # pyarrow < 21 (no logical_type), unparseable JSON, a non-string crs, and no schema at all
    # each fall back rather than crash.
    no_schema = _FakeParquet([])
    assert geoparquet._native_geo_columns(no_schema) == []
    assert geoparquet._native_crs(no_schema, "geometry") is None

    class _Quirks:
        def __init__(self) -> None:
            columns = [
                _FakeSchemaColumn("old_pyarrow", None),
                _FakeSchemaColumn("broken", "not json"),
                _FakeSchemaColumn("other", json.dumps({"Type": "None"})),
                _FakeSchemaColumn("geom", json.dumps({"Type": "Geometry", "crs": 5})),
            ]
            self.metadata = _FakeFileMeta(_FakeSchema(columns), None)

    quirky = _Quirks()
    assert geoparquet._native_geo_columns(quirky) == ["geom"]
    # The primary falls back to the first native column when none is named
    # 'geometry'; its non-string crs reads as absent.
    assert geoparquet._primary_geometry_column(quirky, {}) == "geom"
    assert geoparquet._native_crs(quirky, "geom") is None
    assert geoparquet._native_crs(quirky, "old_pyarrow") is None
    assert geoparquet._native_crs(quirky, "broken") is None
    assert geoparquet._native_crs(quirky, "nowhere") is None


def test_resolve_native_crs_covers_each_form() -> None:
    crs84 = geoparquet._resolve_native_crs(_NativeCrsParquet(None), "geometry")
    assert crs84 is not None
    assert crs84.to_epsg() == 4326
    authority = geoparquet._resolve_native_crs(_NativeCrsParquet("EPSG:3857"), "geometry")
    assert authority is not None
    assert authority.to_epsg() == 3857
    projjson = CRS.from_epsg(4326).to_json().encode()
    reference = geoparquet._resolve_native_crs(
        _NativeCrsParquet("projjson:my_crs", {b"my_crs": projjson}), "geometry"
    )
    assert reference is not None
    assert reference.to_epsg() == 4326
    assert (
        geoparquet._resolve_native_crs(_NativeCrsParquet("projjson:gone", {}), "geometry") is None
    )
    assert geoparquet._resolve_native_crs(_NativeCrsParquet("no such datum"), "geometry") is None
    assert geoparquet._resolve_native_crs(_NativeCrsParquet(None), None) is None


def test_native_file_without_statistics_yields_no_footprint() -> None:
    # No row groups, so no GeospatialStatistics to union: the consistency
    # check stands down instead of inventing a bbox.
    assert geoparquet._geo_from_native_parquet(_NativeCrsParquet(None)) is None


# --- COG -------------------------------------------------------------------


def test_compliant_cog_is_clean(tmp_path: Path) -> None:
    path = tmp_path / "cog.tif"
    assets.write_cog(path)
    assert _raster(path) == []


def test_missing_band_stats_flags_dat_009(tmp_path: Path) -> None:
    path = tmp_path / "no_stats.tif"
    assets.write_cog(path, stats=False)
    defects = _raster(path)
    assert {d.rule_id for d in defects} == {DAT_COG_STATS, DAT_VALID_PERCENT}
    dat_009 = next(d for d in defects if d.rule_id == DAT_COG_STATS)
    assert dat_009.severity is Severity.ERROR


def test_missing_valid_percent_is_a_warning(tmp_path: Path) -> None:
    # formats.md: valid percent is a SHOULD on a band without a nodata value.
    path = tmp_path / "no_vp.tif"
    assets.write_cog(path, valid_percent=False)
    defects = _raster(path)
    assert [d.rule_id for d in defects] == [DAT_VALID_PERCENT]
    assert defects[0].severity is Severity.WARNING


def test_missing_valid_percent_with_nodata_is_an_error(tmp_path: Path) -> None:
    # formats.md: valid percent is a MUST when the band has a nodata value.
    path = tmp_path / "no_vp_nodata.tif"
    assets.write_cog(path, valid_percent=False, nodata=0)
    defects = _raster(path)
    assert [d.rule_id for d in defects] == [DAT_VALID_PERCENT]
    assert defects[0].severity is Severity.ERROR


def test_valid_percent_with_nodata_is_clean(tmp_path: Path) -> None:
    path = tmp_path / "vp_nodata.tif"
    assets.write_cog(path, nodata=0)
    assert _raster(path) == []


def test_missing_overviews_flag_dat_011(tmp_path: Path) -> None:
    # cog_validate accepts an overview-less COG with only a warning, so the
    # structural check alone (PTL-DAT-004) never catches this.
    path = tmp_path / "no_ovr.tif"
    assets.write_cog(path, overviews=False)
    defects = _raster(path)
    assert [d.rule_id for d in defects] == [DAT_OVERVIEWS]
    assert defects[0].severity is Severity.ERROR


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_a_narrow_raster_has_the_sizes_of_its_overviews(tmp_path: Path, width: int) -> None:
    """The width stops at one pixel or so, and its ratio says nothing about the height."""
    path = tmp_path / "narrow.tif"
    options = {"tiled": True, "blockxsize": 64, "blockysize": 64, "dtype": "uint8"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", "GTiff", width, 528, 1, **options) as dst:
            dst.write(np.ones((1, 528, width), dtype="uint8"))
            dst.build_overviews([2, 4, 16])
        with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
            shapes = files.overview_shapes()
    assert shapes == [(528 // k, max(1, math.ceil(width / k))) for k in (2, 4, 16)]
    assert DAT_OVERVIEWS not in {d.rule_id for d in _raster(path)}


def test_an_odd_overview_factor_of_a_narrow_raster_is_not_read_as_an_even_one(
    tmp_path: Path,
) -> None:
    """The level is 4 pixels wide, and 10 / 4 rounds to 2."""
    path = tmp_path / "odd.tif"
    options = {"tiled": True, "blockxsize": 256, "blockysize": 256, "dtype": "uint8"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", "GTiff", 10, 520, 1, **options) as dst:
            dst.build_overviews([3])
        with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
            assert files.overview_shapes() == [(174, 4)]
    assert DAT_OVERVIEWS not in {d.rule_id for d in _raster(path)}


def test_an_overview_of_almost_the_full_size_has_its_own_size(tmp_path: Path) -> None:
    """Rasterio gives the factor 1 for 1200 / 900."""
    options = {"dtype": "uint8", "crs": "EPSG:4326"}
    for size in (1200, 900):
        place = from_bounds(0, 0, 1, 1, size, size)
        with rasterio.open(
            tmp_path / f"{size}.tif", "w", "GTiff", size, size, 1, transform=place, **options
        ) as dst:
            dst.write(np.ones((1, size, size), dtype="uint8"))
    source = tmp_path / "source.vrt"
    band = "<SourceFilename>{}</SourceFilename><SourceBand>1</SourceBand>"
    source.write_text(
        '<VRTDataset rasterXSize="1200" rasterYSize="1200"><VRTRasterBand dataType="Byte" band="1">'
        f"<Overview>{band.format(tmp_path / '900.tif')}</Overview>"
        f"<SimpleSource>{band.format(tmp_path / '1200.tif')}</SimpleSource>"
        "</VRTRasterBand></VRTDataset>"
    )
    path = tmp_path / "close.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        rasterio.shutil.copy(source, path, driver="GTiff", tiled=True, copy_src_overviews=True)
        with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
            assert files.overview_shapes() == [(900, 900)]


def test_single_tile_raster_needs_no_overviews(tmp_path: Path) -> None:
    # A raster no larger than one 512px tile renders from full resolution.
    path = tmp_path / "small.tif"
    assets.write_cog(path, overviews=False, size=256)
    assert _raster(path) == []


def test_non_cog_raster_flags_dat_004(tmp_path: Path) -> None:
    path = tmp_path / "striped.tif"
    assets.write_plain_tiff(path)
    ids = [d.rule_id for d in _raster(path)]
    assert DAT_COG in ids
    assert next(d for d in _raster(path) if d.rule_id == DAT_COG).severity is Severity.ERROR


# --- alternate / source exemption ------------------------------------------


def test_source_alternate_tiff_is_exempt(tmp_path: Path) -> None:
    # A non-cloud-native original kept alongside the primary (roles data+source)
    # is exempt from the COG MUST — the reference catalog does exactly this.
    path = tmp_path / "source.tif"
    assets.write_plain_tiff(path)
    asset = {
        "href": "./source.tif",
        "type": "image/tiff; application=geotiff",
        "roles": ["data", "source"],
    }
    reader = _FileReader("./source.tif", path)
    assert checks.check_node(_node_with_asset(asset), reader) == []


def test_primary_non_cog_tiff_is_still_flagged(tmp_path: Path) -> None:
    path = tmp_path / "primary.tif"
    assets.write_plain_tiff(path)
    asset = {
        "href": "./primary.tif",
        "type": "image/tiff; application=geotiff",
        "roles": ["data"],
    }
    reader = _FileReader("./primary.tif", path)
    ids = [d.rule_id for d in checks.check_node(_node_with_asset(asset), reader)]
    assert DAT_COG in ids


# --- GeoParquet version (PTL-DAT-012) ---------------------------------------


def test_geoparquet_1_0_flags_dat_012(tmp_path: Path) -> None:
    path = tmp_path / "legacy.parquet"
    assets.write_geoparquet(path, version="1.0.0", covering=False)
    defects = _gpq(path)
    ids = [d.rule_id for d in defects]
    assert DAT_GEOPARQUET_VERSION in ids
    flagged = next(d for d in defects if d.rule_id == DAT_GEOPARQUET_VERSION)
    assert flagged.severity is Severity.ERROR
    assert "1.0.0" in flagged.message


def test_geoparquet_2_x_version_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "v2.parquet"
    assets.write_geoparquet(path, version="2.0.0")
    assert DAT_GEOPARQUET_VERSION not in [d.rule_id for d in _gpq(path)]


def test_missing_geo_version_flags_dat_012(tmp_path: Path) -> None:
    path = tmp_path / "unversioned.parquet"
    assets.write_geoparquet(path, version="")
    ids = [d.rule_id for d in _gpq(path)]
    assert DAT_GEOPARQUET_VERSION in ids


# --- internal tile size (PTL-DAT-013) ---------------------------------------


def _tiles(path: Path) -> list:
    return raster._check_tile_size("data", _files(path))


def test_default_512_tiles_are_clean(tmp_path: Path) -> None:
    path = tmp_path / "ok.tif"
    assets.write_cog(path)
    assert _tiles(path) == []


def test_oversized_tiles_flag_dat_013(tmp_path: Path) -> None:
    path = tmp_path / "big_tiles.tif"
    assets.write_cog(path, size=2048, blocksize=1024)
    defects = [d for d in _raster(path) if d.rule_id == DAT_TILE_SIZE]
    assert len(defects) == 1
    assert defects[0].severity is Severity.ERROR
    assert "1024x1024" in defects[0].message


def test_non_square_tiles_flag_dat_013(tmp_path: Path) -> None:
    path = tmp_path / "oblong_tiles.tif"
    assets.write_tiled_tiff(path, blockx=512, blocky=256)
    defects = _tiles(path)
    assert [d.rule_id for d in defects] == [DAT_TILE_SIZE]
    assert "square" in defects[0].message


def test_untiled_raster_is_skipped_by_the_tile_check(tmp_path: Path) -> None:
    # Tiling itself is a base-COG requirement; cog_validate owns reporting it.
    path = tmp_path / "striped.tif"
    assets.write_plain_tiff(path)
    assert _tiles(path) == []


# --- overview cutoff uses the file's own tile size (PTL-DAT-011) -------------


def test_raster_larger_than_its_own_small_tile_needs_overviews(tmp_path: Path) -> None:
    # 400px with 256px tiles: within the old fixed 512px cutoff, but larger
    # than its own tile, so overviews are required (formats.md:133).
    path = tmp_path / "small_tiles.tif"
    assets.write_cog(path, size=400, blocksize=256, overviews=False)
    defects = [d for d in _raster(path) if d.rule_id == DAT_OVERVIEWS]
    assert len(defects) == 1
    assert "256px" in defects[0].message


# --- overview format and scene masks (PTL-DAT-018/019) ----------------------

_COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"


def _display(tmp_path: Path, kind: Kind, roles: list[str], **cog: Any) -> list[DataDefect]:
    path = tmp_path / "raster.tif"
    assets.write_cog(path, size=256, **cog)
    asset = {"href": "./raster.tif", "type": _COG_TYPE, "roles": roles}
    node = _node_with_asset(asset)
    node = Node(path=node.path, abs_path=node.abs_path, kind=kind, id=node.id, data=node.data)
    with AssetFiles(_loc(path)) as files:
        return raster.check_display(node, "a", asset, files)


@pytest.mark.parametrize(
    ("cog", "flagged"),
    [
        ({"count": 3}, False),
        ({"count": 4, "alpha": True}, False),
        ({"count": 4}, True),
        ({"count": 1}, True),
        ({"count": 3, "dtype": "uint16"}, True),
    ],
    ids=["rgb", "rgba", "four-bands", "one-band", "16-bit"],
)
def test_overview_must_be_8bit_rgb(tmp_path: Path, cog: dict, flagged: bool) -> None:
    defects = _display(tmp_path, "collection", ["visual", "overview"], **cog)
    assert [d.rule_id for d in defects] == ([DAT_OVERVIEW_FORMAT] if flagged else [])
    assert all(d.severity is Severity.WARNING for d in defects)


@pytest.mark.parametrize("roles", [["data"], ["overview"]])
def test_non_overview_collection_raster_is_not_judged(tmp_path: Path, roles: list[str]) -> None:
    assert _display(tmp_path, "collection", roles, count=1, dtype="uint16") == []


@pytest.mark.parametrize(
    ("kind", "cog", "flagged"),
    [
        ("item", {"count": 3}, True),
        ("item", {"count": 3, "nodata": 0}, False),
        ("item", {"count": 4, "alpha": True}, False),
        ("item", {"count": 3, "mask": True}, False),
        ("item", {"count": 1}, False),
        ("collection", {"count": 3}, False),
    ],
    ids=["unmasked-rgb", "nodata", "alpha", "internal-mask", "single-band", "collection-asset"],
)
def test_imagery_scene_declares_nodata_or_alpha(
    tmp_path: Path, kind: Kind, cog: dict, flagged: bool
) -> None:
    defects = _display(tmp_path, kind, ["data"], **cog)
    assert [d.rule_id for d in defects] == ([DAT_SCENE_MASK] if flagged else [])
    assert all(d.severity is Severity.WARNING for d in defects)


@pytest.mark.parametrize("role", ["cloud", "data-mask"])
def test_mask_asset_is_not_an_imagery_scene(tmp_path: Path, role: str) -> None:
    """Planet's 8-band udm2 asset carries these roles; its zeros are values."""
    assert _display(tmp_path, "item", ["data", role], count=8) == []


def test_check_node_reports_an_unmasked_scene(tmp_path: Path) -> None:
    path = tmp_path / "scene.tif"
    assets.write_cog(path, size=256, count=3)
    asset = {"href": "./scene.tif", "type": _COG_TYPE, "roles": ["data"]}
    defects = checks.check_node(_node_with_asset(asset), _FileReader("./scene.tif", path))
    assert DAT_SCENE_MASK in [d.rule_id for d in defects]


def test_unreadable_raster_is_left_to_the_cog_check(tmp_path: Path) -> None:
    path = tmp_path / "broken.tif"
    path.write_bytes(b"not a tiff")
    asset = {"href": "./broken.tif", "type": _COG_TYPE, "roles": ["data"]}
    with AssetFiles(_loc(path)) as files:
        assert raster.check_display(_node_with_asset(asset), "a", asset, files) == []


# --- partition schema consistency (PTL-DAT-014) ------------------------------


_PARTITION_COLUMNS = [
    {"name": name, "description": "The column of the same name."}
    for name in ("geometry", "value", "bbox")
]


def _partitioned_collection(directory: Path, glob: str = "parts/*.parquet") -> Node:
    return Node(
        path=PurePosixPath("buildings/collection.json"),
        abs_path=directory / "collection.json",
        kind="collection",
        id="buildings",
        data={"type": "Collection", "partition:glob": glob, "table:columns": _PARTITION_COLUMNS},
    )


def test_partition_glob_matches_use_posix_names(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("buildings", assets={}, **{"partition:glob": "parts/*.parquet"})
    catalog.write()
    parts = tmp_path / "buildings" / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", version="1.0.0")
    result = CliRunner().invoke(main, ["check", "--json", str(tmp_path)])
    assert result.exit_code == 1, result.output
    findings = [
        finding
        for finding in json.loads(result.output)["findings"]
        if finding["rule_id"] == DAT_GEOPARQUET_VERSION
    ]
    assert len(findings) == 1
    finding = findings[0]
    assert finding["message"].startswith("partition file 'parts/b.parquet' geo metadata")
    assert "\\" not in finding["message"]
    assert finding["path"] == "buildings/collection.json"
    assert finding["json_pointer"] == "/partition:glob"


def test_consistent_partition_schemas_are_clean(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet")
    assert _partition_schemas(_partitioned_collection(tmp_path)) == []


def test_diverging_partition_schemas_flag_dat_014(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", columns={"extra": list(range(6))})
    defects = _partition_schemas(_partitioned_collection(tmp_path))
    assert [d.rule_id for d in defects] == [DAT_PARTITION_SCHEMA]
    assert defects[0].severity is Severity.ERROR
    assert "extra" in defects[0].message
    assert defects[0].json_pointer == "/partition:glob"


def test_a_bucket_glob_is_not_listed_by_a_local_reader(tmp_path: Path) -> None:
    # _NoAssets reads no remote file, as with --data-scope local: no request goes out.
    node = _partitioned_collection(tmp_path, glob="s3://bucket/parts/*.parquet")
    assert _partition_schemas(node) == []


def test_escaping_partition_glob_is_skipped(tmp_path: Path) -> None:
    node = _partitioned_collection(tmp_path, glob="../elsewhere/*.parquet")
    assert _partition_schemas(node) == []


def test_single_partition_file_has_nothing_to_compare(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assert _partition_schemas(_partitioned_collection(tmp_path)) == []


# --- partition bytes (PTL-DAT-006/007/008/012 over the glob) -----------------
# A partitioned collection has no data asset, so these drive the pass that walks the glob.


class _NoAssets:
    """A reader for a collection that declares no asset."""

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        return None

    def locate(self, node: Node, href: str) -> Locator | None:
        return None


def _partition_schemas(node: Node) -> list:
    schemas, _ = partitions.check_partitions(node, _NoAssets())
    return schemas


def _partition_bytes(node: Node, reader: AssetReader | None = None) -> list:
    _, groups = partitions.check_partitions(node, reader or _NoAssets())
    source = DataResults()
    for defects, total in groups:
        source.extend(defects, partition_total=total)
    return source.build()


def test_conformant_partitions_are_clean(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet")
    defects = _partition_bytes(_partitioned_collection(tmp_path))
    # Six-row fixtures are under both ordering floors, which is reported, not an error.
    assert _errors(defects) == []
    assert [(d.rule_id, d.severity) for d in defects] == [(DAT_ORDERING, Severity.INFO)]
    assert defects[0].message.startswith("2 of 2 partition files")
    assert "could not be evaluated" in defects[0].message


def test_oversized_partition_row_group_flags_dat_008(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(
        parts / "b.parquet", points=assets.ordered_points(150_001), row_group_size=200_000
    )
    defects = _errors(_partition_bytes(_partitioned_collection(tmp_path)))
    assert [d.rule_id for d in defects] == [DAT_ROWGROUP_SIZE]
    assert defects[0].json_pointer == "/partition:glob"
    assert defects[0].message.startswith("partition file 'parts/b.parquet' has a row group")


def test_legacy_geoparquet_partition_flags_dat_012(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", version="1.0.0")
    ids = [d.rule_id for d in _partition_bytes(_partitioned_collection(tmp_path))]
    assert DAT_GEOPARQUET_VERSION in ids


def test_partition_without_rowgroup_stats_flags_dat_007(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", covering=False)
    defects = _errors(_partition_bytes(_partitioned_collection(tmp_path)))
    assert [d.rule_id for d in defects] == [DAT_ROWGROUP_STATS]


def test_unordered_partition_rows_flag_dat_006(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", points=assets.interleaved_points())
    defects = _warnings(_partition_bytes(_partitioned_collection(tmp_path)))
    assert [d.rule_id for d in defects] == [DAT_ORDERING]
    assert "partition file 'parts/b.parquet' rows are not spatially ordered" in defects[0].message


def test_one_defect_reports_the_file_alone(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(parts / "b.parquet", version="1.0.0")
    defects = _partition_bytes(_partitioned_collection(tmp_path))
    message = next(d for d in defects if d.rule_id == DAT_GEOPARQUET_VERSION).message
    assert message.startswith("partition file 'parts/b.parquet' geo metadata")
    assert "partition files fail" not in message


def test_many_failing_partitions_fold_into_one_defect(tmp_path: Path) -> None:
    """Hundreds of partitions come from one job, so one bad setting reports once."""
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    for name in ("b", "c", "d"):
        assets.write_geoparquet(parts / f"{name}.parquet", version="1.0.0")
    defects = [
        d
        for d in _partition_bytes(_partitioned_collection(tmp_path))
        if d.rule_id == DAT_GEOPARQUET_VERSION
    ]
    assert len(defects) == 1
    assert defects[0].message.startswith("3 of 4 partition files fail this check;")
    assert "partition file 'parts/b.parquet'" in defects[0].message


def test_partition_severities_fold_separately() -> None:
    """An ERROR and a WARNING of one rule stay two findings, not one."""
    defects = [
        DataDefect(DAT_ROWGROUP_STATS, Severity.ERROR, "e", "x"),
        DataDefect(DAT_ROWGROUP_STATS, Severity.WARNING, "w", "x"),
    ]
    source = DataResults()
    source.extend(defects, partition_total=2)
    folded = source.build()
    assert [d.severity for d in folded] == [Severity.ERROR, Severity.WARNING]


def test_plain_parquet_partitions_are_left_alone(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet", geo=False, covering=False)
    assets.write_geoparquet(parts / "b.parquet", geo=False, covering=False)
    assert _partition_bytes(_partitioned_collection(tmp_path)) == []


def test_unreadable_partition_reports_unavailable_data(tmp_path: Path) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "a.parquet").write_bytes(b"not parquet")
    defects = _partition_bytes(_partitioned_collection(tmp_path))
    assert len(defects) == 1
    assert defects[0].rule_id == DAT_UNAVAILABLE
    assert defects[0].severity is Severity.WARNING


@pytest.mark.parametrize(
    "glob",
    ["s3://bucket/parts/*.parquet", "https://example.org/parts/*.parquet", "/abs/*.parquet"],
)
def test_unlistable_partition_glob_is_skipped(tmp_path: Path, glob: str) -> None:
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet", version="1.0.0")
    assert _partition_bytes(_partitioned_collection(tmp_path, glob=glob)) == []


def test_escaping_partition_glob_reads_no_bytes(tmp_path: Path) -> None:
    node = _partitioned_collection(tmp_path, glob="../elsewhere/*.parquet")
    assert _partition_bytes(node) == []


def test_collection_without_a_glob_reads_no_bytes(tmp_path: Path) -> None:
    node = _partitioned_collection(tmp_path)
    del node.data["partition:glob"]
    assert _partition_bytes(node) == []


def test_a_file_that_is_also_an_asset_reports_once(tmp_path: Path) -> None:
    """A glob wide enough to match a declared asset must not fault it twice."""
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet", version="1.0.0")
    node = _partitioned_collection(tmp_path)
    node.data["assets"] = {
        "data": {"href": "./parts/a.parquet", "type": "application/vnd.apache.parquet"}
    }
    reader = _FileReader("./parts/a.parquet", parts / "a.parquet")
    assert _partition_bytes(node, reader) == []
    ids = [d.rule_id for d in checks.check_node(node, reader)]
    assert ids.count(DAT_GEOPARQUET_VERSION) == 1


def test_assetless_partitioned_collection_reports_through_check_node(tmp_path: Path) -> None:
    """An asset-less partitioned collection, the shape formats.md prescribes, reaches each check."""
    parts = tmp_path / "parts"
    parts.mkdir()
    assets.write_geoparquet(parts / "a.parquet")
    assets.write_geoparquet(
        parts / "b.parquet", points=assets.ordered_points(150_001), row_group_size=200_000
    )
    node = _partitioned_collection(tmp_path)
    assert node.data.get("assets") is None
    defects = checks.check_node(node, _NoAssets())
    assert [d.rule_id for d in _errors(defects)] == [DAT_ROWGROUP_SIZE]


# --- tabular collections (PTL-DAT-015) --------------------------------------


def _tabular_collection(**overrides: object) -> Node:
    data: dict = {
        "type": "Collection",
        "id": "tables",
        "extent": {"spatial": {"bbox": [[4.0, 50.0, 6.0, 52.0]]}},
    }
    data.update(overrides)
    return Node(
        path=PurePosixPath("tables/collection.json"),
        abs_path=Path("/nowhere/collection.json"),
        kind="collection",
        id="tables",
        data=data,
    )


def _tabular(node: Node, path: Path) -> list:
    asset = {"href": "./data.parquet", "roles": ["data"]}
    return geoparquet.check_tabular(node, "data", asset, _files(path))


def _timestamp_column() -> dict[str, list[object]]:
    return {"observed": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(6)]}


def test_tabular_without_table_columns_flags_dat_015(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    defects = _tabular(_tabular_collection(), path)
    assert [d.rule_id for d in defects] == [DAT_TABULAR]
    assert defects[0].severity is Severity.WARNING
    assert "table:columns" in defects[0].message


def test_tabular_with_table_columns_is_clean(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    node = _tabular_collection(
        **{"table:columns": [{"name": "value", "type": "int64", "description": "a value"}]}
    )
    assert _tabular(node, path) == []


def test_tabular_with_asset_level_table_columns_is_clean(tmp_path: Path) -> None:
    # The table extension allows table:columns on the asset as well as on
    # the object carrying it.
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    asset = {
        "href": "./data.parquet",
        "roles": ["data"],
        "table:columns": [{"name": "value", "type": "int64", "description": "a value"}],
    }
    assert geoparquet.check_tabular(_tabular_collection(), "data", asset, _files(path)) == []


def test_tabular_temporal_column_without_extent_flags_dat_015(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False, columns=_timestamp_column())
    node = _tabular_collection(**{"table:columns": [{"name": "observed"}]})
    defects = _tabular(node, path)
    assert [d.rule_id for d in defects] == [DAT_TABULAR]
    assert "extent.temporal" in defects[0].message


def test_tabular_temporal_column_with_extent_is_clean(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False, columns=_timestamp_column())
    node = _tabular_collection(
        **{
            "table:columns": [{"name": "observed"}],
            "extent": {
                "spatial": {"bbox": [[4.0, 50.0, 6.0, 52.0]]},
                "temporal": {"interval": [["2024-01-01T00:00:00Z", None]]},
            },
        }
    )
    assert _tabular(node, path) == []


def test_geoparquet_is_not_tabular(tmp_path: Path) -> None:
    # A 'geo' metadata key marks GeoParquet: the geospatial rules own it and
    # the tabular SHOULDs stay silent.
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    assert _tabular(_tabular_collection(), path) == []


def test_non_data_roles_are_not_tabular(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    asset = {"href": "./data.parquet", "roles": ["metadata"]}
    assert geoparquet.check_tabular(_tabular_collection(), "data", asset, _files(path)) == []


def test_item_level_parquet_is_not_tabular(tmp_path: Path) -> None:
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    node = _node_with_asset({"href": "./data.parquet", "roles": ["data"]})
    assert geoparquet.check_tabular(node, "data", node.data["assets"]["a"], _files(path)) == []


# --- vector column documentation (PTL-DAT-017) ------------------------------


_COLUMNS = [{"name": "value", "type": "int64", "description": "a value"}]


def _vector_item(**overrides: object) -> Node:
    data: dict = {
        "type": "Feature",
        "id": "points",
        "properties": {"datetime": "2024-01-01T00:00:00Z"},
    }
    data.update(overrides)
    return Node(
        path=PurePosixPath("tables/points/points.json"),
        abs_path=Path("/nowhere/points.json"),
        kind="item",
        id="points",
        data=data,
    )


def _vector(node: Node, path: Path, **asset_fields: object) -> list:
    asset = {"href": "./data.parquet", "roles": ["data"], **asset_fields}
    return geoparquet.check_vector_columns(node, "data", asset, _files(path))


def test_vector_collection_without_table_columns_flags_dat_017(tmp_path: Path) -> None:
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    defects = _vector(_tabular_collection(), path)
    assert [d.rule_id for d in defects] == [DAT_VECTOR_COLUMNS]
    assert defects[0].severity is Severity.WARNING
    assert "the collection does not document its columns" in defects[0].message


def test_vector_collection_with_table_columns_is_clean(tmp_path: Path) -> None:
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    assert _vector(_tabular_collection(**{"table:columns": _COLUMNS}), path) == []


def test_vector_collection_with_asset_level_table_columns_is_clean(tmp_path: Path) -> None:
    # PORTO-FMT-048: a collection whose data assets describe differing schemas
    # MAY declare table:columns per asset instead of on the collection.
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    assert _vector(_tabular_collection(), path, **{"table:columns": _COLUMNS}) == []


def test_vector_item_without_table_columns_flags_dat_017(tmp_path: Path) -> None:
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    defects = _vector(_vector_item(), path)
    assert [d.rule_id for d in defects] == [DAT_VECTOR_COLUMNS]
    assert "the item does not document its columns in properties" in defects[0].message


def test_vector_item_with_table_columns_in_properties_is_clean(tmp_path: Path) -> None:
    # PORTO-FMT-047 asks for the field in properties, where an item's fields
    # live, not at the top level.
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    properties = {"datetime": "2024-01-01T00:00:00Z", "table:columns": _COLUMNS}
    assert _vector(_vector_item(properties=properties), path) == []


def test_plain_parquet_is_not_vector(tmp_path: Path) -> None:
    # No 'geo' metadata key: the Tabular Data SHOULDs own it and PTL-DAT-017
    # stays silent, which is the mirror of test_geoparquet_is_not_tabular.
    path = tmp_path / "plain.parquet"
    assets.write_geoparquet(path, geo=False)
    assert _vector(_tabular_collection(), path) == []


# --- column descriptions (PTL-DAT-020) --------------------------------------
# PORTO-FMT-077: describe every table:columns entry; PORTO-FMT-078: a mirror without them says so in README.


def _described(node: Node, **asset_fields: object) -> list:
    asset = {"href": "./data.parquet", "roles": ["data"], **asset_fields}
    return core_checks.check_column_descriptions(node, "data", asset)


def test_columns_without_descriptions_flag_dat_020() -> None:
    columns = [
        {"name": "value", "type": "int64"},
        {"name": "label", "type": "string", "description": "a label"},
    ]
    defects = _described(_tabular_collection(**{"table:columns": columns}))
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]
    assert defects[0].severity is Severity.WARNING
    assert "1 of 2" in defects[0].message
    assert "value" in defects[0].message
    assert "README" in defects[0].message


def test_columns_with_descriptions_are_clean() -> None:
    assert _described(_tabular_collection(**{"table:columns": _COLUMNS})) == []


def test_a_blank_description_does_not_count() -> None:
    # An empty string satisfies the key but documents nothing.
    columns = [{"name": "value", "type": "int64", "description": "   "}]
    defects = _described(_tabular_collection(**{"table:columns": columns}))
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]


def test_a_description_that_is_not_text_does_not_count() -> None:
    columns = [{"name": "value", "type": "int64", "description": 5}]
    defects = _described(_tabular_collection(**{"table:columns": columns}))
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]


def test_described_collection_columns_do_not_hide_bare_asset_columns() -> None:
    bare = [{"name": "extra", "type": "int64"}]
    node = _tabular_collection(**{"table:columns": _COLUMNS})
    defects = _described(node, **{"table:columns": bare})
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]
    assert f"1 of {len(_COLUMNS) + 1}" in defects[0].message
    assert "extra" in defects[0].message


def test_assetless_partitioned_collection_gets_dat_020(tmp_path: Path) -> None:
    # The shape formats.md prescribes: columns on the collection, data
    # through an s3:// glob that the data pass does not list, no data asset.
    node = _partitioned_collection(tmp_path, glob="s3://bucket/parts/*.parquet")
    node.data["table:columns"] = [{"name": "value", "type": "int64"}]
    node.data["assets"] = {"visual": {"href": "./b.pmtiles", "roles": ["visual"]}}
    defects = core_checks.check_collection_column_descriptions(node)
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]
    assert defects[0].json_pointer == "/table:columns"
    assert "1 of 1" in defects[0].message
    assert [d.rule_id for d in checks.check_node(node, _NoAssets())] == [DAT_COLUMN_DESCRIPTIONS]


def test_partitioned_collection_with_a_data_asset_is_left_to_the_asset_check(
    tmp_path: Path,
) -> None:
    node = _partitioned_collection(tmp_path)
    node.data["table:columns"] = [{"name": "value", "type": "int64"}]
    node.data["assets"] = {"data": {"href": "./d.parquet", "roles": ["data"]}}
    assert core_checks.check_collection_column_descriptions(node) == []


def test_an_unpartitioned_collection_without_a_data_asset_gets_dat_020() -> None:
    # PORTO-FMT-077 binds the columns a collection declares on itself, even
    # when its items, not a collection asset, carry the files.
    bare = [{"name": "value", "type": "int64"}]
    defects = core_checks.check_collection_column_descriptions(
        _tabular_collection(**{"table:columns": bare})
    )
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]
    assert defects[0].message.startswith("collection: 1 of 1")


def test_described_collections_and_items_get_no_collection_finding(tmp_path: Path) -> None:
    check = core_checks.check_collection_column_descriptions
    described = _partitioned_collection(tmp_path)
    described.data["table:columns"] = _COLUMNS
    assert check(described) == []
    item = _tabular_collection(**{"table:columns": [{"name": "value", "type": "int64"}]})
    item.kind = "item"
    assert check(item) == []


def test_more_than_five_bare_columns_are_summarized() -> None:
    columns = [{"name": f"c{i}", "type": "int64"} for i in range(7)]
    defects = _described(_tabular_collection(**{"table:columns": columns}))
    assert "c0, c1, c2, c3, c4, and 2 more" in defects[0].message


def test_asset_level_columns_are_read() -> None:
    columns = [{"name": "value", "type": "int64"}]
    defects = _described(_tabular_collection(), **{"table:columns": columns})
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]


def test_undeclared_columns_are_not_this_rules_business() -> None:
    # Declaring nothing at all is PTL-DAT-015 or PTL-DAT-017's finding.
    assert _described(_tabular_collection()) == []


def test_item_column_descriptions_are_read_from_properties() -> None:
    properties = {
        "datetime": "2024-01-01T00:00:00Z",
        "table:columns": [{"name": "value", "type": "int64"}],
    }
    defects = _described(_vector_item(properties=properties))
    assert [d.rule_id for d in defects] == [DAT_COLUMN_DESCRIPTIONS]


def test_non_data_roles_carry_no_column_finding() -> None:
    columns = [{"name": "value", "type": "int64"}]
    node = _tabular_collection(**{"table:columns": columns})
    asset = {"href": "./x.parquet", "roles": ["metadata"]}
    assert core_checks.check_column_descriptions(node, "x", asset) == []


def test_non_data_roles_are_not_vector(tmp_path: Path) -> None:
    path = tmp_path / "geo.parquet"
    assets.write_geoparquet(path)
    asset = {"href": "./data.parquet", "roles": ["metadata"]}
    assert geoparquet.check_vector_columns(_tabular_collection(), "data", asset, _files(path)) == []


# --- Classification color table (PTL-DAT-021) ------------------------------

# The geohazards-tep flood COG's color table: nodata 0 transparent, then
# black, blue, green and cyan.
_FLOOD_TABLE = {
    0: (0, 0, 0, 0),
    1: (0, 0, 0, 255),
    2: (0, 0, 255, 255),
    3: (0, 255, 0, 255),
    4: (0, 255, 255, 255),
}


def _classified_asset(**hints: str) -> dict:
    classes = [{"value": 0, "name": "no-data", "title": "No data", "nodata": True}]
    for value, name in enumerate(("unchanged", "permanent-water", "flood", "receded"), start=1):
        entry = {"value": value, "name": name, "title": name.replace("-", " ").capitalize()}
        if name in hints:
            entry["color_hint"] = hints[name]
        classes.append(entry)
    return {"bands": [{"nodata": 0, "data_type": "uint8", "classification:classes": classes}]}


def test_class_colors_matching_the_color_table_are_clean(tmp_path: Path) -> None:
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    asset = _classified_asset(unchanged="000000", flood="00ff00", receded="00FFFF")
    assert _raster(path, asset) == []


def test_class_color_differing_from_the_color_table_is_a_warning(tmp_path: Path) -> None:
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    defects = _raster(path, _classified_asset(**{"permanent-water": "1E90FF"}))
    assert [d.rule_id for d in defects] == [DAT_CLASS_COLORS]
    assert defects[0].severity is Severity.WARNING
    assert defects[0].json_pointer == "/assets/data/bands/0/classification:classes/2/color_hint"
    assert (defects[0].expected, defects[0].actual) == ("0000FF", "1E90FF")


def test_asset_level_classes_compare_against_a_single_band(tmp_path: Path) -> None:
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    classes = [{"value": 3, "name": "flood", "color_hint": "FF0000"}]
    defects = _raster(path, {"nodata": 0, "classification:classes": classes})
    assert [d.json_pointer for d in defects] == ["/assets/data/classification:classes/0/color_hint"]


def test_class_colors_without_a_color_table_have_nothing_to_compare(tmp_path: Path) -> None:
    path = tmp_path / "plain.tif"
    assets.write_cog(path, nodata=0)
    assert _raster(path, _classified_asset(flood="FF0000")) == []


def test_nodata_class_hint_is_compared_too(tmp_path: Path) -> None:
    # PORTO-FMT-054 names each class, the nodata class included.
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    asset = _classified_asset()
    asset["bands"][0]["classification:classes"][0]["color_hint"] = "FFFFFF"
    defects = _raster(path, asset)
    assert [d.json_pointer for d in defects] == [
        "/assets/data/bands/0/classification:classes/0/color_hint"
    ]


def test_unmarked_nodata_class_is_left_to_the_metadata_rule(tmp_path: Path) -> None:
    # PTL-CLS-003 compares the class with the metadata nodata (PORTO-FMT-057).
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    asset = _classified_asset()
    del asset["bands"][0]["classification:classes"][0]["nodata"]
    assert _raster(path, asset) == []


def test_malformed_hint_is_left_to_the_metadata_rule(tmp_path: Path) -> None:
    # PTL-CLS-002 reports a '#'-prefixed hint, so the data pass does not.
    path = tmp_path / "flood.tif"
    assets.write_cog(path, nodata=0, colormap=_FLOOD_TABLE)
    assert _raster(path, _classified_asset(flood="#FF0000")) == []


def test_asset_classes_on_a_multi_band_file_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "three.tif"
    assets.write_cog(path, count=3)
    classes = [{"value": 1, "name": "urban", "title": "Urban"}]
    defects = _raster(path, {"classification:classes": classes})
    assert [
        (d.rule_id, d.severity, d.json_pointer) for d in defects if d.rule_id == DAT_CLASS_COLORS
    ] == [(DAT_CLASS_COLORS, Severity.ERROR, "/assets/data/classification:classes")]


def test_band_classes_on_a_multi_band_file_are_placed(tmp_path: Path) -> None:
    path = tmp_path / "three.tif"
    assets.write_cog(path, count=3)
    classes = [{"value": 1, "name": "urban", "title": "Urban"}]
    bands = [{"classification:classes": classes}, {}, {}]
    assert [d for d in _raster(path, {"bands": bands}) if d.rule_id == DAT_CLASS_COLORS] == []


def test_band_classes_on_a_single_band_file_belong_on_the_asset(tmp_path: Path) -> None:
    # The metadata declares two bands, but the file has one.
    path = tmp_path / "one.tif"
    assets.write_cog(path)
    classes = [{"value": 1, "name": "urban", "title": "Urban"}]
    bands = [{"classification:classes": classes}, {}]
    defects = [d for d in _raster(path, {"bands": bands}) if d.rule_id == DAT_CLASS_COLORS]
    assert [(d.severity, d.json_pointer) for d in defects] == [
        (Severity.ERROR, "/assets/data/bands/0/classification:classes")
    ]


def test_classes_on_a_band_the_file_lacks_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "three.tif"
    assets.write_cog(path, count=2)
    classes = [{"value": 1, "name": "urban", "title": "Urban"}]
    bands = [{}, {}, {"classification:classes": classes}]
    defects = [d for d in _raster(path, {"bands": bands}) if d.rule_id == DAT_CLASS_COLORS]
    assert [(d.severity, d.json_pointer) for d in defects] == [
        (Severity.ERROR, "/assets/data/bands/2/classification:classes")
    ]


def test_legacy_classes_on_a_band_the_file_lacks_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "one.tif"
    assets.write_cog(path)
    classes = [{"value": 1, "name": "urban", "title": "Urban"}]
    asset = {
        "classification:classes": classes,
        "raster:bands": [{"classification:classes": classes}, {"classification:classes": classes}],
    }
    defects = [d for d in _raster(path, asset) if d.rule_id == DAT_CLASS_COLORS]
    assert [d.json_pointer for d in defects] == [
        "/assets/data/raster:bands/1/classification:classes"
    ]


def test_unreadable_color_table_is_info(tmp_path: Path) -> None:
    path = tmp_path / "broken.tif"
    path.write_bytes(b"II*\x00not a tiff")
    files = _files(path)
    defects = raster._check_class_colors("data", _classified_asset(flood="FF0000"), files)
    assert [(d.rule_id, d.severity) for d in defects] == [(DAT_CLASS_COLORS, Severity.INFO)]


def test_footer_weights_skip_a_null_only_row_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A null-only row group has no box. Its rows and bytes must leave the
    # weights too, or every later group is weighed by its neighbour's counts.
    points = assets.interleaved_points()
    points[4:4] = [(0.0, 0.0), (0.0, 0.0)]
    path = tmp_path / "nulls.parquet"
    assets.write_geoparquet(path, points=points, null_rows={4, 5})
    meta = pq.ParquetFile(path).metadata
    found = geoparquet._covering_bboxes(pq.ParquetFile(path), _geo(pq.ParquetFile(path)))
    assert found is not None
    boxes, kept = found
    assert 2 not in kept
    assert len(kept) == len(boxes) == meta.num_row_groups - 1
    layouts: list[Any] = []
    real = geoparquet._ordering_defects

    def capture(*args: Any, **kwargs: Any) -> list[DataDefect]:
        layouts.append(args[3])
        return real(*args, **kwargs)

    monkeypatch.setattr(geoparquet, "_ordering_defects", capture)
    _gpq(path)
    (layout,) = layouts
    assert layout.row_counts == [meta.row_group(i).num_rows for i in kept]
    assert len(layout.sizes) == len(layout.bboxes)
    # Messages and the row check still report the whole file.
    assert layout.shape == (meta.num_rows, meta.num_row_groups)


def test_every_native_geometry_column_needs_statistics(monkeypatch: pytest.MonkeyPatch) -> None:
    # PORTO-FMT-007: native GeospatialStatistics per geometry column chunk.
    box = (0.0, 0.0, 1.0, 1.0)
    groups = [
        _FakeRowGroup(
            [_FakeColumn("geometry", _FakeGeoStats(box)), _FakeColumn("footprint", stats)]
        )
        for stats in (_FakeGeoStats(box), None)
    ]
    monkeypatch.setattr(geoparquet, "_native_geo_columns", lambda _p: ["geometry", "footprint"])
    boxes, defects = geoparquet._rowgroup_stat_defects("data", _FakeParquet(groups), _GEO_2X)
    assert boxes == ([box, box], [0, 1])  # of the primary column, which has them all
    assert [(d.rule_id, d.severity) for d in defects] == [(DAT_ROWGROUP_STATS, Severity.ERROR)]
    assert "footprint" in defects[0].message


@pytest.mark.parametrize(
    ("version", "native", "severity"),
    [
        ("1.1.0", False, None),
        ("2.0.0", True, None),
        ("1.1.0-rc.1", False, Severity.WARNING),
        ("2.0.0-beta.1", True, Severity.WARNING),
        ("1.0.0", False, Severity.ERROR),
        ("1.0.0", True, Severity.WARNING),
        (None, True, Severity.WARNING),
    ],
)
def test_geoparquet_version_severity(
    version: str | None, native: bool, severity: Severity | None
) -> None:
    geo = {"primary_column": "geometry"} | ({"version": version} if version else {})
    defects = geoparquet._check_geoparquet_version("data", geo, native=native)
    assert [d.severity for d in defects] == ([] if severity is None else [severity])
    if severity is not None and native:
        assert "native geospatial columns meet the rule" in defects[0].message


def test_a_stale_geo_key_on_a_native_file_warns(tmp_path: Path) -> None:
    path = tmp_path / "native.parquet"
    assets.write_native_geoparquet(path)
    table = pq.read_table(path)
    geo = {"version": "1.0.0", "primary_column": "geometry", "columns": {"geometry": {}}}
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
    versions = [d for d in _gpq(path) if d.rule_id == DAT_GEOPARQUET_VERSION]
    assert [d.severity for d in versions] == [Severity.WARNING]


@pytest.mark.parametrize(
    ("geo", "columns", "expected"),
    [(True, False, [DAT_VECTOR_COLUMNS]), (True, True, []), (False, False, [])],
)
def test_partitioned_vector_data_needs_collection_columns(
    tmp_path: Path, geo: bool, columns: bool, expected: list[str]
) -> None:
    # PORTO-FMT-046: a vector collection documents its columns on itself.
    parts = tmp_path / "parts"
    parts.mkdir()
    for name in ("a", "b"):
        assets.write_geoparquet(parts / f"{name}.parquet", geo=geo)
    node = _partitioned_collection(tmp_path)
    if not columns:
        del node.data["table:columns"]
    defects = _partition_schemas(node)
    assert [d.rule_id for d in defects] == expected
    if expected:
        assert defects[0].json_pointer == "/partition:glob"


def _two_native_columns(path: Path, null_first_group: str) -> None:
    points = assets.ordered_points(20)
    wkb = [struct.pack("<BIdd", 1, 1, x, y) for x, y in points]
    g2 = [None] * 10 + wkb[10:] if null_first_group == "g2" else wkb
    columns: dict[str, list[object]] = {
        "g2": pa.ExtensionArray.from_storage(  # type: ignore[dict-item]
            assets._wkb_geometry_type(), pa.array(g2, type=pa.binary())
        )
    }
    assets.write_native_geoparquet(path, points=points, row_group_size=10, columns=columns)


def test_an_all_null_native_chunk_is_not_missing_statistics(tmp_path: Path) -> None:
    # pyarrow writes empty GeospatialStatistics for an all-null chunk.
    path = tmp_path / "two.parquet"
    _two_native_columns(path, "g2")
    column = pq.ParquetFile(path).metadata.row_group(0).column(2)
    assert column.geo_statistics is not None
    assert column.geo_statistics.xmin is None
    assert DAT_ROWGROUP_STATS not in [d.rule_id for d in _gpq(path)]
    found = geoparquet._native_bboxes(pq.ParquetFile(path), {"primary_column": "g2"})
    assert found is not None
    assert found[1] == [1]


def test_empty_native_statistics_on_a_chunk_with_rows_are_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "two.parquet"
    _two_native_columns(path, "g2")
    monkeypatch.setattr(geoparquet, "_holds_no_geometry", lambda *_args: False)
    defects = [d for d in _gpq(path) if d.rule_id == DAT_ROWGROUP_STATS]
    assert [d.severity for d in defects] == [Severity.ERROR]
    assert "g2" in defects[0].message


def test_an_unreadable_chunk_does_not_prove_it_empty() -> None:
    class Broken:
        def read_row_group(self, *_args: object, **_kwargs: object) -> object:
            raise OSError("gone")

    assert geoparquet._holds_no_geometry(Broken(), 0, "g2") is False


@pytest.mark.parametrize("size", [-1, -1.0, 1.5, "3"])
def test_a_size_that_no_file_can_have_reads_no_bytes(size: object) -> None:
    chunks = iter([b"abc"])

    class Unread(_FileReader):
        def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
            return chunks

    asset = {"href": "./x.bin", "file:size": size}
    reader = Unread("./x.bin", Path("x.bin"))
    node = _node_with_asset(asset)
    assert check_bytes("a", asset=asset, expected=None, node=node, reader=reader) == []
    assert list(chunks) == [b"abc"]


@pytest.mark.parametrize("size", [-1, -1.0, 1.5, "3", True])
def test_a_size_that_no_file_can_have_is_not_compared_with_a_full_read(
    tmp_path: Path, size: object
) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    checksum = "1220" + hashlib.sha256(b"abc").hexdigest()
    asset = {"href": "./x.bin", "file:size": size, "file:checksum": checksum}
    reader = _FileReader("./x.bin", path)
    node = _node_with_asset(asset)
    assert check_bytes("a", asset=asset, expected=None, node=node, reader=reader) == []
    wrong = check_bytes(
        "a", asset={**asset, "file:size": 4}, expected=None, node=node, reader=reader
    )
    assert [defect.rule_id for defect in wrong] == [DAT_SIZE]
