"""The bbox in the ``geo`` metadata, compared with the row-group statistics (PTL-DAT-026)."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
from pyproj import CRS

from rashid_core import validate
from rashid_core.ids import DAT_CONSISTENCY, DAT_GEO_BBOX, DAT_ROWGROUP_STATS, DAT_UNAVAILABLE
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json
from tests.integration import _data_assets as assets
from tests.integration.test_declared_crs import parquet_item

pytestmark = pytest.mark.integration

_WRONG = [14.0, 50.0, 16.0, 52.0]
_INF = float("inf")
_Row = tuple[float, float, float, float]


def _findings(root: Path, rule_id: str = DAT_GEO_BBOX) -> list[Finding]:
    return findings_for(validate(root), rule_id)


def _declare(root: Path, bbox: list[float]) -> None:
    mutate_json(root / "roads" / "part" / "part.json", lambda data: data.update(bbox=bbox))


def test_a_wrong_bbox_in_both_places_is_reported(tmp_path: Path) -> None:
    """The item repeats the bbox of the file, so only the statistics show that both are wrong."""
    root = parquet_item(tmp_path, geo_column={"bbox": _WRONG})
    _declare(root, _WRONG)
    (finding,) = _findings(root)
    assert finding.severity is Severity.WARNING
    assert finding.expected == pytest.approx(assets.BBOX)
    assert finding.actual == _WRONG
    assert "[4.0000, 50.0000, 6.0000, 52.0000]" in finding.message
    (footprint,) = _findings(root, DAT_CONSISTENCY)
    assert "data bbox [4.0000, 50.0000, 6.0000, 52.0000]" in footprint.message


def test_a_right_item_bbox_is_not_blamed_for_the_file(tmp_path: Path) -> None:
    root = parquet_item(tmp_path, geo_column={"bbox": _WRONG})
    assert len(_findings(root)) == 1
    assert _findings(root, DAT_CONSISTENCY) == []


def test_a_file_without_a_bbox_is_compared_by_its_statistics(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    assets.drop_geo_fields(root / "roads" / "part" / "data.parquet", "bbox")
    assert _findings(root) == _findings(root, DAT_CONSISTENCY) == []
    _declare(root, _WRONG)
    assert len(_findings(root, DAT_CONSISTENCY)) == 1


def test_partition_files_with_a_copied_bbox_are_counted(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("roads", assets={}, **{"partition:glob": "parts/*.parquet"})
    catalog.write()
    parts = tmp_path / "roads" / "parts"
    parts.mkdir()
    for index in range(3):
        points = [(x + 10 * index, y) for x, y in assets.ordered_points()]
        path = parts / f"{index}.parquet"
        assets.write_geoparquet(path, points=points, geo_column={"bbox": assets.BBOX})
    (finding,) = _findings(tmp_path)
    assert finding.message.startswith("2 of 3 partition files")


@pytest.mark.parametrize(
    ("shift", "count"), [([0.0] * 4, 0), ([0.0, 0.0, 900.0, 0.0], 0), ([0.0, 0.0, 1100.0, 0.0], 1)]
)
@pytest.mark.parametrize(("epsg", "unit"), [(28992, 1.0), (2272, 0.3048006096)])
def test_a_projected_bbox_has_a_tolerance_of_one_kilometre(
    tmp_path: Path, shift: list[float], count: int, epsg: int, unit: float
) -> None:
    """EPSG:2272 counts in US survey feet, so its tolerance is about 3281 of them."""
    points = [(2.0e5 + 5000 * i, 4.0e5 + 5000 * i) for i in range(6)]
    bbox = [*points[0], *points[-1]]
    stated = [side + metres / unit for side, metres in zip(bbox, shift, strict=True)]
    root = parquet_item(tmp_path, points=points, epsg=epsg, geo_column={"bbox": stated})
    assert len(_findings(root)) == count


@pytest.mark.parametrize(
    ("rows", "stated", "count"),
    [
        # Rows on both sides of the antimeridian, in the two forms that writers use.
        ([(170, 0, 171, 1), (-171, 0, -170, 1)], [170, 0, -170, 1], 0),
        ([(170, 0, 171, 1), (-171, 0, -170, 1)], [-171, 0, 171, 1], 0),
        ([(170, 0, 171, 1), (-171, 0, -170, 1)], [170, 0, 171, 1], 1),
        # A row that crosses it, with its own xmin > xmax.
        ([(179, 0, -179, 1)] * 2, [179, 0, -179, 1], 0),
        ([(179, 0, -179, 1)] * 2, [-180, 0, 180, 1], 0),
        ([(179, 0, -179, 1)] * 2, [10, 0, 20, 1], 1),
        # The statistics of this group are [10, 20] and do not show the crossing row.
        ([(179, 0, -179, 1), (10, 0, 20, 1)], [10, 0, -179, 1], 0),
        ([(179, 0, -179, 1), (-179.5, 0, 179.5, 1)], [-180, 0, 180, 1], 0),
        # Satellite swaths can go past 180; the bbox still is the extent of the rows.
        ([(-191, 0, -190, 1), (260, 0, 267, 1)], [-191, 0, 267, 1], 0),
        # More than a full turn is no longitude range, whatever the statistics hide.
        ([(-100, 0, -99, 1), (99, 0, 100, 1)], [-200, 0, 200, 1], 1),
        # An empty geometry with an infinite box does not look like a crossing row.
        ([(10, 0, 20, 1), (_INF, _INF, -_INF, -_INF)], [10, 0, 20, 1], 0),
        ([(10, 0, 20, 1), (_INF, _INF, -_INF, -_INF)], [50, 0, 60, 1], 1),
        # Rows that cross it by less than the rounding noise, or that count past it.
        ([(179.99999999999997, 0, -179, 1)] * 2, [-180, 0, 180, 1], 0),
        ([(170, 0, 190, 1)] * 2, [-180, 0, 180, 1], 0),
        # Every longitude, for rows that are all in one place.
        ([(10, 0, 20, 1)] * 2, [-180, 0, 180, 1], 1),
        # The groups show that the gap of this bbox is 10 degrees too small.
        ([(175, 0, 176, 1)] * 2 + [(-176, 0, -175, 1)] * 2, [170, 0, -170, 1], 1),
        # The first group can hide the gap, but the second is in the gap.
        ([(178.5, 0, 179, 1), (-179, 0, -178.5, 1)] + [(10, 0, 20, 1)] * 2, [178, 0, -178, 1], 1),
    ],
)
def test_a_bbox_across_the_antimeridian(
    tmp_path: Path, rows: list[_Row], stated: list[float], count: int
) -> None:
    points = [(float(row[0]), float(row[1])) for row in rows]
    boxes = [(float(a), float(b), float(c), float(d)) for a, b, c, d in rows]
    root = parquet_item(tmp_path, points=points, bboxes=boxes, geo_column={"bbox": stated})
    assert len(_findings(root)) == count


@pytest.mark.parametrize(
    "stated", [None, [], ["a", 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1], [4, 50, 0, 6, 52, 9], 10**400]
)
def test_a_bbox_that_cannot_be_compared_gives_no_finding(tmp_path: Path, stated: Any) -> None:
    root = parquet_item(tmp_path, geo_column={"bbox": stated})
    assert _findings(root) == []


@pytest.mark.parametrize("stated", [None, _WRONG])
def test_empty_rows_with_infinite_boxes_are_left_out(
    tmp_path: Path, stated: list[float] | None
) -> None:
    points = assets.ordered_points()
    boxes = [(x, y, x, y) for x, y in points[:4]] + [(_INF, _INF, -_INF, -_INF)] * 2
    right = [*points[0], *points[3]]
    root = parquet_item(tmp_path, points=points, bboxes=boxes, geo_column={"bbox": stated or right})
    path = root / "roads" / "part" / "data.parquet"
    table = pq.read_table(path)
    empty = pa.array([*table.column("geometry").to_pylist()[:4], None, None], pa.binary())
    table = table.set_column(table.schema.get_field_index("geometry"), "geometry", empty)
    pq.write_table(table, path, row_group_size=2)
    assert [finding.expected for finding in _findings(root)] == ([right] if stated else [])


def test_a_box_with_one_infinite_side_gives_no_extent(tmp_path: Path) -> None:
    points = assets.ordered_points()
    boxes = [(x, y, _INF if x == points[0][0] else x, y) for x, y in points]
    assert _findings(parquet_item(tmp_path, bboxes=boxes, geo_column={"bbox": _WRONG})) == []


@pytest.mark.parametrize(("low", "high", "epsg"), [("ymin", "ymax", 4326), ("xmin", "xmax", 28992)])
def test_a_covering_with_swapped_sides_gives_no_extent(
    tmp_path: Path, low: str, high: str, epsg: int
) -> None:
    box = [4.0, 50.0, 6.0, 52.0] if epsg == 4326 else [136000.0, 455000.0, 139000.0, 458000.0]
    boxes = [(box[0], box[1], box[2], box[3])] * 6
    root = parquet_item(tmp_path, bboxes=boxes, epsg=epsg, geo_column={"bbox": box})
    swapped = {low: ["bbox", high], high: ["bbox", low]}
    assets.edit_geo(
        root / "roads" / "part" / "data.parquet",
        lambda geo: geo["columns"]["geometry"]["covering"]["bbox"].update(swapped),
    )
    assert _findings(root) == []


@pytest.mark.parametrize("factor", [0, -1])
@pytest.mark.parametrize("epsg", [32631, 4326])
def test_a_crs_with_an_impossible_unit_does_not_stop_the_data_pass(
    tmp_path: Path, epsg: int, factor: float
) -> None:
    """The CRS is unknown, and the other files still get their checks."""
    crs = CRS.from_epsg(epsg).to_json_dict()
    del crs["id"]
    kind = "AngularUnit" if epsg == 4326 else "LinearUnit"
    for axis in crs["coordinate_system"]["axis"]:
        axis["unit"] = {"type": kind, "name": "bad", "conversion_factor": factor}
    root = parquet_item(tmp_path, geo_column={"crs": crs, "bbox": _WRONG})
    (finding,) = _findings(root, DAT_CONSISTENCY)
    assert finding.severity is Severity.INFO
    assert "unit" in finding.message
    assert _findings(root) == findings_for(validate(root), DAT_UNAVAILABLE) == []


def test_a_bbox_in_degrees_on_a_projected_file(tmp_path: Path) -> None:
    points = [(136000.0 + i, 455000.0 + i) for i in range(6)]
    root = parquet_item(tmp_path, points=points, epsg=28992, geo_column={"bbox": assets.BBOX})
    assert len(_findings(root)) == 1


def test_a_nan_bbox_keeps_the_report_valid_json(tmp_path: Path) -> None:
    root = parquet_item(tmp_path, geo_column={"bbox": [float("nan")] * 4})
    (finding,) = _findings(root)
    assert finding.actual is None
    json.dumps([finding.expected, finding.actual], allow_nan=False)


@pytest.mark.parametrize(("shift", "count"), [(0.0105, 0), (0.0115, 1)])
def test_a_geographic_crs_in_grads_has_the_same_tolerance(
    tmp_path: Path, shift: float, count: int
) -> None:
    """EPSG:4807 counts 400 grads in a turn, so 0.01 degrees are 0.0111 grads."""
    points = [(2.0 + i, 50.0 + i) for i in range(6)]
    root = parquet_item(
        tmp_path, points=points, epsg=4807, geo_column={"bbox": [2.0, 50.0, 7.0, 55.0 + shift]}
    )
    assert len(_findings(root)) == count


def test_malformed_column_metadata_states_no_crs(tmp_path: Path) -> None:
    root = parquet_item(tmp_path, {"proj:epsg": 28992})
    path = root / "roads" / "part" / "data.parquet"
    assets.edit_geo(path, lambda geo: geo["columns"].update(geometry=None))
    (finding,) = _findings(root, DAT_CONSISTENCY)
    assert "spatial metadata could not be read" in finding.message
    assert _findings(root) == []


def test_native_statistics_replace_a_covering_without_statistics(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    assets.write_native_geo_key(root / "roads" / "part" / "data.parquet", bbox=_WRONG)
    (finding,) = _findings(root)
    assert finding.expected == pytest.approx(assets.BBOX)


def test_a_second_geometry_without_statistics_does_not_hide_the_first(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    path = root / "roads" / "part" / "data.parquet"
    assets.write_native_geo_key(path, bbox=_WRONG, bare="label")
    assert len(_findings(root, DAT_ROWGROUP_STATS)) == 1
    (finding,) = _findings(root)
    assert finding.expected == pytest.approx(assets.BBOX)


def test_a_crossing_row_group_is_not_left_out_of_the_bbox(tmp_path: Path) -> None:
    """The plain min/max union of these groups is the box of the second one."""
    rows = [(179.0, 0.0, -179.0, 1.0), (10.0, 0.0, 20.0, 1.0)]
    root = parquet_item(
        tmp_path,
        points=[(179.0, 0.0), (10.0, 0.0)],
        bboxes=rows,
        row_group_size=1,
        geo_column={"bbox": [10.0, 0.0, 20.0, 1.0]},
    )
    (finding,) = _findings(root)
    assert finding.expected == pytest.approx([10.0, 0.0, -179.0, 1.0])


def test_grads_across_the_antimeridian_are_not_compared(tmp_path: Path) -> None:
    root = parquet_item(
        tmp_path,
        points=[(195.0, 50.0)] * 2,
        bboxes=[(195.0, 50.0, -195.0, 51.0)] * 2,
        epsg=4807,
        geo_column={"bbox": [10.0, 50.0, 20.0, 51.0]},
    )
    assert _findings(root) == []


@pytest.mark.parametrize("convert", [str, lambda value: str(value).encode()])
def test_a_covering_of_decimal_text_is_not_compared(
    tmp_path: Path, convert: Callable[[float], object]
) -> None:
    """Text statistics put "10" before "9", so they give no extent."""
    points = [(4.0, 9.0), (4.0, 10.0)]
    root = parquet_item(tmp_path, points=points, geo_column={"bbox": [4.0, 9.0, 4.0, 10.0]})
    assets.convert_covering(root / "roads" / "part" / "data.parquet", convert)
    report = validate(root)
    assert findings_for(report, DAT_UNAVAILABLE) == findings_for(report, DAT_GEO_BBOX) == []


@pytest.mark.parametrize(
    "convert", ["x{}".format, lambda value: date(2024, 1, int(value % 28) + 1)]
)
def test_a_covering_without_numbers_does_not_stop_the_data_pass(
    tmp_path: Path, convert: Callable[[float], object]
) -> None:
    root = parquet_item(tmp_path)
    assets.convert_covering(root / "roads" / "part" / "data.parquet", convert)
    assert len(_findings(root, DAT_ROWGROUP_STATS)) == 1
    assert _findings(root) == _findings(root, DAT_UNAVAILABLE) == []


@pytest.mark.parametrize("stated", [[-180.0, 0.0, 180.0, 1.0], [10.0, 0.0, -179.0, 1.0]])
def test_an_empty_row_can_hide_a_crossing_row_of_its_group(
    tmp_path: Path, stated: list[float]
) -> None:
    rows = [(179.0, 0.0, -179.0, 1.0), (10.0, 0.0, 20.0, 1.0), (_INF, _INF, -_INF, -_INF)]
    root = parquet_item(
        tmp_path,
        points=[(179.0, 0.0), (10.0, 0.0), (10.0, 0.0)],
        bboxes=rows,
        row_group_size=3,
        geo_column={"bbox": stated},
    )
    assert _findings(root) == []
