"""An empty geometry has no position, whether its covering box is null or NaN."""

from __future__ import annotations

import json
import math
import struct
import tempfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.data.formats import geoparquet
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import Locator
from tests.integration import _data_assets as assets
from tests.property.test_native_empty_geometries import _EMPTY, _REAL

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
        (["4.5"] * 4, None),
        (["west"] * 4, None),
    ],
)
def test_covering_leaves_that_hold_text(
    tmp_path: Path, corners: list[str | None], expected: object
) -> None:
    """GeoParquet requires numbers, so text leaves the row boxes unreadable."""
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


def test_only_a_row_group_without_a_box_is_read(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    points = assets.ordered_points(12)
    assets.write_geoparquet(path, points=points, nan_rows={0, 4, 5})
    found, read = _covering(path)
    assert found is not None
    assert found[1] == [0, 1, 3, 4, 5]
    assert read == [2]


@given(st.sets(st.integers(0, 11), max_size=11))
def test_real_boxes_without_statistics_still_fail(empty: set[int]) -> None:
    """Every row group here lacks statistics, and at least one of them holds a real box."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        assets.write_geoparquet(path, points=assets.ordered_points(12), nan_rows=empty)
        pq.write_table(pq.read_table(path), path, row_group_size=2, write_statistics=False)
        assert _covering(path)[0] is None
        assert ("PTL-DAT-007", "error") in _findings(path)


def _write_covering(path: Path, geometry: Any, corners: Sequence[float | None]) -> None:
    """A file with these geometries, whose covering has one value for the four corners of a row."""
    assets.write_geoparquet(path, points=assets.ordered_points(len(corners)))
    table = pq.read_table(path)
    leaves = [pa.array(corners, pa.float64())] * 4
    bbox = pa.StructArray.from_arrays(leaves, names=["xmin", "ymin", "xmax", "ymax"])
    for name, column in {"geometry": geometry, "bbox": bbox}.items():
        table = table.set_column(table.schema.get_field_index(name), name, column)
    pq.write_table(table, path, row_group_size=100)


@pytest.mark.parametrize("geometry", [*_EMPTY, _REAL])
@pytest.mark.parametrize("corner", [None, math.nan])
@pytest.mark.parametrize("boxed_rows", [0, 100])
def test_a_covering_without_a_box_is_right_only_over_empty_geometries(
    tmp_path: Path, geometry: bytes | None, corner: float | None, boxed_rows: int
) -> None:
    path = tmp_path / "a.parquet"
    rows = pa.array([_REAL] * boxed_rows + [geometry] * 300, pa.binary())
    _write_covering(path, rows, [4.5] * boxed_rows + [corner] * 300)
    errors = [f for f in _findings(path) if f == ("PTL-DAT-007", "error")]
    assert len(errors) == (geometry == _REAL)
    if not errors and not boxed_rows:
        assert _findings(path) == []


_XY = [("x", pa.float64()), ("y", pa.float64())]
_POINTS = pa.struct(_XY)
_LINES = pa.list_(pa.list_(pa.float64(), 2))


@pytest.mark.parametrize(
    ("dtype", "value", "empty"),
    [
        (_POINTS, None, True),
        (_POINTS, {"x": math.nan, "y": math.nan}, True),
        (_POINTS, {"x": 4.5, "y": 50.5}, False),
        (_LINES, None, True),
        (_LINES, [], True),
        (_LINES, [[4.5, 50.5], [5.0, 51.0]], False),
        (pa.string(), "NaN", False),
        (pa.float64(), math.nan, False),
        (pa.struct([("value", pa.float64())]), {"value": math.nan}, False),
        (pa.list_(pa.float64()), [math.nan], False),
        (pa.list_(pa.list_(pa.float64())), [[math.nan, math.nan]], False),
        (pa.list_(pa.null()), [None], False),
        (pa.list_(pa.float64(), 2), [math.nan, math.nan], True),
        (pa.list_(pa.float64(), 1), [math.nan], False),
        (pa.binary(), b"010300000000000000", False),
        (pa.binary_view(), b"010300000000000000", False),
        (pa.binary_view(), _EMPTY[1], True),
        (pa.binary_view(), _REAL, False),
    ],
)
def test_the_coordinates_of_a_native_encoding_decide(
    tmp_path: Path, dtype: Any, value: object, empty: bool
) -> None:
    path = tmp_path / "a.parquet"
    _write_covering(path, pa.array([None, value], dtype), [None, None])
    assert (("PTL-DAT-007", "error") in _findings(path)) is not empty


@pytest.mark.parametrize("geometry", [_EMPTY[1], _REAL])
def test_an_infinite_box_is_no_box(tmp_path: Path, geometry: bytes) -> None:
    """Some writers give an empty geometry a box from infinity to minus infinity."""
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(
        path, points=[(0.0, 0.0)] * 300, bboxes=[(math.inf, math.inf, -math.inf, -math.inf)] * 300
    )
    table = pq.read_table(path)
    column = pa.array([geometry] * 300, pa.binary())
    table = table.set_column(table.schema.get_field_index("geometry"), "geometry", column)
    pq.write_table(table, path, row_group_size=100)
    expected = [("PTL-DAT-007", "error")] if geometry == _REAL else []
    assert [f for f in _findings(path) if f[0] != "PTL-DAT-006"] == expected
    assert geometry == _REAL or _findings(path) == []


@pytest.mark.parametrize(("geometry", "empty"), [(_EMPTY[1], True), (_REAL, False)])
def test_a_dictionary_of_geometries_is_decoded(
    tmp_path: Path, geometry: bytes, empty: bool
) -> None:
    path = tmp_path / "a.parquet"
    values = pa.array([None, geometry], pa.binary()).dictionary_encode()
    _write_covering(path, values, [None, None])
    assert (("PTL-DAT-007", "error") in _findings(path)) is not empty


def test_an_infinite_box_gives_a_row_no_position() -> None:
    assert geoparquet._row_box((math.inf, math.inf, -math.inf, -math.inf)) is None
    assert geoparquet._row_box((0, 0, math.inf, 0)) == (0, 0, math.inf, 0)


def test_one_row_group_without_statistics_makes_a_covering_unusable(tmp_path: Path) -> None:
    """The footer then does not say which row groups a reader can skip."""
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=assets.ordered_points(12), null_rows=set(range(6, 12)))
    pq.write_table(pq.read_table(path), path, row_group_size=6)
    with pq.ParquetFile(path) as parquet:
        geo = json.loads((parquet.schema_arrow.metadata or {})[b"geo"])
        found = geoparquet._covering_bboxes(parquet, geo)
        assert found is not None
        assert found[1] == [0]
        meta = parquet.metadata
        bare = mock.Mock(wraps=meta.row_group(1))
        bare.column = lambda _index: SimpleNamespace(statistics=None)
        groups = mock.Mock(wraps=meta, schema=meta.schema, num_row_groups=2)
        groups.row_group = [meta.row_group(0), bare].__getitem__
        partial = mock.Mock(wraps=parquet, metadata=groups, schema_arrow=parquet.schema_arrow)
        assert geoparquet._covering_bboxes(partial, geo) is None


def _native(values: list[bytes]) -> Any:
    return pa.ExtensionArray.from_storage(
        assets._wkb_geometry_type(), pa.array(values, pa.binary())
    )


@pytest.mark.parametrize("first", [None, _REAL])
def test_a_second_geometry_column_without_statistics_beside_a_covering_gets_a_warning(
    tmp_path: Path, first: bytes | None
) -> None:
    path = tmp_path / "a.parquet"
    _write_covering(path, pa.array([first] * 3, pa.binary()), [None if first is None else 4.5] * 3)
    assert ("PTL-DAT-007", "error") not in _findings(path)
    other = _native([_REAL] * 3)
    own = pa.array([dict.fromkeys(("xmin", "ymin", "xmax", "ymax"), 4.5)] * 3)
    table = pq.read_table(path).append_column("other", other).append_column("box", own)
    leaves = ["bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax"]
    for statistics, count in ((leaves, 1), (True, 0)):
        pq.write_table(table, path, write_statistics=statistics)
        assert ("PTL-DAT-007", "error") not in _findings(path)
        assert _findings(path).count(("PTL-DAT-007", "warning")) == count
    named = {corner: ["box", corner] for corner in ("xmin", "ymin", "xmax", "ymax")}
    entry = {"encoding": "WKB", "geometry_types": [], "covering": {"bbox": named}}
    assets.edit_geo(path, lambda geo: geo["columns"].update(other=entry))
    table = pq.read_table(path)
    for statistics, count in ((leaves, 1), ([*leaves, *(f"box.{c}" for c in named)], 0)):
        pq.write_table(table, path, write_statistics=statistics)
        assert _findings(path).count(("PTL-DAT-007", "warning")) == count


def test_a_nested_native_column_is_found_by_its_path(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    _write_covering(path, pa.array([_REAL] * 3, pa.binary()), [4.5] * 3)
    native = _native([_REAL] * 3)
    leaves = [f"bbox.{corner}" for corner in ("xmin", "ymin", "xmax", "ymax")]
    original = pq.read_table(path)
    for name in ("footprint", "geometry"):
        details = pa.StructArray.from_arrays([native], names=[name])
        table = original.append_column("details", details)
        for statistics, count in ((True, 0), (leaves, 1)):
            pq.write_table(table, path, write_statistics=statistics)
            assert _findings(path).count(("PTL-DAT-007", "warning")) == count


def test_a_second_geometry_column_without_statistics_is_an_error_without_a_covering(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.parquet"
    table = pa.table({"geometry": _native([_REAL] * 3), "other": _native([_REAL] * 3)})
    pq.write_table(table, path, write_statistics=["geometry"])
    assert ("PTL-DAT-007", "error") in _findings(path)


@pytest.mark.parametrize("value", [None, _EMPTY[1], _REAL])
def test_a_nested_native_column_can_hold_only_empty_geometries(
    tmp_path: Path, value: bytes | None
) -> None:
    path = tmp_path / "a.parquet"
    native = pa.array([value] * 3, pa.binary())
    nested = pa.StructArray.from_arrays([native], names=["footprint"])
    pq.write_table(pa.table({"details": pa.StructArray.from_arrays([nested], names=["a"])}), path)
    with pq.ParquetFile(path) as parquet:
        found = geoparquet._holds_no_geometry(parquet, 0, "details.a.footprint")
    assert found is (value != _REAL)


def test_a_second_column_keeps_its_covering_when_the_key_names_no_column(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    _write_covering(path, pa.array([_REAL] * 3, pa.binary()), [4.5] * 3)
    native = _native([_REAL] * 3)
    table = pq.read_table(path).append_column("first", native).append_column("other", native)
    table = table.drop_columns(["geometry"]).rename_columns({"first": "geometry"})
    table = table.replace_schema_metadata(pq.read_schema(path).metadata)
    pq.write_table(table, path)
    statistics = [f"bbox.{corner}" for corner in ("xmin", "ymin", "xmax", "ymax")]

    def edit(geo: dict[str, Any]) -> None:
        geo["columns"]["other"] = geo["columns"]["geometry"]
        geo["primary_column"] = "absent"

    assets.edit_geo(path, edit)
    pq.write_table(pq.read_table(path), path, write_statistics=[*statistics, "geometry"])
    assert "PTL-DAT-007" not in {rule for rule, _ in _findings(path)}


@pytest.mark.parametrize("corner", [None, 4.5])
def test_native_statistics_come_before_an_entry_that_is_not_the_primary_one(
    tmp_path: Path, corner: float | None
) -> None:
    """Its covering would hide the unordered rows, and its null CRS would skip the extent."""
    path = tmp_path / "a.parquet"
    points = [struct.pack("<BIdd", 1, 1, x, y) for x, y in assets.interleaved_points(400)]
    _write_covering(path, pa.array(points, pa.binary()), [corner] * 400)

    def edit(geo: dict[str, Any]) -> None:
        geo["columns"]["geometry"]["crs"] = None
        geo["primary_column"] = "absent"

    assets.edit_geo(path, edit)
    table = pq.read_table(path)
    column = table.schema.get_field_index("geometry")
    pq.write_table(table.set_column(column, "geometry", _native(points)), path)
    found = _findings(path)
    assert ("PTL-DAT-006", "warning") in found
    assert {rule for rule, _ in found} <= {"PTL-DAT-006", "PTL-DAT-007", "PTL-DAT-012"}


def test_a_covering_that_is_not_of_the_primary_entry_gives_no_extent(tmp_path: Path) -> None:
    """Its statistics can hide a row that crosses the antimeridian."""
    path = tmp_path / "a.parquet"
    points = [struct.pack("<BIdd", 1, 1, x, 0.5) for x in (179.5, 15.0)]
    boxes = [(179.0, 0.0, -179.0, 1.0), (10.0, 0.0, 20.0, 1.0)]
    assets.write_geoparquet(path, points=[(179.5, 0.5), (15.0, 0.5)], bboxes=boxes)
    assets.edit_geo(path, lambda geo: geo.update(primary_column="absent"))
    table = pq.read_table(path)
    column = table.schema.get_field_index("geometry")
    leaves = [f"bbox.{corner}" for corner in ("xmin", "ymin", "xmax", "ymax")]
    table = table.set_column(column, "geometry", _native(points))
    pq.write_table(table, path, write_statistics=leaves)
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        found = geoparquet.check_geoparquet("data", files)
        spatial = geoparquet.geo_from_parquet(files)
    assert "PTL-DAT-007" not in {d.rule_id for d in found if d.severity.value == "error"}
    assert spatial is None or spatial.bbox is None


def test_the_rows_of_a_nested_native_column_are_read(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    points = [struct.pack("<BIdd", 1, 1, x, y) for x, y in assets.interleaved_points(400)]
    native = _native(points)
    nested = pa.StructArray.from_arrays([native], names=["footprint"])
    pq.write_table(pa.table({"details": nested}), path, row_group_size=100)
    assert ("PTL-DAT-006", "warning") in _findings(path)


def test_a_nested_native_column_keeps_its_crs() -> None:
    logical = SimpleNamespace(to_json=lambda: '{"Type": "Geometry", "crs": "EPSG:3857"}')
    column = SimpleNamespace(name="geometry", path="details.geometry", logical_type=logical)
    schema = mock.MagicMock(column=lambda _index: column)
    schema.__len__.return_value = 1
    parquet = SimpleNamespace(metadata=SimpleNamespace(schema=schema))
    (name,) = geoparquet._native_geo_columns(parquet)
    assert geoparquet._native_crs(parquet, name) == "EPSG:3857"


def test_a_dotted_column_name_is_not_a_nested_field(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    nested = pa.StructArray.from_arrays([pa.array([None, None], pa.binary())], names=["b"])
    pq.write_table(pa.table({"a": nested, "a.b": pa.array([_REAL] * 2, pa.binary())}), path)
    with pq.ParquetFile(path) as parquet:
        assert geoparquet._holds_no_geometry(parquet, 0, "a.b") is False


def test_an_empty_covering_without_statistics_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=assets.ordered_points(12), null_rows=set(range(12)))
    pq.write_table(pq.read_table(path), path, write_statistics=False)
    assert ("PTL-DAT-007", "error") in _findings(path)
