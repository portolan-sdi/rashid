"""The same rows in another permitted storage form get the same findings."""

from __future__ import annotations

import json
import struct
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.ids import DAT_ORDERING, DAT_ROWGROUP_STATS
from tests.integration import _data_assets as assets
from tests.property.test_empty_geometries import _findings

_Verdicts = list[tuple[str, str]]


def _replaced(table: Any, name: str, column: Any) -> Any:
    return table.set_column(table.schema.get_field_index(name), name, column)


def _with_geo(table: Any, edit: Callable[[dict[str, Any]], object]) -> Any:
    geo = json.loads(table.schema.metadata[b"geo"])
    edit(geo)
    return table.replace_schema_metadata({b"geo": json.dumps(geo).encode()})


def _without_covering(table: Any) -> Any:
    table = _with_geo(table, lambda geo: geo["columns"]["geometry"].pop("covering"))
    return table.drop_columns(["bbox"])


def _float32(table: Any) -> Any:
    corners = pa.struct([(side, pa.float32()) for side in ("xmin", "ymin", "xmax", "ymax")])
    return _replaced(table, "bbox", table.column("bbox").cast(corners))


def _geoarrow(table: Any) -> Any:
    """Each point as a struct of x and y, the ``point`` encoding of GeoParquet 1.1."""
    points = [
        None if wkb is None else struct.unpack("<dd", wkb[5:])
        for wkb in table.column("geometry").to_pylist()
    ]
    rows = [None if point is None else dict(zip("xy", point, strict=True)) for point in points]
    column = pa.array(rows, pa.struct([("x", pa.float64()), ("y", pa.float64())]))
    table = _replaced(table, "geometry", column)
    return _with_geo(table, lambda geo: geo["columns"]["geometry"].update(encoding="point"))


def _native(table: Any) -> Any:
    """The GEOMETRY logical type, which makes pyarrow write native statistics."""
    wkb = pa.chunked_array(table.column("geometry")).combine_chunks()
    column = pa.ExtensionArray.from_storage(assets._wkb_geometry_type(), wkb)
    return _replaced(table, "geometry", column)


#: The ways to write one WKB column that leave its Parquet type as it is.
_WKB_FORMS: dict[str, Callable[[Any], Any]] = {
    "plain": lambda table: table,
    "large": lambda table: _replaced(
        table, "geometry", table.column("geometry").cast(pa.large_binary())
    ),
    "view": lambda table: _replaced(
        table, "geometry", table.column("geometry").cast(pa.binary_view())
    ),
    "dictionary": lambda table: _replaced(
        table, "geometry", table.column("geometry").dictionary_encode()
    ),
}


def _table(rows: int, *, ordered: bool, null: set[int], nan: set[int]) -> Any:
    """A table of points with a float64 covering; ``null`` and ``nan`` rows have no position."""
    points = assets.scattered_points(rows)
    points = assets.hilbert_sorted(points) if ordered else points
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        assets.write_geoparquet(
            path,
            points=points,
            null_rows={i for i in null if i < rows},
            nan_rows={i for i in nan - null if i < rows},
        )
        return pq.read_table(path)


def _verdicts(table: Any, group_size: int) -> _Verdicts:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.parquet"
        pq.write_table(table, path, row_group_size=group_size)
        return _findings(path)


# The first row of each row group always has a position.
_EMPTY_ROWS = st.sets(st.integers(0, 399).filter(lambda row: row % 20), max_size=40)


@given(
    rows=st.sampled_from([1, 12, 200, 400]),
    ordered=st.booleans(),
    null=_EMPTY_ROWS,
    nan=_EMPTY_ROWS,
    group_size=st.sampled_from([40, 100, 400]),
)
@example(rows=400, ordered=False, null=set(), nan=set(), group_size=400)
@example(rows=400, ordered=False, null=set(), nan=set(range(1, 400, 40)), group_size=400)
@example(rows=400, ordered=True, null=set(range(81, 120)), nan={201}, group_size=40)
def test_the_storage_form_does_not_change_the_findings(
    rows: int, ordered: bool, null: set[int], nan: set[int], group_size: int
) -> None:
    table = _table(rows, ordered=ordered, null=null, nan=nan)
    expected = _verdicts(table, group_size)
    for name, form in {**_WKB_FORMS, "geoarrow": _geoarrow, "native": _native}.items():
        stored = form(table)
        assert _verdicts(stored, group_size) == expected, name
        assert _verdicts(_float32(stored), group_size) == expected, f"{name} with float32"
    native = _native(_without_covering(table))
    assert _verdicts(native, group_size) == expected, "native statistics instead of a covering"
    bare = native.replace_schema_metadata(None)
    assert _verdicts(bare, group_size) == expected, "no geo key"

    uncovered = _without_covering(table)
    expected = _verdicts(uncovered, group_size)
    assert (DAT_ROWGROUP_STATS, "error") in expected
    for name, form in _WKB_FORMS.items():
        assert _verdicts(form(uncovered), group_size) == expected, f"{name} without a covering"


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("group_size", [60, 400])
def test_a_dictionary_of_wkb_gets_an_ordering_verdict(ordered: bool, group_size: int) -> None:
    """Each row group has a dictionary of its own, and some rows are null."""
    table = _without_covering(_table(400, ordered=ordered, null={3, 90}, nan={200}))
    found = _verdicts(_WKB_FORMS["dictionary"](table), group_size)
    assert [v for v in found if v[0] == DAT_ORDERING] == (
        [] if ordered else [(DAT_ORDERING, "warning")]
    )
