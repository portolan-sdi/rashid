"""Deeply nested collections: GEOS recurses for each level, and a full stack ends the process."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import shapely.affinity

from rashid_core.data.formats._wkb import from_wkb
from tests.integration import _data_assets as assets
from tests.integration.test_declared_crs import parquet_item

pytestmark = pytest.mark.integration

_POINT = struct.pack("<BIdd", 1, 1, 5.0, 51.0)
_KINDS = (4, 5, 6, 7, 9, 10, 11, 12)
_LEVELS = {
    **{f"type {kind}": struct.pack("<BII", 1, kind, 1) for kind in _KINDS},
    "z": struct.pack("<BII", 1, 1007, 1),
    "extended z": struct.pack("<BII", 1, 7 | 0x80000000, 1),
    "srid": struct.pack("<BIII", 1, 7 | 0x20000000, 4326, 1),
    "type 4007": struct.pack("<BII", 1, 4007, 1),
    "unused bits": struct.pack("<BII", 1, 7 | 0x10000, 1),
    "big-endian": struct.pack(">BII", 0, 7, 1),
    "other byte order": struct.pack("<BII", 2, 7, 1),
    "mixed": struct.pack("<BII", 1, 4, 1) + struct.pack(">BII", 0, 7, 1),
}


@pytest.mark.parametrize("option", [[], ["--full-scan"]])
def test_a_deep_collection_does_not_end_the_process(tmp_path: Path, option: list[str]) -> None:
    """A crash would end the test run, so the check has its own process."""
    root = parquet_item(tmp_path)
    path = root / "roads" / "part" / "data.parquet"
    points = [struct.pack("<BIdd", 1, 1, 5 + i / 1000, 51.0) for i in range(300)]
    table = pa.table({"geometry": pa.array([*points, _LEVELS["type 6"] * 50_000 + _POINT])})
    table = table.replace_schema_metadata(pq.read_schema(path).metadata)
    pq.write_table(table, path)
    assets.edit_geo(path, lambda geo: geo["columns"]["geometry"].pop("covering", None))
    command = [
        sys.executable,
        "-c",
        "from rashid_core.cli import main; main()",
        "check",
        str(root),
        "--json",
        *option,
    ]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=False)
    assert done.returncode in {0, 1}, done.stderr
    messages = [f["message"] for f in json.loads(done.stdout)["findings"]]
    assert any("row 300 (counted from 0)" in message for message in messages) is bool(option)


@pytest.mark.parametrize("name", list(_LEVELS))
@pytest.mark.parametrize("text", [bytes, lambda value: value.hex().encode()])
def test_only_a_geometry_with_many_levels_is_refused(
    name: str, text: Callable[[bytes], bytes]
) -> None:
    deep = np.array([_POINT, text(_LEVELS[name] * 600 + _POINT), None], dtype=object)
    assert shapely.is_missing(from_wkb(deep, on_invalid="ignore")).tolist() == [False, True, True]
    with pytest.raises(ValueError, match="at most 500 levels"):
        from_wkb(deep, on_invalid="raise")


def test_a_deep_part_behind_other_parts_is_refused() -> None:
    first = shapely.to_wkb(shapely.Point(1, 2).buffer(1), output_dimension=2)
    value = struct.pack("<BII", 1, 7, 2) + first + _LEVELS["type 7"] * 600 + _POINT
    assert from_wkb(np.array([value], dtype=object), on_invalid="ignore")[0] is None


@given(
    shape=st.recursive(
        st.sampled_from([shapely.Point(1, 2), shapely.Point(1, 2, 3), shapely.LineString()]),
        lambda parts: st.lists(parts, max_size=4).map(shapely.GeometryCollection),
    ),
    flavor=st.sampled_from(["iso", "extended"]),
    order=st.sampled_from([0, 1]),
    srid=st.sampled_from([0, 4326]),
)
def test_a_long_valid_geometry_is_decoded(
    shape: shapely.Geometry, flavor: Literal["iso", "extended"], order: int, srid: int
) -> None:
    """The reader of the headers has to agree with GEOS on where each part ends."""
    ring = shapely.Point(0, 0).buffer(1, quad_segs=40)
    hole = shapely.Polygon(ring.exterior, [shapely.Point(0, 0).buffer(0.5).exterior])
    areas = shapely.MultiPolygon([hole, shapely.affinity.translate(ring, 5)])
    line = shapely.segmentize(shapely.LineString([(0, 0, 1), (9, 9, 2)]), 0.1)
    whole = shapely.GeometryCollection([areas, shape, line, shapely.MultiPoint(list(line.coords))])
    whole = shapely.set_srid(whole, srid)
    value = shapely.to_wkb(whole, flavor=flavor, byte_order=order, include_srid=flavor != "iso")
    assert len(value) > 4500
    (found,) = from_wkb(np.array([value], dtype=object), on_invalid="raise")
    assert shapely.equals_exact(found, whole)
