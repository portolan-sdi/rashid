"""GDAL moves the image directory when it adds statistics to a finished COG (PORTO-FMT-029)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("rasterio")

import rasterio
from hypothesis import given
from hypothesis import strategies as st

from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.raster import check_raster
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_COG, DAT_COG_STATS
from rashid_core.model import Severity
from tests.integration import _data_assets as assets


@given(
    size=st.integers(17, 700),
    dtype=st.sampled_from(["uint8", "uint16", "float32"]),
    overviews=st.booleans(),
    at_creation=st.booleans(),
)
def test_statistics_are_valid_only_when_written_at_creation(
    size: int, dtype: str, overviews: bool, at_creation: bool
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.tif"
        assets.write_cog(
            path, size=size, blocksize=256, dtype=dtype, overviews=overviews, stats=at_creation
        )
        if not at_creation:
            with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
                out.update_tags(1, **assets.band_statistics(out.read(1)))
        located = Locator(is_remote=False, source=str(path))
        with AssetFiles(located) as files:
            defects = check_raster("data", {}, located, files)
    found = {defect.rule_id: defect.severity for defect in defects}
    assert DAT_COG_STATS not in found
    assert found.get(DAT_COG) == (None if at_creation else Severity.ERROR)
