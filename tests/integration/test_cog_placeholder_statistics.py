"""Embedded COG statistics that hold the start values of an exporter (PTL-DAT-009)."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("rasterio")

from hypothesis import given
from hypothesis import strategies as st

from rashid_core import validate
from rashid_core._media import COG_MEDIA_TYPE
from rashid_core.ids import DAT_COG_STATS
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def _findings(root: Path, tags: dict[str, str]) -> list[Finding]:
    catalog = CatalogBuilder(root)
    asset = {"href": "./d.tif", "type": COG_MEDIA_TYPE, "roles": ["data"]}
    catalog.collection("roads", assets={}).item("part", assets={"data": asset})
    catalog.write()
    assets.write_cog(root / "roads" / "part" / "d.tif", size=256, tags=tags)
    return findings_for(validate(root), DAT_COG_STATS)


@pytest.mark.parametrize(
    "tags",
    [
        {"STATISTICS_MINIMUM": "1.7976931348623157e+308"},
        {"STATISTICS_MAXIMUM": "-1.797693134862316e+308"},
        {"STATISTICS_MINIMUM": "1.7976931348623157e+308", "STATISTICS_MAXIMUM": "unknown"},
    ],
)
def test_start_values_are_not_statistics(tmp_path: Path, tags: dict[str, str]) -> None:
    (finding,) = _findings(tmp_path, tags)
    assert finding.severity is Severity.ERROR
    assert "band(s) [1] embed placeholder statistics" in finding.message


def test_a_value_that_is_no_number_is_left_alone(tmp_path: Path) -> None:
    assert _findings(tmp_path, {"STATISTICS_MINIMUM": "low"}) == []


def test_the_opposite_extremes_can_be_counted_nodata(tmp_path: Path) -> None:
    low, high = "-1.7976931348623157e+308", "1.7976931348623157e+308"
    assert _findings(tmp_path, {"STATISTICS_MINIMUM": low, "STATISTICS_MAXIMUM": high}) == []


@given(low=st.floats(-3.5e38, 3.5e38), high=st.floats(-3.5e38, 3.5e38))
def test_finite_pixel_values_are_never_placeholders(low: float, high: float) -> None:
    tags = {"STATISTICS_MINIMUM": repr(low), "STATISTICS_MAXIMUM": repr(high)}
    with TemporaryDirectory() as tmp:
        found = _findings(Path(tmp), tags)
    assert not any("placeholder" in finding.message for finding in found)
