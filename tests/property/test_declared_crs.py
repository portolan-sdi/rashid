"""The data pass compares a declared CRS only with a CRS that the file states."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from hypothesis import given
from hypothesis import strategies as st

from rashid_core import validate
from rashid_core._media import PMTILES_MEDIA_TYPE
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Finding
from tests.conftest import CatalogBuilder, findings_for
from tests.integration import _data_assets as assets
from tests.integration.test_declared_crs import write_pmtiles

_CODES = st.sampled_from([4326, 3857, 28992, 32631, 2056])


def _consistency(root: Path) -> list[Finding]:
    return findings_for(validate(root), DAT_CONSISTENCY)


@given(code=_CODES, place=st.sampled_from(["asset", "properties"]))
def test_no_declared_crs_contradicts_a_pmtiles_header(code: int, place: str) -> None:
    claim: dict[str, Any] = {"proj:epsg": code}
    asset = {"href": "./tiles.pmtiles", "type": PMTILES_MEDIA_TYPE, "roles": ["data", "visual"]}
    properties = {"datetime": "2024-01-01T00:00:00Z"}
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets={}).item(
            "tiles",
            assets={"tiles": asset | (claim if place == "asset" else {})},
            properties=properties | (claim if place == "properties" else {}),
        )
        root = catalog.write()
        write_pmtiles(root / "roads" / "tiles" / "tiles.pmtiles", assets.BBOX)
        assert _consistency(root) == []
