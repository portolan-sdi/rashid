"""The CRS that metadata declares, compared with the CRS of the file (PTL-DAT-005)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from rashid_core import validate
from rashid_core._media import PMTILES_MEDIA_TYPE
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Finding
from tests.conftest import CatalogBuilder, findings_for
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def write_pmtiles(path: Path, bbox: list[float]) -> None:
    """A PMTiles v3 header alone, with its bounds in degrees as the format stores them."""
    header = bytearray(127)
    header[0:8] = b"PMTiles\x03"
    struct.pack_into("<iiii", header, 102, *(int(v * 1e7) for v in bbox))
    path.write_bytes(bytes(header))


def _consistency(root: Path) -> list[Finding]:
    return findings_for(validate(root), DAT_CONSISTENCY)


def _pmtiles_item(root: Path, bbox: list[float], **properties: Any) -> Path:
    """An item whose ``tiles`` asset is a PMTiles file in Web Mercator, as every one is."""
    catalog = CatalogBuilder(root)
    asset = {"href": "./tiles.pmtiles", "type": PMTILES_MEDIA_TYPE, "roles": ["data", "visual"]}
    catalog.collection("roads", assets={}).item(
        "tiles",
        assets={"tiles": {**asset, "proj:epsg": 3857}},
        properties={"datetime": "2024-01-01T00:00:00Z", **properties},
    )
    catalog.write()
    write_pmtiles(root / "roads" / "tiles" / "tiles.pmtiles", bbox)
    return root


def test_pmtiles_in_web_mercator_match_their_declared_crs(tmp_path: Path) -> None:
    """The header gives its bounds in degrees, which says nothing about the CRS of the tiles."""
    assert _consistency(_pmtiles_item(tmp_path, assets.BBOX)) == []


def test_pmtiles_bounds_are_still_compared(tmp_path: Path) -> None:
    (finding,) = _consistency(_pmtiles_item(tmp_path, [10.0, 50.0, 12.0, 52.0]))
    assert "data bbox" in finding.message
