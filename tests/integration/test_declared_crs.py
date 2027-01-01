"""The CRS that metadata declares, compared with the CRS of the file (PTL-DAT-005)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE, PMTILES_MEDIA_TYPE
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json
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


# --- an unknown CRS in the file --------------------------------------------------

#: Corners in metres, which are no longitude or latitude.
_METRES = [(136000.0 + 1000 * i, 455000.0 + 1000 * i) for i in range(6)]


def parquet_item(root: Path, properties: dict[str, Any] | None = None, **settings: Any) -> Path:
    """An item at ``assets.BBOX`` whose ``data`` asset is a GeoParquet file of ``settings``."""
    catalog = CatalogBuilder(root)
    asset = {"href": "./data.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    catalog.collection("roads", assets={}).item(
        "part",
        assets={"data": asset},
        properties={"datetime": "2024-01-01T00:00:00Z", **(properties or {})},
    )
    catalog.write()
    assets.write_geoparquet(root / "roads" / "part" / "data.parquet", **settings)
    return root


def test_a_null_crs_is_unknown_and_nothing_is_compared_with_it(tmp_path: Path) -> None:
    root = parquet_item(
        tmp_path, {"proj:epsg": 28992}, points=_METRES, geo_column={"crs": None, "edges": "planar"}
    )
    (finding,) = _consistency(root)
    assert finding.severity is Severity.INFO
    assert "sets crs to null, so its CRS is unknown" in finding.message


def test_an_absent_crs_is_still_longitude_and_latitude(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    path = root / "roads" / "part" / "data.parquet"
    assets.drop_geo_fields(path, "crs")
    assert _consistency(root) == []
    mutate_json(path.parent / "part.json", lambda data: data.update(bbox=[10.0, 50.0, 12.0, 52.0]))
    (finding,) = _consistency(root)
    assert finding.severity is Severity.WARNING


def test_a_null_crs_in_a_partition_file_is_reported_once(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("roads", assets={}, **{"partition:glob": "parts/*.parquet"})
    catalog.write()
    (tmp_path / "roads" / "parts").mkdir()
    for name in "ab":
        path = tmp_path / "roads" / "parts" / f"{name}.parquet"
        assets.write_geoparquet(path, points=_METRES, geo_column={"crs": None})
    (finding,) = _consistency(tmp_path)
    assert finding.severity is Severity.INFO
    assert finding.message.startswith("2 of 2 partition files")
