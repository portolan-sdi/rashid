"""The CRS that metadata declares, compared with the CRS of the file (PTL-DAT-005)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from pyproj import CRS

from rashid_core import validate
from rashid_core._media import COG_MEDIA_TYPE, PARQUET_MEDIA_TYPE, PMTILES_MEDIA_TYPE
from rashid_core.ids import DAT_CONSISTENCY, DAT_UNAVAILABLE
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


# --- the projection fields of STAC Projection v2 ----------------------------------


def declared_as(field: str, code: int) -> Any:
    """``code`` as the value of one projection field."""
    return {
        "proj:epsg": lambda: code,
        "proj:code": lambda: f"EPSG:{code}",
        "proj:wkt2": lambda: CRS.from_epsg(code).to_wkt(),
        "proj:projjson": lambda: CRS.from_epsg(code).to_json_dict(),
    }[field]()


def _set(root: Path, place: str, **fields: Any) -> None:
    """Write projection ``fields`` on the asset of the item, or in its properties."""

    def update(data: dict[str, Any]) -> None:
        (data["assets"]["data"] if place == "asset" else data["properties"]).update(fields)

    mutate_json(root / "roads" / "part" / "part.json", update)


@pytest.mark.parametrize("field", ["proj:code", "proj:wkt2", "proj:projjson"])
@pytest.mark.parametrize(
    ("place", "pointer"), [("asset", "/assets/data"), ("properties", "/properties/{field}")]
)
def test_a_projection_v2_field_is_compared_with_the_file(
    tmp_path: Path, field: str, place: str, pointer: str
) -> None:
    root = parquet_item(tmp_path)
    _set(root, place, **{field: declared_as(field, 3857)})
    (finding,) = _consistency(root)
    assert finding.json_pointer == pointer.format(field=field)
    assert f"declares {field} EPSG:3857" in finding.message
    codes = ("EPSG:4326", "EPSG:3857") if field == "proj:code" else (None, None)
    assert (finding.expected, finding.actual) == codes


@pytest.mark.parametrize(
    "fields",
    [
        {"proj:code": None},
        {"proj:code": None, "proj:projjson": CRS.from_epsg(4326).to_json_dict()},
        {"proj:code": "IAU_2015:49900"},
        {"proj:code": "not a code"},
        {"proj:wkt2": "GEOGCRS[broken"},
        {"proj:projjson": {"type": "GeographicCRS"}},
        {"proj:code": 3857},
        {"proj:code": "3857"},
        {"proj:wkt2": "EPSG:3857"},
        {"proj:projjson": {"type": "crs", "proj": "utm", "zone": 31, "datum": "WGS84"}},
        {"proj:epsg": True},
    ],
)
def test_a_field_without_an_epsg_code_hides_the_inherited_one(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    """The asset states its own CRS, so the one in the properties does not apply to it."""
    root = parquet_item(tmp_path, {"proj:code": "EPSG:3857"})
    _set(root, "asset", **fields)
    assert _consistency(root) == []


def test_an_integral_float_is_an_epsg_code(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    _set(root, "asset", **{"proj:epsg": 3857.0})
    (finding,) = _consistency(root)
    assert (finding.expected, finding.actual) == (4326, 3857)


def test_two_fields_that_disagree_report_the_wrong_one(tmp_path: Path) -> None:
    root = parquet_item(tmp_path)
    _set(root, "asset", **{"proj:epsg": 4326, "proj:code": "EPSG:3857"})
    (finding,) = _consistency(root)
    assert "declares proj:code EPSG:3857" in finding.message


@pytest.mark.parametrize(("code", "count"), [(7415, 0), (28992, 0), (3857, 1)])
def test_a_compound_crs_matches_its_horizontal_part(tmp_path: Path, code: int, count: int) -> None:
    """EPSG:7415 is EPSG:28992 with a height, so either code describes the file."""
    root = parquet_item(
        tmp_path, points=_METRES, epsg=7415, geo_column={"bbox": [136000.0, 455000.0] * 2}
    )
    _set(root, "asset", **{"proj:code": f"EPSG:{code}"})
    found = [finding for finding in _consistency(root) if "proj:code" in finding.message]
    assert len(found) == count


@pytest.mark.parametrize("field", ["proj:epsg", "proj:code"])
@pytest.mark.parametrize("roles", [["visual", "overview"], ["visual", "overview", "data"]])
def test_an_overview_does_not_inherit_the_crs_of_the_data(
    tmp_path: Path, field: str, roles: list[str]
) -> None:
    catalog = CatalogBuilder(tmp_path)
    overview = {"href": "./o.tif", "type": COG_MEDIA_TYPE, "roles": roles}
    catalog.collection("roads", assets={"overview": overview}, **{field: declared_as(field, 28992)})
    catalog.write()
    assets.write_cog(tmp_path / "roads" / "o.tif", size=256, count=3)
    assert _consistency(tmp_path) == []


@pytest.mark.parametrize(("role", "count"), [("data", 1), ("metadata", 0), ("archive", 0)])
def test_only_data_assets_inherit_the_declared_crs(tmp_path: Path, role: str, count: int) -> None:
    root = parquet_item(tmp_path, {"proj:code": "EPSG:28992"})
    _set(root, "asset", roles=[role])
    assert len(_consistency(root)) == count


def test_an_item_mirror_does_not_inherit_the_crs_of_the_data(tmp_path: Path) -> None:
    """Its geometry is in OGC:CRS84, whatever the CRS of the data is."""
    catalog = CatalogBuilder(tmp_path)
    mirror = {"href": "./items.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    catalog.collection("roads", assets={"items": mirror}, **{"proj:code": "EPSG:28992"})
    catalog.write()
    assets.write_item_mirror(tmp_path / "roads" / "items.parquet", ["a", "b"])
    assert _consistency(tmp_path) == []
    mutate_json(
        tmp_path / "roads" / "collection.json",
        lambda data: data["assets"]["items"].update({"proj:code": "EPSG:28992"}),
    )
    (finding,) = _consistency(tmp_path)
    assert finding.json_pointer == "/assets/items"


# --- bounds that have no place in WGS84 -------------------------------------------


def test_a_crs_of_another_planet_does_not_stop_the_data_pass(tmp_path: Path) -> None:
    """PROJ refuses a transformation from Mars to Earth."""
    mars = CRS.from_user_input("IAU_2015:49900").to_json_dict()
    report = validate(parquet_item(tmp_path, geo_column={"crs": mars}))
    assert findings_for(report, DAT_CONSISTENCY) == findings_for(report, DAT_UNAVAILABLE) == []


def test_a_raster_without_a_crs_is_not_compared_in_degrees(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    asset = {"href": "./d.tif", "type": COG_MEDIA_TYPE, "roles": ["data"]}
    catalog.collection("roads", assets={}).item("part", assets={"data": asset})
    catalog.write()
    assets.write_cog(tmp_path / "roads" / "part" / "d.tif", size=256, west=136000.0, crs=None)
    assert _consistency(tmp_path) == []
