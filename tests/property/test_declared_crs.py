"""The data pass compares a declared CRS only with a CRS that the file states."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from hypothesis import example, given
from hypothesis import strategies as st
from pyproj import CRS

from rashid_core import ValidationOptions, validate
from rashid_core._media import PMTILES_MEDIA_TYPE
from rashid_core.data.formats.spatial import Geo, wgs84_bounds
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Finding, Severity
from tests.conftest import PORTOLAN_URI, CatalogBuilder, findings_for
from tests.integration import _data_assets as assets
from tests.integration.test_declared_crs import declared_as, parquet_item, write_pmtiles

_CODES = st.sampled_from([4326, 3857, 28992, 32631, 2056])

_FIELDS = st.sampled_from(["proj:epsg", "proj:code", "proj:wkt2", "proj:projjson"])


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


@given(
    corner=st.tuples(st.floats(-1e7, 1e7), st.floats(-1e7, 1e7)),
    code=st.none() | _CODES,
    covering=st.booleans(),
)
def test_an_unknown_crs_never_contradicts_the_metadata(
    corner: tuple[float, float], code: int | None, covering: bool
) -> None:
    """A null crs gives no unit for the coordinates, so one info is all rashid can say."""
    points = [(corner[0] + 10 * i, corner[1] + 10 * i) for i in range(6)]
    claim = {} if code is None else {"proj:epsg": code}
    with TemporaryDirectory() as tmp:
        root = parquet_item(
            Path(tmp), claim, points=points, covering=covering, geo_column={"crs": None}
        )
        assert [finding.severity for finding in _consistency(root)] == [Severity.INFO]


@given(field=_FIELDS, declared=_CODES, actual=_CODES)
def test_each_field_is_right_exactly_when_it_names_the_crs_of_the_file(
    field: str, declared: int, actual: int
) -> None:
    with TemporaryDirectory() as tmp:
        root = parquet_item(Path(tmp), {field: declared_as(field, declared)}, epsg=actual)
        found = [f for f in _consistency(root) if f.json_pointer == f"/properties/{field}"]
        assert len(found) == (declared != actual)


#: The EPSG code of each CRS of a file, or of its horizontal part when it has a height.
_MEANINGS = {
    "EPSG:4326": 4326,
    "EPSG:4979": 4326,
    "EPSG:9518": 4326,
    "EPSG:4269": 4269,
    "EPSG:28992": 28992,
    "EPSG:7415": 28992,
    "ESRI:102100": 3857,
}
_NAMES = {
    "EPSG:4326": 4326,
    "EPSG:4269": 4269,
    "EPSG:3857": 3857,
    "ESRI:102100": 3857,
    "EPSG:28992": 28992,
}


def _named_as(field: str, name: str) -> Any:
    """The CRS ``name`` as the value of one field of Projection v2."""
    crs = CRS.from_user_input(name)
    forms = {"proj:code": name, "proj:wkt2": crs.to_wkt(), "proj:projjson": crs.to_json_dict()}
    return forms[field]


@given(
    actual=st.sampled_from(sorted(_MEANINGS)),
    name=st.sampled_from(sorted(_NAMES)),
    field=st.sampled_from(["proj:code", "proj:wkt2", "proj:projjson"]),
)
@example(actual="EPSG:4326", name="EPSG:3857", field="proj:code")
@example(actual="EPSG:7415", name="EPSG:28992", field="proj:projjson")
@example(actual="ESRI:102100", name="EPSG:3857", field="proj:wkt2")
def test_a_name_is_right_exactly_when_it_means_the_crs_of_the_file(
    actual: str, name: str, field: str
) -> None:
    """One CRS can have several names, such as ESRI:102100 and EPSG:3857."""
    definition = CRS.from_user_input(actual).to_json_dict()
    with TemporaryDirectory() as tmp:
        claim = {field: _named_as(field, name)}
        root = parquet_item(Path(tmp), claim, geo_column={"crs": definition})
        messages = [finding.message for finding in _consistency(root)]
    assert len([text for text in messages if f" declares {field} " in text]) == (
        _NAMES[name] != _MEANINGS[actual]
    )


@given(
    versions=st.sets(st.sampled_from(["v1.0.0", "v1.2.0", "v2.0.0", "v2.1.0", "v10.0.0"])),
    fields=st.sets(_FIELDS),
)
def test_proj_epsg_is_removed_only_for_a_collection_on_v2_or_later(
    versions: set[str], fields: set[str]
) -> None:
    base = "https://stac-extensions.github.io/projection"
    uris = [PORTOLAN_URI, *(f"{base}/{version}/schema.json" for version in sorted(versions))]
    values = {field: declared_as(field, 4326) for field in fields}
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", stac_extensions=uris, **values)
        report = validate(catalog.write(), options=ValidationOptions(extensions=False, data=False))
        found = findings_for(report, "PTL-DAT-029")
    on_v1 = bool(versions & {"v1.0.0", "v1.2.0"})
    assert bool(found) == ("proj:epsg" in fields and bool(versions) and not on_v1)


@given(
    body=st.sampled_from(["IAU_2015:49900", "IAU_2015:30100", "IAU_2015:19900"]),
    west=st.floats(-180, 170),
    south=st.floats(-90, 80),
)
def test_bounds_on_another_body_are_no_wgs84_bounds(body: str, west: float, south: float) -> None:
    crs = CRS.from_user_input(body)
    geo = Geo(bbox=[west, south, west + 10, south + 10], epsg=crs.to_epsg(), crs=crs)
    assert wgs84_bounds(geo) is None


def test_a_bbox_that_proj_cannot_transform_has_no_bounds() -> None:
    """South and north are swapped, in a CRS that turns the pole."""
    rotated = CRS.from_proj4("+proj=ob_tran +o_proj=longlat +o_lon_p=0 +o_lat_p=40 +lon_0=10")
    assert wgs84_bounds(Geo(bbox=[0, 60, 10, -60], epsg=None, crs=rotated)) is None
