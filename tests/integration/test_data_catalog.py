"""End-to-end data pass over a catalog with real, conformant GeoParquet and COG bytes.

Each test mutates one metadata field; byte-structure rules live in ``test_data_storage``.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest

from rashid_core import ValidationOptions

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")
pytest.importorskip("rio_cogeo")

from rashid_core import validate
from rashid_core.catalog import CatalogGraph
from rashid_core.data import validate_data
from rashid_core.ids import DAT_CHECKSUM, DAT_CONSISTENCY, DAT_FORMAT, DAT_ORDERING, DAT_SIZE
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, mutate_json, table_columns, thumbnail_asset
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration

_PARQUET_TYPE = "application/vnd.apache.parquet"
_COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"


# The columns write_geoparquet writes, documented on the collection (PORTO-FMT-046) and in the
# properties of an item with a GeoParquet asset (PORTO-FMT-047).
_TABLE_COLUMNS = [
    {"name": "geometry", "type": "byte_array", "description": "WKB point"},
    {"name": "value", "type": "int64", "description": "a per-row value"},
]


def _asset(href: str, media_type: str) -> dict[str, Any]:
    return {"href": href, "type": media_type, "roles": ["data"]}


def _patch_checksum(item_json: Path, asset_path: Path, key: str = "data") -> None:
    payload = asset_path.read_bytes()
    mutate_json(
        item_json,
        lambda d: d["assets"][key].update(
            {"file:size": len(payload), "file:checksum": assets.multihash(payload)}
        ),
    )


def _build(root: Path) -> Path:
    cat = CatalogBuilder(root)
    # Two collection assets share one root proj:epsg, which PTL-DAT-005 must report once,
    # not once per inheritor.
    col = cat.collection(
        "layers",
        assets={
            "data": _asset("./layers.parquet", _PARQUET_TYPE),
            "extra": _asset("./extra.parquet", _PARQUET_TYPE),
            "thumbnail": thumbnail_asset(),
        },
        **table_columns(_TABLE_COLUMNS),
    )
    col.item(
        "points",
        assets={"data": _asset("./points.parquet", _PARQUET_TYPE)},
        properties={
            "datetime": "2024-01-01T00:00:00Z",
            "table:columns": _TABLE_COLUMNS,
        },
    )
    col.item("raster", assets={"data": _asset("./cog.tif", _COG_TYPE)})
    cat.write()

    layers = root / "layers"
    assets.write_geoparquet(layers / "layers.parquet")
    assets.write_geoparquet(layers / "extra.parquet")
    assets.write_geoparquet(layers / "points" / "points.parquet")
    assets.write_cog(layers / "raster" / "cog.tif")
    (layers / "thumbnail.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    _patch_checksum(layers / "collection.json", layers / "layers.parquet")
    _patch_checksum(layers / "collection.json", layers / "extra.parquet", key="extra")
    _patch_checksum(layers / "collection.json", layers / "thumbnail.png", key="thumbnail")
    _patch_checksum(layers / "points" / "points.json", layers / "points" / "points.parquet")
    _patch_checksum(layers / "raster" / "raster.json", layers / "raster" / "cog.tif")
    return root


@pytest.fixture(scope="module")
def pristine(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(tmp_path_factory.mktemp("data") / "catalog")


@pytest.fixture
def catalog_root(pristine: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "catalog"
    shutil.copytree(pristine, dst)
    return dst


def _data_findings(root: Path) -> list:
    return validate_data(CatalogGraph.load(root))


def _item(root: Path, name: str) -> Path:
    return root / "layers" / name / f"{name}.json"


def _too_small_to_judge(findings: list) -> list:
    """A clean run's only findings are one PTL-DAT-006 INFO per file (PORTO-FMT-006).

    The pristine GeoParquet fixtures hold fewer than 200 rows, too few to judge.
    """
    ordering = [f for f in findings if f.rule_id == DAT_ORDERING]
    assert all(f.severity is Severity.INFO for f in ordering)
    assert all("too few rows to judge" in f.message for f in ordering)
    return [f for f in findings if f.rule_id != DAT_ORDERING]


def test_pristine_catalog_is_clean(catalog_root: Path) -> None:
    findings = _data_findings(catalog_root)
    assert _too_small_to_judge(findings) == [], [f"{f.rule_id} {f.message}" for f in findings]
    assert len(findings) == 3  # layers.parquet, extra.parquet, points.parquet


def test_pristine_passes_full_validate(catalog_root: Path) -> None:
    report = validate(catalog_root, options=ValidationOptions(data=True))
    assert report.passed
    assert (
        _too_small_to_judge([f for f in report.findings if f.rule_id.startswith("PTL-DAT")]) == []
    )


def test_wrong_checksum_flags_dat_001(catalog_root: Path) -> None:
    empty = "1220" + hashlib.sha256(b"").hexdigest()
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d["assets"]["data"].__setitem__("file:checksum", empty),
    )
    assert DAT_CHECKSUM in [f.rule_id for f in _data_findings(catalog_root)]


def test_wrong_size_flags_dat_002(catalog_root: Path) -> None:
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d["assets"]["data"].__setitem__("file:size", 7),
    )
    (finding,) = [f for f in _data_findings(catalog_root) if f.rule_id == DAT_SIZE]
    # expected carries the true byte count, actual the declared value: enough
    # for a caller to repair the metadata without re-reading the asset.
    assert finding.actual == 7
    assert isinstance(finding.expected, int)
    assert finding.expected != 7


def test_wrong_media_type_flags_dat_003(catalog_root: Path) -> None:
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d["assets"]["data"].__setitem__("type", "application/vnd.pmtiles"),
    )
    assert DAT_FORMAT in [f.rule_id for f in _data_findings(catalog_root)]


def test_valid_cog_bytes_with_plain_geotiff_type_flags_ast_006(
    catalog_root: Path,
) -> None:
    mutate_json(
        _item(catalog_root, "raster"),
        lambda d: d["assets"]["data"].__setitem__("type", "image/tiff; application=geotiff"),
    )
    report = validate(catalog_root, options=ValidationOptions(data=True))
    findings = [f for f in report.findings if f.rule_id == "PTL-AST-006"]
    assert len(findings) == 1
    assert findings[0].path == "layers/raster/raster.json"
    assert not any(f.rule_id in {DAT_FORMAT, "PTL-DAT-004"} for f in report.findings)


def test_bbox_disagreement_flags_dat_005(catalog_root: Path) -> None:
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d.__setitem__("bbox", [10.0, 60.0, 12.0, 62.0]),
    )
    dat005 = [f for f in _data_findings(catalog_root) if f.rule_id == DAT_CONSISTENCY]
    assert dat005
    assert dat005[0].severity.value == "warning"


def test_proj_epsg_disagreement_flags_dat_005(catalog_root: Path) -> None:
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d["assets"]["data"].__setitem__("proj:epsg", 3857),
    )
    (finding,) = [f for f in _data_findings(catalog_root) if f.rule_id == DAT_CONSISTENCY]
    # The asset declares the value itself, so the asset is what disagrees with
    # its own bytes and the finding stays on the asset.
    assert finding.json_pointer == "/assets/data"
    assert finding.message.startswith("asset 'data' declares proj:epsg 3857")


def _collection(root: Path) -> Path:
    return root / "layers" / "collection.json"


def test_collection_root_proj_epsg_is_reported_once_at_the_declaration(
    catalog_root: Path,
) -> None:
    mutate_json(_collection(catalog_root), lambda d: d.__setitem__("proj:epsg", 3857))
    findings = [f for f in _data_findings(catalog_root) if f.rule_id == DAT_CONSISTENCY]
    # Both collection assets inherit the one root declaration; one field is one
    # finding, and it points at the field a reader has to edit.
    (finding,) = findings
    assert finding.path == "layers/collection.json"
    assert finding.json_pointer == "/proj:epsg"
    assert finding.message == (
        "collection 'layers' declares proj:epsg 3857 at its root, which its assets "
        "inherit, but the asset data is EPSG:4326"
    )
    # The bytes settle the disagreement, so a rewriter has both values it needs.
    assert finding.expected == 4326
    assert finding.actual == 3857


def test_collection_root_proj_epsg_agreeing_with_the_data_is_clean(catalog_root: Path) -> None:
    mutate_json(_collection(catalog_root), lambda d: d.__setitem__("proj:epsg", 4326))
    findings = _data_findings(catalog_root)
    assert _too_small_to_judge(findings) == [], [f"{f.rule_id} {f.message}" for f in findings]


def test_item_properties_proj_epsg_points_at_the_properties(catalog_root: Path) -> None:
    mutate_json(
        _item(catalog_root, "points"),
        lambda d: d["properties"].__setitem__("proj:epsg", 3857),
    )
    (finding,) = [f for f in _data_findings(catalog_root) if f.rule_id == DAT_CONSISTENCY]
    assert finding.json_pointer == "/properties/proj:epsg"
    assert "item 'points' declares proj:epsg 3857 in its properties" in finding.message
