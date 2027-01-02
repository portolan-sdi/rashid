from __future__ import annotations

from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core.model import Severity
from rashid_core.rules.viz import _bbox_area
from tests.conftest import (
    CatalogBuilder,
    default_asset,
    findings_for,
    mutate_json,
    table_columns,
    thumbnail_asset,
)
from tests.unit.test_remote import DirFetcher

pytestmark = pytest.mark.unit

_PMTILES_LINK = {
    "rel": "pmtiles",
    "href": "./data.pmtiles",
    "type": "application/vnd.pmtiles",
    "pmtiles:layers": ["data"],
}
_WEB_MAP_LINKS_URI = "https://stac-extensions.github.io/web-map-links/v1.3.0/schema.json"


def _pmtiles_asset() -> dict:
    asset = default_asset()
    asset["href"] = "./data.pmtiles"
    asset["type"] = "application/vnd.pmtiles"
    asset["roles"] = ["visual"]
    return asset


def _style_asset() -> dict:
    asset = default_asset()
    asset["href"] = "./styles/default.json"
    asset["type"] = "application/vnd.mapbox.style+json"
    asset["roles"] = ["style"]
    return asset


def test_geospatial_collection_without_thumbnail(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads", assets={"data": default_asset()})
    collection.item("roads-2024")  # item geometry marks the collection geospatial
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert "thumbnail" in findings[0].message


@pytest.mark.parametrize("scope", ["collection", "properties", "asset", "source"])
@pytest.mark.parametrize("primary", ["footprint", None, 1])
def test_primary_geometry_marks_collection_geospatial(
    catalog: CatalogBuilder, scope: str, primary: object
) -> None:
    declaration = {
        "table:columns": [{"name": "footprint", "type": "binary"}],
        "table:primary_geometry": primary,
    }
    data = default_asset()
    collection = catalog.collection("roads", assets={"data": data})
    if scope == "collection":
        collection.overrides.update(declaration)
    elif scope == "properties":
        collection.overrides["properties"] = declaration
    elif scope == "asset":
        data.update(declaration)
    else:
        data["table:columns"] = declaration["table:columns"]
        collection.overrides["assets"]["source"] = {
            **default_asset(),
            **declaration,
            "roles": ["source"],
        }
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    if primary == "footprint" and scope != "source":
        assert findings[0].severity is Severity.ERROR
    else:
        # The binary footprint column may hold WKB, so metadata cannot decide.
        assert findings[0].severity is Severity.WARNING


def test_thumbnail_with_wrong_type(catalog: CatalogBuilder) -> None:
    bad = thumbnail_asset()
    bad["type"] = "image/gif"
    collection = catalog.collection("roads", assets={"data": default_asset(), "thumbnail": bad})
    collection.item("roads-2024")
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert "image/gif" in findings[0].message


@pytest.mark.parametrize("media_type", ["image/png", "image/jpeg", "image/webp"])
def test_thumbnail_accepts_each_allowed_type(catalog: CatalogBuilder, media_type: str) -> None:
    asset = thumbnail_asset()
    asset["type"] = media_type
    collection = catalog.collection("roads", assets={"data": default_asset(), "thumbnail": asset})
    collection.item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-VIZ-001") == []


def test_undecidable_collection_without_thumbnail_warns(catalog: CatalogBuilder) -> None:
    # single parquet asset, no items, no table:columns: could be tabular
    catalog.collection("prices", assets={"data": default_asset()})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert "cannot be decided from metadata" in findings[0].message
    assert "no item supplies a geometry" in findings[0].message
    assert "table:columns" in findings[0].message
    assert "PMTiles, COG, or COPC" in findings[0].message
    assert findings[0].json_pointer == "/assets"
    assert "table:columns" in (findings[0].fix_hint or "")


def test_missing_items_are_reported_outside_the_thumbnail_message(
    catalog: CatalogBuilder,
) -> None:
    """A collection that owes items gets a structural error, not a hint in prose.

    PTL-VIZ-001 reports what it cannot decide; the absent items arrive as PTL-COL-005, an ERROR.
    """
    catalog.collection(
        "scenes",
        assets={
            "data": default_asset(),
            "mirror": {
                "href": "./items.parquet",
                "type": "application/vnd.apache.parquet",
                "title": "Item mirror",
                "roles": ["collection-mirror"],
            },
        },
    )
    report = validate(catalog.write())
    structural = findings_for(report, "PTL-COL-005")
    assert len(structural) == 1
    assert structural[0].severity is Severity.ERROR
    assert "publishes no items" in structural[0].message
    thumbnail = findings_for(report, "PTL-VIZ-001")
    assert len(thumbnail) == 1
    assert "no item supplies a geometry" in thumbnail[0].message


@pytest.mark.parametrize(
    ("count", "clause"),
    [(1, "its one item declares no geometry"), (2, "none of its 2 items declares a geometry")],
)
def test_undecidable_message_names_geometryless_items(
    catalog: CatalogBuilder, count: int, clause: str
) -> None:
    collection = catalog.collection("prices", assets={"data": default_asset()})
    for index in range(count):
        collection.item(f"prices-202{index}")
    root = catalog.write()

    def drop_geometry(d: dict[str, Any]) -> None:
        d["geometry"] = None
        d.pop("bbox")

    for index in range(count):
        item_id = f"prices-202{index}"
        mutate_json(root / "prices" / item_id / f"{item_id}.json", drop_geometry)
    findings = findings_for(validate(root), "PTL-VIZ-001")
    assert len(findings) == 1
    assert clause in findings[0].message


def test_undecidable_collection_with_thumbnail_is_silent(catalog: CatalogBuilder) -> None:
    """The requirement is met whichever way the question would have resolved."""
    catalog.collection("prices", assets={"data": default_asset(), "thumbnail": thumbnail_asset()})
    assert findings_for(validate(catalog.write()), "PTL-VIZ-001") == []


def test_asset_columns_without_geometry_mark_tabular(catalog: CatalogBuilder) -> None:
    """The spec's reference catalog declares table:columns on the data asset."""
    asset = default_asset()
    asset["table:columns"] = [{"name": "year", "type": "int64"}]
    catalog.collection("prices", assets={"data": asset})
    assert findings_for(validate(catalog.write()), "PTL-VIZ-001") == []


def test_asset_geometry_column_marks_geospatial(catalog: CatalogBuilder) -> None:
    asset = default_asset()
    asset["table:columns"] = [{"name": "geom", "type": "binary"}]
    catalog.collection("places", assets={"data": asset})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR


def test_source_asset_columns_do_not_decide(catalog: CatalogBuilder) -> None:
    """An upstream CSV's columns describe what was converted, not what ships."""
    source = default_asset()
    source["href"] = "./prices.csv"
    source["type"] = "text/csv"
    source["roles"] = ["source"]
    source["table:columns"] = [{"name": "year", "type": "int64"}]
    catalog.collection("places", assets={"data": default_asset(), "source": source})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING


def test_spatial_media_type_outranks_a_geometryless_column_list(catalog: CatalogBuilder) -> None:
    """A COG stays raster however an attribute table beside it is described."""
    cog = default_asset()
    cog["href"] = "./scene.tif"
    cog["type"] = "image/tiff; application=geotiff; profile=cloud-optimized"
    table = default_asset()
    table["table:columns"] = [{"name": "year", "type": "int64"}]
    catalog.collection("scenes", assets={"data": cog, "table": table})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR


def test_declared_columns_without_geometry_mark_tabular(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "prices",
        assets={"data": default_asset()},
        **table_columns([{"name": "year", "type": "int64"}]),
    )
    assert findings_for(validate(catalog.write()), "PTL-VIZ-001") == []


@pytest.mark.parametrize(
    ("column_type", "severities"), [("string", []), ("binary", [Severity.ERROR])]
)
def test_text_column_with_a_geometry_name_marks_tabular(
    catalog: CatalogBuilder, column_type: str, severities: list[Severity]
) -> None:
    """A source table can name a text column ``geography``; text cannot hold geometry."""
    asset = default_asset()
    asset["table:columns"] = [{"name": "geography", "type": column_type}]
    catalog.collection("health", assets={"data": asset})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert [f.severity for f in findings] == severities


@pytest.mark.parametrize("name", ["Shape", "wkb_geometry"])
def test_wkb_geometry_column_names_mark_geospatial(catalog: CatalogBuilder, name: str) -> None:
    """Esri and GDAL/OGR default geometry column names identify geometry."""
    asset = default_asset()
    asset["table:columns"] = [{"name": "id", "type": "int64"}, {"name": name, "type": "binary"}]
    catalog.collection("rivers", assets={"data": asset})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR


@pytest.mark.parametrize(
    ("binary", "named"),
    [
        (["footprint"], "binary column 'footprint',"),
        (["footprint", "outline"], "binary columns 'footprint', 'outline',"),
    ],
)
def test_binary_column_leaves_geospatial_undecided(
    catalog: CatalogBuilder, binary: list[str], named: str
) -> None:
    """A binary column can hold WKB, so the column list does not mark the data tabular."""
    asset = default_asset()
    asset["table:columns"] = [
        {"name": "year", "type": "int64"},
        *({"name": name, "type": "binary"} for name in binary),
    ]
    catalog.collection("places", assets={"data": asset})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert named in findings[0].message
    assert "neither it nor its assets declare table:columns" not in findings[0].message
    assert "table:primary_geometry" in (findings[0].fix_hint or "")


def test_geometry_column_marks_geospatial(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "places",
        assets={"data": default_asset()},
        **table_columns([{"name": "geometry", "type": "binary"}]),
    )
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1


def test_visual_asset_without_style(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "tiles": _pmtiles_asset(),
        },
    )
    collection.item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: (
            d["links"].append(dict(_PMTILES_LINK)),
            d["stac_extensions"].append(_WEB_MAP_LINKS_URI),
        ),
    )
    findings = findings_for(validate(root), "PTL-VIZ-002")
    assert len(findings) == 1
    assert "'style'" in findings[0].message


def test_visual_asset_with_style_passes(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "tiles": _pmtiles_asset(),
            "default-style": _style_asset(),
        },
    )
    collection.item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: (
            d["links"].append(dict(_PMTILES_LINK)),
            d["stac_extensions"].append(_WEB_MAP_LINKS_URI),
        ),
    )
    report = validate(root)
    assert findings_for(report, "PTL-VIZ-002") == []
    assert findings_for(report, "PTL-VIZ-003") == []


def test_cog_and_non_cog_visual_derivatives_need_a_style(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "rasters",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "overview": {
                "href": "./overview.tif",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["visual"],
            },
            "outlines": {
                "href": "./outlines.fgb",
                "type": "application/vnd.flatgeobuf",
                "roles": ["visual"],
            },
        },
    ).item("rasters-2024")
    assert len(findings_for(validate(catalog.write()), "PTL-VIZ-002")) == 1


def test_pmtiles_asset_without_link(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "tiles": _pmtiles_asset(),
            "default-style": _style_asset(),
        },
    )
    collection.item("roads-2024")
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-003")
    assert len(findings) == 1
    assert "rel:'pmtiles'" in findings[0].message


def test_pmtiles_link_without_layers_or_extension(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads", assets={"data": default_asset()})
    collection.item("roads-2024")
    root = catalog.write()
    incomplete = {"rel": "pmtiles", "href": "./data.pmtiles", "type": "application/vnd.pmtiles"}
    mutate_json(root / "roads" / "collection.json", lambda d: d["links"].append(incomplete))
    messages = [f.message for f in findings_for(validate(root), "PTL-VIZ-003")]
    assert len(messages) == 2
    assert any("pmtiles:layers" in m for m in messages)
    assert any("web-map-links" in m for m in messages)


def test_large_vector_without_visual_is_info(catalog: CatalogBuilder) -> None:
    big = default_asset()
    big["file:size"] = 553_395_618
    collection = catalog.collection("places", assets={"data": big, "thumbnail": thumbnail_asset()})
    collection.item("places-2026")
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-004")
    assert len(findings) == 1
    assert findings[0].severity is Severity.INFO


@pytest.mark.parametrize("size", [553_395_618, 553_395_618.0])
def test_large_undecidable_asset_without_visual_reports_the_uncertainty(
    catalog: CatalogBuilder, size: float
) -> None:
    big = default_asset()
    big["file:size"] = size
    catalog.collection("prices", assets={"data": big, "thumbnail": thumbnail_asset()})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-004")
    assert len(findings) == 1
    assert findings[0].severity is Severity.INFO
    assert "cannot be decided from metadata" in findings[0].message
    assert f"{size} bytes" in findings[0].message
    assert "PMTiles" in (findings[0].fix_hint or "")


def test_large_tabular_asset_without_visual_is_silent(catalog: CatalogBuilder) -> None:
    big = default_asset()
    big["file:size"] = 553_395_618
    big["table:columns"] = [{"name": "year", "type": "int64"}]
    catalog.collection("prices", assets={"data": big, "thumbnail": thumbnail_asset()})
    assert findings_for(validate(catalog.write()), "PTL-VIZ-004") == []


def test_small_vector_without_visual_is_silent(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads")
    collection.item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-VIZ-004") == []


def test_clean_default_collection_has_no_viz_findings(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads")
    collection.item("roads-2024")
    report = validate(catalog.write())
    for rule in ("PTL-VIZ-001", "PTL-VIZ-002", "PTL-VIZ-003", "PTL-VIZ-004"):
        assert findings_for(report, rule) == []


def test_style_with_wrong_type_in_pmtiles_collection(catalog: CatalogBuilder) -> None:
    style = _style_asset()
    style["type"] = "application/json"
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "tiles": _pmtiles_asset(),
            "default-style": style,
        },
    )
    collection.item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: (
            d["links"].append(dict(_PMTILES_LINK)),
            d["stac_extensions"].append(_WEB_MAP_LINKS_URI),
        ),
    )
    findings = findings_for(validate(root), "PTL-VIZ-005")
    assert len(findings) == 1
    assert findings[0].json_pointer == "/assets/default-style/type"
    assert "application/vnd.mapbox.style+json" in findings[0].message


def test_style_with_correct_type_in_pmtiles_collection_passes(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "tiles": _pmtiles_asset(),
            "default-style": _style_asset(),
        },
    )
    collection.item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: (
            d["links"].append(dict(_PMTILES_LINK)),
            d["stac_extensions"].append(_WEB_MAP_LINKS_URI),
        ),
    )
    assert findings_for(validate(root), "PTL-VIZ-005") == []


def test_style_type_unchecked_without_pmtiles(catalog: CatalogBuilder) -> None:
    style = _style_asset()
    style["type"] = "application/json"
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "default-style": style,
        },
    )
    collection.item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-VIZ-005") == []


def _named_style(href: str, *, default: bool = False) -> dict:
    asset = _style_asset()
    asset["href"] = href
    if default:
        asset["roles"] = ["style", "default"]
    return asset


def test_multiple_styles_without_default_role(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "style-categorical": _named_style("./styles/categorical.json"),
            "style-labeled": _named_style("./styles/labeled.json"),
        },
    )
    collection.item("roads-2024")
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-006")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR
    assert "'default' role" in findings[0].message


def test_multiple_styles_with_default_role_passes(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "style-categorical": _named_style("./styles/categorical.json", default=True),
            "style-labeled": _named_style("./styles/labeled.json"),
        },
    )
    collection.item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-VIZ-006") == []


def test_two_styles_marked_default_is_an_error(catalog: CatalogBuilder) -> None:
    """The spec says exactly one, so a second marker is as unusable as none."""
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "style-categorical": _named_style("./styles/categorical.json", default=True),
            "style-labeled": _named_style("./styles/labeled.json", default=True),
        },
    )
    collection.item("roads-2024")
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-006")
    assert len(findings) == 1
    assert "style-categorical, style-labeled" in findings[0].message


def test_single_style_needs_no_default_role(catalog: CatalogBuilder) -> None:
    collection = catalog.collection(
        "roads",
        assets={
            "data": default_asset(),
            "thumbnail": thumbnail_asset(),
            "style-categorical": _named_style("./styles/categorical.json"),
        },
    )
    collection.item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-VIZ-006") == []


@pytest.mark.parametrize("href", ["https://host/map.PMTILES?download=1", "./map.PmTiLeS#map"])
def test_pmtiles_suffix_applies_to_visualization(catalog: CatalogBuilder, href: str) -> None:
    catalog.collection(
        "roads",
        assets={
            "tiles": {"href": href, "type": "application/octet-stream", "roles": ["visual"]},
            "style": {"href": "./styles/map.json", "type": "application/json", "roles": ["style"]},
        },
    )
    report = validate(catalog.write())
    assert findings_for(report, "PTL-VIZ-003")
    assert findings_for(report, "PTL-VIZ-005")


@pytest.mark.parametrize("media_type", ["application/octet-stream", None])
def test_pmtiles_suffix_is_spatial(catalog: CatalogBuilder, media_type: object) -> None:
    catalog.collection(
        "roads",
        assets={
            "tiles": {"href": "./map.PMTILES?download=1", "type": media_type, "roles": ["visual"]}
        },
    )
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR


_COG = "image/tiff; application=geotiff; profile=cloud-optimized"


def _cog(href: str, *roles: str) -> dict:
    return {**default_asset(), "href": href, "type": _COG, "roles": list(roles)}


def _overview(**fields: object) -> dict:
    return {**_cog("./overview.tif", "visual", "overview"), **fields}


def _mosaic(
    catalog: CatalogBuilder, tiles: int = 3, bbox: list[float] | None = None, **assets: dict
) -> None:
    """A raster collection whose items each cover one 1x1 tile of the 2x2 extent."""
    collection = catalog.collection(
        "ortho", assets={"thumbnail": thumbnail_asset(), "style": _style_asset(), **assets}
    )
    for index in range(tiles):
        west, south = 4.0 + index % 2, 50.0 + index // 2 % 2
        collection.item(
            f"ortho-{index}",
            bbox=bbox or [west, south, west + 1.0, south + 1.0],
            assets={"data": _cog(f"./ortho-{index}.tif", "data")},
        )


def test_mosaic_without_overview_warns(catalog: CatalogBuilder) -> None:
    _mosaic(catalog)
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-007")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert findings[0].json_pointer == "/assets"
    assert "3 raster items" in findings[0].message


def test_a_partial_crawl_shows_no_mosaic(catalog: CatalogBuilder) -> None:
    """An item that was not read may cover the whole extent, so the rest prove nothing."""
    _mosaic(catalog)
    root = catalog.write()
    unread = max(p.relative_to(root).as_posix() for p in root.glob("*/*/*.json"))
    fetcher = DirFetcher(root, broken={unread})
    options = ValidationOptions(fetcher=fetcher, live=False, data=False)
    report = validate(f"{fetcher.base}catalog.json", options=options)
    assert findings_for(report, "PTL-VIZ-007") == []
    assert report.files_checked > 3


def test_mosaic_with_overview_passes(catalog: CatalogBuilder) -> None:
    _mosaic(catalog, overview=_overview(datetime="2024-01-01T00:00:00Z"))
    report = validate(catalog.write())
    assert findings_for(report, "PTL-VIZ-007") == []
    assert findings_for(report, "PTL-VIZ-008") == []


_PNG_OVERVIEW = {**thumbnail_asset(), "href": "./overview.png", "roles": ["visual", "overview"]}


@pytest.mark.parametrize(
    "overview",
    [_cog("./overview.tif", "overview"), _PNG_OVERVIEW],
    ids=["overview-role-only", "png"],
)
def test_overview_is_a_cog_with_both_roles(catalog: CatalogBuilder, overview: dict) -> None:
    _mosaic(catalog, overview=overview)
    report = validate(catalog.write())
    assert len(findings_for(report, "PTL-VIZ-007")) == 1
    assert findings_for(report, "PTL-VIZ-008") == []


@pytest.mark.parametrize(
    ("tiles", "bbox"),
    [
        (1, None),
        (3, [4.0, 50.0, 6.0, 52.0]),
        (3, [4.0, 50.0, 5.5, 51.5]),
        (2, [4.0, 50.0, 5.5, 51.5]),
        (3, [4.0, 52.0, 6.0, 50.0]),
        (3, [5.0, 51.0, 5.0, 51.0]),
    ],
    ids=[
        "one-item",
        "time-series",
        "large-scenes",
        "two-large-scenes",
        "reversed-latitudes",
        "points",
    ],
)
def test_non_mosaic_raster_is_silent(
    catalog: CatalogBuilder, tiles: int, bbox: list[float] | None
) -> None:
    _mosaic(catalog, tiles=tiles, bbox=bbox)
    assert findings_for(validate(catalog.write()), "PTL-VIZ-007") == []


_TILE_A, _TILE_B, _TILE_C = [4.0, 50.0, 5.0, 51.0], [5.0, 51.0, 6.0, 52.0], [4.0, 51.0, 5.0, 52.0]


@pytest.mark.parametrize(
    ("footprints", "warns"),
    [
        ([_TILE_A, _TILE_A], False),
        ([_TILE_A, _TILE_A, _TILE_A], False),
        ([_TILE_A, _TILE_C], True),
        ([_TILE_A, _TILE_A, _TILE_A, _TILE_B], True),
        ([_TILE_A, _TILE_B, _TILE_C], True),
        ([[4.0, 50.0, 0.0, 5.0, 51.0, 10.0], [4.0, 50.0, 1.0, 5.0, 51.0, 11.0]], False),
    ],
    ids=[
        "two-items-one-site",
        "one-site-revisited",
        "two-adjacent-tiles",
        "one-site-revisited-plus-one",
        "three-sites",
        "3d-elevations",
    ],
)
def test_mosaic_needs_two_distinct_footprints(
    catalog: CatalogBuilder, footprints: list[list[float]], warns: bool
) -> None:
    collection = catalog.collection("ortho", assets={"thumbnail": thumbnail_asset()})
    for index, bbox in enumerate(footprints):
        collection.item(
            f"ortho-{index}", bbox=bbox, assets={"data": _cog(f"./ortho-{index}.tif", "data")}
        )
    assert len(findings_for(validate(catalog.write()), "PTL-VIZ-007")) == int(warns)


def test_single_raster_collection_is_silent(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "dem",
        assets={"data": _cog("./dem.tif", "data"), "thumbnail": thumbnail_asset()},
    )
    assert findings_for(validate(catalog.write()), "PTL-VIZ-007") == []


def test_vector_items_are_not_a_mosaic(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads")
    for index in range(3):
        collection.item(f"roads-{index}", bbox=[4.0 + index / 2, 50.0, 4.5 + index / 2, 50.5])
    assert findings_for(validate(catalog.write()), "PTL-VIZ-007") == []


def _mosaic_free_assets() -> dict:
    return {"data": default_asset(), "thumbnail": thumbnail_asset(), "style": _style_asset()}


@pytest.mark.parametrize(
    "fields",
    [{}, {"start_datetime": "2024-01-01T00:00:00Z"}, {"datetime": None}],
    ids=["none", "start-only", "null"],
)
def test_overview_without_datetime_warns(catalog: CatalogBuilder, fields: dict) -> None:
    catalog.collection("ortho", assets={**_mosaic_free_assets(), "overview": _overview(**fields)})
    findings = findings_for(validate(catalog.write()), "PTL-VIZ-008")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert findings[0].json_pointer == "/assets/overview"


@pytest.mark.parametrize(
    "fields",
    [
        {"datetime": "2024-01-01T00:00:00Z"},
        {"start_datetime": "2024-01-01T00:00:00Z", "end_datetime": "2024-12-31T00:00:00Z"},
    ],
    ids=["datetime", "interval"],
)
def test_overview_with_datetime_passes(catalog: CatalogBuilder, fields: dict) -> None:
    catalog.collection("ortho", assets={**_mosaic_free_assets(), "overview": _overview(**fields)})
    assert findings_for(validate(catalog.write()), "PTL-VIZ-008") == []


@pytest.mark.parametrize(
    ("box", "area"),
    [
        ([4.0, 50.0, 6.0, 52.0], 4.0),
        ([4.0, 50.0, 0.0, 6.0, 52.0, 10.0], 4.0),
        ([179.0, 0.0, -179.0, 1.0], 2.0),
        ([4.0, 50.0, 6.0], None),
        ([4.0, 50.0, "6", 52.0], None),
        (None, None),
        ([4.0, 50.0, float("inf"), 52.0], None),
        ([4.0, 50.0, float("nan"), 52.0], None),
        ([-1.7e308, 50.0, 1.7e308, 52.0], None),
        ([4.0, 50.0, 10**400, 52.0], None),
        ([4.0, 52.0, 6.0, 50.0], None),
        ([200.0, 52.0, -200.0, 50.0], None),
        ([0.0, 0.0, 1e-200, 1e-200], None),
        ([5.0, 51.0, 5.0, 51.0], None),
        ([4.0, 51.0, 6.0, 51.0], None),
    ],
    ids=[
        "2d",
        "3d",
        "antimeridian",
        "short",
        "string",
        "missing",
        "inf",
        "nan",
        "overflow",
        "past-the-largest-float",
        "reversed-latitudes",
        "reversed-twice",
        "underflow",
        "point",
        "line",
    ],
)
def test_bbox_area(box: object, area: float | None) -> None:
    assert _bbox_area(box) == area


def test_mosaic_with_malformed_bboxes_is_silent(catalog: CatalogBuilder) -> None:
    _mosaic(catalog)
    root = catalog.write()
    mutate_json(root / "ortho" / "ortho-0" / "ortho-0.json", lambda d: d.pop("bbox"))
    assert findings_for(validate(root), "PTL-VIZ-007") == []
    mutate_json(root / "ortho" / "collection.json", lambda d: d["extent"]["spatial"].pop("bbox"))
    assert findings_for(validate(root), "PTL-VIZ-007") == []
