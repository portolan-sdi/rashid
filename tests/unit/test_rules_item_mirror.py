"""Tests for the PTL-MIR rules: item mirror presence and registration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core._stac import MIRROR_ROLE
from rashid_core.model import Severity
from tests.conftest import (
    CatalogBuilder,
    findings_for,
    mutate_json,
    nest_items_under_organizing_catalog,
)

pytestmark = pytest.mark.unit

_COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"


def _collection(root: Path) -> Path:
    return root / "scenes" / "collection.json"


def _item(root: Path, item_id: str) -> Path:
    return root / "scenes" / item_id / f"{item_id}.json"


def _scene_collection(catalog: CatalogBuilder, *item_ids: str) -> Path:
    """A raster collection whose scenes live on items, with no mirror."""
    collection = catalog.collection("scenes")
    for item_id in item_ids:
        collection.item(item_id)
    root = catalog.write()
    mutate_json(_collection(root), lambda d: d["assets"].pop("data", None))
    for item_id in item_ids:

        def retarget(d: dict[str, Any], i: str = item_id) -> None:
            d["assets"]["data"].update({"href": f"./{i}.tif", "type": _COG_TYPE})

        mutate_json(_item(root, item_id), retarget)
    return root


def _mirror_asset(**overrides: Any) -> dict[str, Any]:
    asset = {
        "href": "./items.parquet",
        "type": PARQUET_MEDIA_TYPE,
        "roles": [MIRROR_ROLE],
        "title": "STAC items as GeoParquet",
    }
    asset.update(overrides)
    return asset


def _register(root: Path, asset: dict[str, Any]) -> None:
    def mutate(data: dict[str, Any]) -> None:
        key = asset.pop("_key", "items-parquet")
        data["assets"][key] = asset

    mutate_json(_collection(root), mutate)


# --- PTL-MIR-001: the mirror SHOULD exist -----------------------------------


def test_scene_collection_without_a_mirror_warns(catalog: CatalogBuilder) -> None:
    root = _scene_collection(catalog, "scene-a", "scene-b")
    findings = findings_for(validate(root), "PTL-MIR-001")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert findings[0].path == "scenes/collection.json"
    assert "2 scene(s)" in findings[0].message


def test_wrong_cog_type_does_not_hide_the_mirror_requirement(
    catalog: CatalogBuilder,
) -> None:
    root = _scene_collection(catalog, "scene-a", "scene-b")
    for item_id in ("scene-a", "scene-b"):
        mutate_json(
            _item(root, item_id),
            lambda d: d["assets"]["data"].__setitem__("type", "image/tiff; application=geotiff"),
        )
    report = validate(root)
    mirror_findings = findings_for(report, "PTL-MIR-001")
    assert len(mirror_findings) == 1
    assert "2 scene(s)" in mirror_findings[0].message
    assert len(findings_for(report, "PTL-AST-006")) == 2


def test_source_geotiff_items_do_not_create_a_mirror_requirement(
    catalog: CatalogBuilder,
) -> None:
    root = _scene_collection(catalog, "source-a", "source-b")
    for item_id in ("source-a", "source-b"):
        mutate_json(
            _item(root, item_id),
            lambda d: d["assets"]["data"].update(
                {
                    "type": "image/tiff; application=geotiff",
                    "roles": ["data", "source"],
                }
            ),
        )
    report = validate(root)
    assert findings_for(report, "PTL-MIR-001") == []
    assert findings_for(report, "PTL-AST-006") == []


def test_scene_collection_organized_by_a_catalog_still_owes_a_mirror(
    catalog: CatalogBuilder,
) -> None:
    """core.md permits a catalog below a collection to group its items.

    The scenes are then not the collection's containment children, but they
    are still its items, so the mirror is still owed. Resolving ownership by
    direct containment alone makes this rule skip without saying so.
    """
    root = _scene_collection(catalog, "scene-a", "scene-b")
    nest_items_under_organizing_catalog(root, root / "scenes")
    findings = findings_for(validate(root), "PTL-MIR-001")
    assert len(findings) == 1
    assert "2 scene(s)" in findings[0].message


def test_scene_collection_with_a_mirror_is_clean(catalog: CatalogBuilder) -> None:
    root = _scene_collection(catalog, "scene-a", "scene-b")
    _register(root, _mirror_asset())
    report = validate(root)
    assert findings_for(report, "PTL-MIR-001") == []
    assert findings_for(report, "PTL-MIR-002") == []


def test_a_mirror_needs_no_items_link(catalog: CatalogBuilder) -> None:
    """The stac-geoparquet spec asks for the asset alone (PORTO-FMT-041)."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset())
    assert [link for link in _links(root) if link.get("rel") == "items"] == []
    assert findings_for(validate(root), "PTL-MIR-002") == []


def test_single_cog_collection_owes_no_mirror(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-072's shape: one COG at collection level, no items."""
    catalog.collection("scenes")
    root = catalog.write()
    mutate_json(
        _collection(root),
        lambda d: d["assets"]["data"].update({"href": "./scene.tif", "type": _COG_TYPE}),
    )
    assert findings_for(validate(root), "PTL-MIR-001") == []


def test_vector_collection_with_items_owes_no_mirror(catalog: CatalogBuilder) -> None:
    """The ratified SHOULD is raster-only; mirroring vector is still incubating."""
    collection = catalog.collection("scenes")
    collection.item("seg1")
    collection.item("seg2")
    root = catalog.write()
    assert findings_for(validate(root), "PTL-MIR-001") == []


# --- PTL-MIR-002: the right role and media type -----------------------------


def test_missing_role_is_flagged(catalog: CatalogBuilder) -> None:
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset(roles=["data"]))
    findings = findings_for(validate(root), "PTL-MIR-002")
    assert len(findings) == 1
    assert findings[0].severity is Severity.ERROR
    assert f"'{MIRROR_ROLE}' role" in findings[0].message


def test_wrong_media_type_is_flagged(catalog: CatalogBuilder) -> None:
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset(type="application/octet-stream"))
    findings = findings_for(validate(root), "PTL-MIR-002")
    assert len(findings) == 1
    assert "mirror asset" in findings[0].message
    assert "expected" in findings[0].message


def test_any_asset_key_is_accepted(catalog: CatalogBuilder) -> None:
    """The stac-geoparquet spec names no key, so the producer picks one."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset(_key="geoparquet-items"))
    assert findings_for(validate(root), "PTL-MIR-002") == []


def test_a_mirror_named_only_by_href_is_still_checked(catalog: CatalogBuilder) -> None:
    """A producer who gets the role wrong still meant items.parquet."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset(_key="index", roles=["data"]))
    messages = [f.message for f in findings_for(validate(root), "PTL-MIR-002")]
    assert any(f"'{MIRROR_ROLE}' role" in m for m in messages)


def test_mirror_on_an_itemless_collection_is_left_to_the_structural_rule(
    catalog: CatalogBuilder,
) -> None:
    """A mirror over nothing is a missing item tree, which PTL-COL-005 reports.

    Neither PTL-MIR rule piles on: PTL-MIR-001 nudges towards a mirror that is
    already there, and PTL-MIR-002 finds the registration correct.
    """
    catalog.collection("scenes")
    root = catalog.write()
    _register(root, _mirror_asset())
    report = validate(root)
    assert findings_for(report, "PTL-MIR-001") == []
    assert findings_for(report, "PTL-MIR-002") == []
    assert len(findings_for(report, "PTL-COL-005")) == 1


def test_collection_without_any_mirror_signal_is_out_of_scope(catalog: CatalogBuilder) -> None:
    catalog.collection("scenes").item("seg1")
    root = catalog.write()
    assert findings_for(validate(root), "PTL-MIR-002") == []


def _links(root: Path) -> list[dict[str, Any]]:
    data = json.loads(_collection(root).read_text())
    links = data.get("links")
    return links if isinstance(links, list) else []


# --- PTL-MIR-003: the mirror that PTL-MIR-002 cannot see ---------------------

_ITEM_COLUMNS = [
    {"name": "stac_version", "type": "byte_array"},
    {"name": "id", "type": "byte_array"},
    {"name": "collection", "type": "byte_array"},
    {"name": "geometry", "type": "binary"},
    {"name": "bbox", "type": "struct"},
    {"name": "datetime", "type": "timestamp[us]"},
    {"name": "assets", "type": "struct"},
]


#: One STAC marker column and nothing else: weak evidence on its own.
_MARKER_COLUMNS = [
    {"name": "id", "type": "byte_array"},
    {"name": "geometry", "type": "binary"},
    {"name": "stac_version", "type": "byte_array"},
]

#: An ordinary table of sales rows, with no STAC column at all.
_SALES = [
    {"name": "order_id", "type": "int64"},
    {"name": "geometry", "type": "binary"},
    {"name": "price", "type": "double"},
]


def _unmarked(**overrides: Any) -> dict[str, Any]:
    """A mirror that neither the role nor the filename gives away."""
    fields: dict[str, Any] = {"href": "./naip.parquet", "roles": ["data"]}
    fields.update(overrides)
    return _mirror_asset(**fields)


def _warnings(root: Path) -> list[Any]:
    return findings_for(validate(root), "PTL-MIR-003")


def test_declared_item_columns_name_an_unmarked_mirror(catalog: CatalogBuilder) -> None:
    """nthh/data-publications naip's measured shape: key 'quads', role 'data'."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _unmarked(_key="quads", **{"table:columns": _ITEM_COLUMNS}))
    findings = _warnings(root)
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert findings[0].json_pointer == "/assets/quads/roles"
    assert "it declares the STAC item columns" in findings[0].message
    assert MIRROR_ROLE in findings[0].fix_hint
    assert "mosaic" in findings[0].fix_hint


def test_a_role_that_names_items_marks_an_unmarked_mirror(catalog: CatalogBuilder) -> None:
    """planet/disasterdata writes 'stac-items' where the spec says collection-mirror."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _unmarked(_key="index", roles=["metadata", "stac-items"]))
    findings = _warnings(root)
    assert len(findings) == 1
    assert "one role is an items-like spelling" in findings[0].message


@pytest.mark.parametrize(
    ("field", "value"),
    [("key", "geoparquet-items"), ("href", "./x-items.pq"), ("href", "./stac/items/part-0.pq")],
)
def test_an_items_name_with_a_marker_column_marks_a_mirror(
    catalog: CatalogBuilder, field: str, value: str
) -> None:
    """A name is weak evidence, and one STAC marker column is the co-signal."""
    root = _scene_collection(catalog, "scene-a")
    # The key must say nothing when the href is under test, or the key answers first.
    fields: dict[str, Any] = {"table:columns": _MARKER_COLUMNS, "_key": "index"}
    fields["_key" if field == "key" else "href"] = value
    _register(root, _unmarked(**fields))
    findings = _warnings(root)
    assert len(findings) == 1
    assert "its name contains 'items'" in findings[0].message
    assert "a STAC item column" in findings[0].message


@pytest.mark.parametrize("name", ["sale-items", "sold_items", "line_items"])
def test_an_items_name_alone_is_not_evidence(catalog: CatalogBuilder, name: str) -> None:
    """An ordinary table whose name holds the word 'items' is not a mirror."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _unmarked(_key=name, href=f"./{name}.parquet", **{"table:columns": _SALES}))
    assert _warnings(root) == []


@pytest.mark.parametrize("href", [None, 12, "https://[bad/items.parquet"])
def test_an_unreadable_href_gives_no_name_signal(catalog: CatalogBuilder, href: object) -> None:
    """A missing or malformed href names no file, so only the key can speak."""
    asset = _unmarked(_key="prices", **{"table:columns": _MARKER_COLUMNS})
    if href is None:
        asset.pop("href")
    else:
        asset["href"] = href
    root = _scene_collection(catalog, "scene-a")
    _register(root, asset)
    assert _warnings(root) == []


@pytest.mark.parametrize("name", ["lineitems", "itemsets"])
def test_items_must_be_a_whole_word_of_the_name(catalog: CatalogBuilder, name: str) -> None:
    """A substring is no name signal, even beside a STAC marker column."""
    root = _scene_collection(catalog, "scene-a")
    _register(
        root,
        _unmarked(_key=name, href=f"./{name}.parquet", **{"table:columns": _MARKER_COLUMNS}),
    )
    assert _warnings(root) == []


def test_one_collection_column_list_names_every_parquet_candidate(
    catalog: CatalogBuilder,
) -> None:
    """A shared declaration cannot say which file holds the items."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _unmarked(_key="quads"))
    _register(root, _unmarked(_key="overviews", href="./naip-overviews.parquet"))
    mutate_json(_collection(root), lambda d: d.__setitem__("table:columns", _ITEM_COLUMNS))
    assert {f.json_pointer for f in _warnings(root)} == {
        "/assets/quads/roles",
        "/assets/overviews/roles",
    }


def test_an_ordinary_data_parquet_is_not_a_mirror(catalog: CatalogBuilder) -> None:
    catalog.collection("scenes").item("seg1")
    assert _warnings(catalog.write()) == []


def test_a_partial_item_schema_is_not_a_mirror(catalog: CatalogBuilder) -> None:
    """Without an 'assets' column the table is an ordinary spatial table."""
    root = _scene_collection(catalog, "scene-a")
    columns = [c for c in _ITEM_COLUMNS if c["name"] != "assets"]
    _register(root, _unmarked(_key="quads", **{"table:columns": columns}))
    assert _warnings(root) == []


def test_a_recognized_mirror_is_left_to_the_registration_rule(catalog: CatalogBuilder) -> None:
    """One asset gets one finding: PTL-MIR-002 owns items.parquet."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _mirror_asset(_key="quads", roles=["data"], **{"table:columns": _ITEM_COLUMNS}))
    report = validate(root)
    assert len(findings_for(report, "PTL-MIR-002")) == 1
    assert findings_for(report, "PTL-MIR-003") == []


def test_the_right_role_leaves_every_mirror_rule_quiet(catalog: CatalogBuilder) -> None:
    root = _scene_collection(catalog, "scene-a")
    _register(
        root, _unmarked(_key="quads", roles=[MIRROR_ROLE], **{"table:columns": _ITEM_COLUMNS})
    )
    report = validate(root)
    for rule_id in ("PTL-MIR-001", "PTL-MIR-002", "PTL-MIR-003"):
        assert findings_for(report, rule_id) == []


def test_a_source_parquet_owes_no_mirror_role(catalog: CatalogBuilder) -> None:
    """A source asset is an upstream original, not a mirror this catalog publishes."""
    root = _scene_collection(catalog, "scene-a")
    _register(
        root,
        _unmarked(_key="upstream", roles=["data", "source"], **{"table:columns": _ITEM_COLUMNS}),
    )
    assert _warnings(root) == []


@pytest.mark.parametrize("evidence", ["columns", "role"])
def test_strong_evidence_satisfies_the_presence_rule(
    catalog: CatalogBuilder, evidence: str
) -> None:
    """PTL-MIR-001 must not claim the collection publishes no mirror."""
    root = _scene_collection(catalog, "scene-a", "scene-b")
    asset = (
        _unmarked(_key="quads", **{"table:columns": _ITEM_COLUMNS})
        if evidence == "columns"
        else _unmarked(_key="quads", roles=["metadata", "stac-items"])
    )
    _register(root, asset)
    report = validate(root)
    assert findings_for(report, "PTL-MIR-001") == []
    assert len(findings_for(report, "PTL-MIR-003")) == 1


def test_an_unrelated_items_table_does_not_hide_a_missing_mirror(
    catalog: CatalogBuilder,
) -> None:
    """The reviewer's case: a 'sold_items' table must not answer PTL-MIR-001."""
    root = _scene_collection(catalog, "scene-a", "scene-b")
    _register(
        root, _unmarked(_key="sales", href="./sold_items.parquet", **{"table:columns": _SALES})
    )
    report = validate(root)
    assert len(findings_for(report, "PTL-MIR-001")) == 1
    assert "2 scene(s)" in findings_for(report, "PTL-MIR-001")[0].message
    assert findings_for(report, "PTL-MIR-003") == []


def test_weak_evidence_warns_but_leaves_the_presence_rule_alone(
    catalog: CatalogBuilder,
) -> None:
    """The two tiers stay coherent: a weak match reports without suppressing."""
    root = _scene_collection(catalog, "scene-a", "scene-b")
    _register(
        root,
        _unmarked(_key="line_items", href="./line_items.pq", **{"table:columns": _MARKER_COLUMNS}),
    )
    report = validate(root)
    assert len(findings_for(report, "PTL-MIR-001")) == 1
    assert len(findings_for(report, "PTL-MIR-003")) == 1


def test_an_asset_column_list_beats_the_collection_list(catalog: CatalogBuilder) -> None:
    """One list on a collection cannot say which file holds the items."""
    root = _scene_collection(catalog, "scene-a")
    _register(root, _unmarked(_key="quads"))
    _register(root, _unmarked(_key="prices", href="./prices.parquet", **{"table:columns": _SALES}))
    mutate_json(_collection(root), lambda d: d.__setitem__("table:columns", _ITEM_COLUMNS))
    findings = _warnings(root)
    assert [f.json_pointer for f in findings] == ["/assets/quads/roles"]
    assert "the collection declares the STAC item columns" in findings[0].message
