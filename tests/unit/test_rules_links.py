from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core._href import self_link_base
from rashid_core._stac import sidecar_link_gaps
from rashid_core.catalog import Node
from rashid_core.model import Severity
from rashid_core.rules import links
from tests.conftest import (
    CatalogBuilder,
    CollectionBuilder,
    add_catalog_beside_collection,
    findings_for,
    mutate_json,
    nest_items_under_organizing_catalog,
    rule_ids,
    write_language_trees,
    write_organizing_catalog_layout,
)
from tests.property.permitted import LANGUAGE_DIR, language_tree
from tests.property.strategies import PUBLISHED_BASE

pytestmark = pytest.mark.unit

# These trees describe files that they do not hold.
_METADATA = ValidationOptions(data=False)


def test_collection_missing_parent_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d.__setitem__("links", [link for link in d["links"] if link["rel"] != "parent"]),
    )
    report = validate(root)
    findings = findings_for(report, "PTL-LNK-001")
    assert len(findings) == 1
    assert findings[0].message == "missing required structural link rel:'parent'"
    assert findings[0].path == "roads/collection.json"


def test_root_catalog_needs_no_parent_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    report = validate(catalog.write())
    assert findings_for(report, "PTL-LNK-001") == []


@pytest.mark.parametrize("rel", [{"a": 1}, ["parent"]], ids=["object", "array"])
def test_a_rel_that_is_not_a_string_is_reported(catalog: CatalogBuilder, rel: object) -> None:
    """The structural pass names the field, and PTL-LNK-001 does not count the link."""
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json", lambda data: data["links"][1].__setitem__("rel", rel)
    )
    report = validate(root, options=_METADATA)
    assert [(f.rule_id, f.json_pointer) for f in report.findings] == [
        ("PTL-LNK-001", "/links"),
        ("PTL-STR-001", "/links/1/rel"),
    ]


def test_item_missing_collection_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "roads-2024" / "roads-2024.json",
        lambda d: d.__setitem__(
            "links", [link for link in d["links"] if link["rel"] != "collection"]
        ),
    )
    findings = findings_for(validate(root), "PTL-LNK-001")
    assert len(findings) == 1
    assert "collection" in findings[0].message


def test_contained_object_without_child_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d.__setitem__("links", [link for link in d["links"] if link["rel"] != "child"]),
    )
    findings = findings_for(validate(root), "PTL-LNK-002")
    assert len(findings) == 1
    assert "roads/collection.json" in findings[0].message
    assert findings[0].path == "catalog.json"


def test_on_disk_item_without_item_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d.__setitem__("links", [link for link in d["links"] if link["rel"] != "item"]),
    )
    findings = findings_for(validate(root), "PTL-LNK-002")
    assert len(findings) == 1
    assert "item link" in findings[0].message


def test_child_link_with_wrong_type(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def set_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "child":
                link["type"] = "application/geo+json"

    mutate_json(root / "catalog.json", set_type)
    findings = findings_for(validate(root), "PTL-LNK-003")
    assert len(findings) == 1
    assert "expected 'application/json'" in findings[0].message


def test_item_link_with_wrong_type(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()

    def set_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "item":
                link["type"] = "application/json"

    mutate_json(root / "roads" / "collection.json", set_type)
    findings = findings_for(validate(root), "PTL-LNK-003")
    assert len(findings) == 1
    assert "expected 'application/geo+json'" in findings[0].message


def _absolutize_child(d: dict) -> None:
    for link in d["links"]:
        if link["rel"] == "child":
            link["href"] = "https://example.org/roads/collection.json"


def _add_root_self(d: dict) -> None:
    d["links"].append(
        {
            "rel": "self",
            "href": "https://example.org/catalog.json",
            "type": "application/json",
        }
    )


def test_absolute_child_link_resolves_through_root_self(catalog: CatalogBuilder) -> None:
    # The root self link names the published base (PORTO-CORE-081), so an
    # absolute child href under it maps onto the tree and resolves normally.
    catalog.collection("roads")
    root = catalog.write()

    def absolutize(d: dict[str, Any]) -> None:
        _add_root_self(d)
        _absolutize_child(d)

    mutate_json(root / "catalog.json", absolutize)
    report = validate(root)
    assert findings_for(report, "PTL-LNK-002") == []
    assert findings_for(report, "PTL-LNK-006") == []


def test_absolute_dangling_child_link_reported_through_root_self(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def dangle(d: dict[str, Any]) -> None:
        _add_root_self(d)
        for link in d["links"]:
            if link["rel"] == "child":
                link["href"] = "https://example.org/gone/collection.json"

    mutate_json(root / "catalog.json", dangle)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "does not resolve" in findings[0].message


def test_absolute_child_link_without_root_self_is_not_judged(
    catalog: CatalogBuilder,
) -> None:
    # Without a published base the validator cannot say what the URL points
    # at, so it reports nothing rather than guess a missing child link.
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(root / "catalog.json", _absolutize_child)
    report = validate(root)
    assert findings_for(report, "PTL-LNK-002") == []
    assert findings_for(report, "PTL-LNK-006") == []


_TIFF = "image/tiff; application=geotiff"


@pytest.mark.parametrize(
    ("link", "count"),
    [
        ({"href": "./x.tif", "type": _TIFF}, 0),
        ({"href": "./x", "type": "application/vnd.apache.parquet; version=2"}, 1),
        ({"href": "./x.zarr/", "type": "application/vnd.zarr; version=3"}, 0),
        ({"href": "./x.zarr/zarr.json", "type": "application/json"}, 0),
        ({"href": "./x.parquet", "type": "application/x-parquet"}, 0),
        ({"href": "./y.tif", "type": "image/tif"}, 0),
        ({"href": "./X.GPKG?v=1"}, 1),
        ({"href": "./x.copc.laz", "type": "application/octet-stream"}, 1),
        ({"href": "./x.zip"}, 1),
        ({"href": "./x.csv"}, 1),
        ({"href": "./x.parquet", "type": "text/html"}, 0),
        ({"href": "./roads"}, 0),
        ({"href": "./roads/"}, 0),
        ({"href": "./"}, 0),
        ({"href": "../"}, 1),
        ({"href": "./gone/"}, 1),
        ({"href": "./README.md/"}, 1),
    ],
    ids=lambda value: str(value.get("href")) if isinstance(value, dict) else None,
)
def test_a_link_to_data_or_to_a_directory(
    catalog: CatalogBuilder, link: dict[str, Any], count: int
) -> None:
    """The .gitignore of the builder decides, whatever type the link declares."""
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(root / "catalog.json", lambda d: d["links"].append({"rel": "about", **link}))
    assert len(findings_for(validate(root), "PTL-LNK-006")) == count


def test_many_broken_guide_links_read_the_links_once(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = catalog.write()
    broken = [
        {"rel": "describedby", "href": f"./{i}.md", "type": "text/markdown"} for i in range(9)
    ]
    mutate_json(root / "catalog.json", lambda d: d["links"].extend(broken))
    calls: list[str] = []
    gaps = sidecar_link_gaps

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["rel"])
        return gaps(*args, **kwargs)

    monkeypatch.setattr(links, "sidecar_link_gaps", counted)
    assert len(findings_for(validate(root), "PTL-LNK-006")) == 9
    assert calls == ["describedby"]


def test_a_data_link_that_leaves_the_catalog_is_reported(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    link = {"rel": "derived", "href": "../x.parquet", "type": "application/vnd.apache.parquet"}
    mutate_json(root / "catalog.json", lambda d: d["links"].append(link))
    assert len(findings_for(validate(root), "PTL-LNK-006")) == 1


@pytest.mark.parametrize("rel", ["license", "child"])
def test_an_absent_file_is_reported_without_its_signature(
    catalog: CatalogBuilder, rel: str
) -> None:
    root = catalog.write()
    link = {"rel": rel, "href": "./gone.pdf?sig=secret"}
    mutate_json(root / "catalog.json", lambda d: d["links"].append(link))
    [finding] = findings_for(validate(root), "PTL-LNK-006")
    assert "'./gone.pdf'" in finding.message
    assert "secret" not in str(finding.to_dict())


def test_structural_link_without_href(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def strip_href(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "child":
                link.pop("href")

    mutate_json(root / "catalog.json", strip_href)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "has no href" in findings[0].message


def test_self_link_is_accepted(catalog: CatalogBuilder) -> None:
    # PORTO-CORE-034 is retired; the spec takes no position on self links,
    # and PORTO-CORE-081 recommends one on a published root catalog.
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {
                "rel": "self",
                "href": "https://example.org/catalog.json",
                "type": "application/json",
            }
        ),
    )
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["links"].append(
            {
                "rel": "self",
                "href": "https://example.org/roads/collection.json",
                "type": "application/json",
            }
        ),
    )
    assert validate(root).passed


def test_dangling_child_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def dangle(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "child":
                link["href"] = "./missing/collection.json"

    mutate_json(root / "catalog.json", dangle)
    report = validate(root)
    findings = findings_for(report, "PTL-LNK-006")
    assert len(findings) == 1
    assert "does not resolve to any file" in findings[0].message
    # the on-disk collection is now unlinked too
    assert len(findings_for(report, "PTL-LNK-002")) == 1


def test_child_link_to_non_stac_file(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def retarget(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "child":
                link["href"] = "./README.md"

    mutate_json(root / "catalog.json", retarget)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "not a recognizable STAC object" in findings[0].message


def test_root_link_to_wrong_object(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()

    def retarget(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "root":
                link["href"] = "../collection.json"

    mutate_json(root / "roads" / "roads-2024" / "roads-2024.json", retarget)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "root catalog" in findings[0].message


def test_child_link_to_item_is_wrong_kind(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()

    def retarget(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "item":
                link["rel"] = "child"

    mutate_json(root / "roads" / "collection.json", retarget)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "catalog or collection" in findings[0].message


def test_escape_of_catalog_root_is_dangling(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def escape(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "root":
                link["href"] = "../../elsewhere/catalog.json"

    mutate_json(root / "catalog.json", escape)
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "does not resolve" in findings[0].message


def test_clean_catalog_has_no_link_findings(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    report = validate(catalog.write())
    assert not rule_ids(report) & {
        "PTL-LNK-001",
        "PTL-LNK-002",
        "PTL-LNK-003",
        "PTL-LNK-006",
    }


def test_collection_link_across_organizing_catalog(catalog: CatalogBuilder) -> None:
    # A catalog below a collection organizes its items: the item's parent is that
    # catalog, and its collection link points two levels up. Both are correct.
    root = write_organizing_catalog_layout(catalog, "../../collection.json")
    assert findings_for(validate(root), "PTL-LNK-006") == []


def test_collection_link_equal_to_direct_parent(catalog: CatalogBuilder) -> None:
    # the flat layout, where the enclosing collection is also the direct parent
    catalog.collection("roads").item("roads-2024")
    assert findings_for(validate(catalog.write()), "PTL-LNK-006") == []


def test_collection_link_to_non_collection(catalog: CatalogBuilder) -> None:
    # pointing at the organizing catalog rather than the collection
    root = write_organizing_catalog_layout(catalog, "../catalog.json")
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "enclosing collection" in findings[0].message
    assert findings[0].path == "roads/2024/roads-2024/roads-2024.json"


def test_collection_link_to_unrelated_collection(catalog: CatalogBuilder) -> None:
    # a real collection that does not enclose the item is still the wrong target
    catalog.collection("rivers")
    root = write_organizing_catalog_layout(catalog, "../../../rivers/collection.json")
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert "roads/collection.json" in findings[0].message


def test_structural_link_with_no_type_field(catalog: CatalogBuilder) -> None:
    # regression guard for the golden-catalog audit's claim 12: a structural
    # link that omits "type" entirely must be flagged, not silently passed
    catalog.collection("roads")
    root = catalog.write()

    def drop_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "child":
                del link["type"]

    mutate_json(root / "catalog.json", drop_type)
    findings = findings_for(validate(root), "PTL-LNK-003")
    assert len(findings) == 1
    assert "has type None" in findings[0].message


# --------------------------------------------------------------- catalog logo


def _add_icon(root, **fields):
    """Put a rel:'icon' link with the given fields on the root catalog."""
    mutate_json(root / "catalog.json", lambda d: d["links"].append({"rel": "icon", **fields}))


def test_icon_link_with_displayable_type_is_clean(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.png", type="image/png", title="Demo Org")
    report = validate(root)
    assert findings_for(report, "PTL-LNK-007") == []
    assert findings_for(report, "PTL-LNK-008") == []
    assert findings_for(report, "PTL-LNK-009") == []


def test_icon_link_without_type(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.png", title="Demo Org")
    findings = findings_for(validate(root), "PTL-LNK-007")
    assert len(findings) == 1
    assert "declares no type" in findings[0].message
    assert findings[0].path == "catalog.json"


def test_icon_link_with_undisplayable_type(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.pdf", type="application/pdf", title="Demo Org")
    findings = findings_for(validate(root), "PTL-LNK-007")
    assert len(findings) == 1
    assert "no browser renders" in findings[0].message


def test_an_href_with_a_lone_surrogate_hides_no_missing_child_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def break_child(data: dict[str, Any]) -> None:
        data["links"][-1]["href"] = "./\ud800.json"

    mutate_json(root / "catalog.json", break_child)
    assert {f.rule_id for f in validate(root, options=_METADATA).findings} == {
        "PTL-LNK-002",
        "PTL-LNK-006",
    }


def test_icon_link_with_a_type_that_is_not_a_string(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="https://example.org/logo.png", type={"a": 1}, title="Demo Org")
    findings = validate(root, options=_METADATA).findings
    assert {(f.rule_id, f.json_pointer) for f in findings} == {
        ("PTL-LNK-007", "/links/4/type"),
        ("PTL-LNK-009", "/links/4/href"),
        ("PTL-STR-001", "/links/4/type"),
    }


def test_icon_link_accepts_svg(catalog: CatalogBuilder) -> None:
    # stac-js drops SVG, but the spec lists it, so the validator must not.
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.svg", type="image/svg+xml", title="Demo Org")
    assert findings_for(validate(root), "PTL-LNK-007") == []


def test_icon_link_without_title_warns(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.png", type="image/png")
    findings = findings_for(validate(root), "PTL-LNK-008")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING


def test_icon_link_with_blank_title_warns(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="./_assets/logo.png", type="image/png", title="   ")
    assert len(findings_for(validate(root), "PTL-LNK-008")) == 1


def test_icon_link_with_absolute_href_warns(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, href="https://example.org/logo.png", type="image/png", title="Demo Org")
    findings = findings_for(validate(root), "PTL-LNK-009")
    assert len(findings) == 1
    assert findings[0].severity is Severity.WARNING
    assert "should be relative" in findings[0].message


def test_icon_link_without_href_warns(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _add_icon(root, type="image/png", title="Demo Org")
    findings = findings_for(validate(root), "PTL-LNK-009")
    assert len(findings) == 1
    assert "has no href" in findings[0].message


def test_catalog_without_icon_link_is_clean(catalog: CatalogBuilder) -> None:
    # The logo is optional; its absence is never a finding.
    catalog.collection("roads")
    report = validate(catalog.write())
    assert findings_for(report, "PTL-LNK-007") == []
    assert findings_for(report, "PTL-LNK-008") == []
    assert findings_for(report, "PTL-LNK-009") == []


def test_icon_link_on_a_collection_is_checked(catalog: CatalogBuilder) -> None:
    # core.md scopes publishing to the root, but STAC Browser renders per-entity
    # icons, so an icon found elsewhere is held to the same media-type rule.
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["links"].append(
            {"rel": "icon", "href": "./logo.pdf", "type": "application/pdf", "title": "Roads"}
        ),
    )
    findings = findings_for(validate(root), "PTL-LNK-007")
    assert len(findings) == 1
    assert findings[0].path == "roads/collection.json"


def test_translation_root_needs_no_parent_link(catalog: CatalogBuilder) -> None:
    """core.md, Alternate-Language Trees: each tree keeps its own root catalog."""
    report = validate(write_language_trees(catalog))
    assert findings_for(report, "PTL-LNK-001") == []


def test_catalog_needs_no_child_link_to_a_translation(catalog: CatalogBuilder) -> None:
    """The translation is joined by an alternate link, so it is not a child."""
    report = validate(write_language_trees(catalog))
    assert findings_for(report, "PTL-LNK-002") == []


def test_root_links_inside_a_translation_point_at_its_own_root(
    catalog: CatalogBuilder,
) -> None:
    report = validate(write_language_trees(catalog))
    assert findings_for(report, "PTL-LNK-006") == []


def test_root_link_inside_a_translation_may_not_point_at_the_primary_root(
    catalog: CatalogBuilder,
) -> None:
    root = write_language_trees(catalog)
    mutate_json(
        root / "ro" / "roads" / "collection.json",
        lambda d: d["links"].__setitem__(
            0, {"rel": "root", "href": "../../catalog.json", "type": "application/json"}
        ),
    )
    findings = findings_for(validate(root), "PTL-LNK-006")
    assert len(findings) == 1
    assert findings[0].path == "ro/roads/collection.json"
    assert "root catalog" in findings[0].message


def test_child_link_into_a_translation_is_reported(catalog: CatalogBuilder) -> None:
    """Linking the translation as a child puts the same data in the tree twice."""
    root = write_language_trees(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {
                "rel": "child",
                "href": "./ro/catalog.json",
                "type": "application/json",
                "title": "Romanian",
            }
        ),
    )
    findings = findings_for(validate(root), "PTL-LNK-010")
    assert len(findings) == 1
    assert findings[0].path == "catalog.json"
    assert "ro/catalog.json" in findings[0].message
    assert "(ro)" in findings[0].message
    assert findings[0].fix_hint is not None


def test_a_translation_linking_source_items_is_left_to_link_resolution(
    catalog: CatalogBuilder,
) -> None:
    """An item link back into the source tree fails PTL-LNK-006, not PTL-LNK-010."""
    catalog.collection("roads").item("roads-2024")
    root = write_language_trees(catalog, collection_id="rivers")
    mutate_json(
        root / "ro" / "rivers" / "collection.json",
        lambda d: d["links"].append(
            {
                "rel": "item",
                "href": "../../roads/roads-2024/roads-2024.json",
                "type": "application/geo+json",
                "title": "Drumuri 2024",
                "hreflang": "en",
            }
        ),
    )
    report = validate(root)
    assert findings_for(report, "PTL-LNK-010") == []
    (finding,) = findings_for(report, "PTL-LNK-006")
    assert finding.path == "ro/rivers/collection.json"
    assert "must point to an item contained by this object" in finding.message


def test_a_catalog_without_translations_reports_no_language_findings(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads")
    assert findings_for(validate(catalog.write()), "PTL-LNK-010") == []


def test_a_broken_child_link_is_left_to_the_rules_that_own_it(catalog: CatalogBuilder) -> None:
    """PTL-LNK-010 reads the target, so a link with no readable target is not its business."""
    root = write_language_trees(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].extend(
            [
                {"rel": "child", "href": 7, "type": "application/json", "title": "Numeric"},
                {
                    "rel": "child",
                    "href": "./gone/catalog.json",
                    "type": "application/json",
                    "title": "Missing",
                },
            ]
        ),
    )
    report = validate(root)
    assert findings_for(report, "PTL-LNK-010") == []
    assert "PTL-LNK-006" in rule_ids(report)


# --- a directory with both catalog.json and collection.json ------------------


def _shared_directory(catalog: CatalogBuilder) -> Path:
    """A collection with one item, and a catalog.json beside its collection.json."""
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    return root


def _link_child(catalog_json: Path, href: str) -> None:
    title = json.loads((catalog_json.parent / href).read_text(encoding="utf-8"))["title"]
    link = {"rel": "child", "href": href, "type": "application/json", "title": title}
    mutate_json(catalog_json, lambda data: data["links"].append(link))


@pytest.mark.parametrize("organized", [False, True], ids=["items", "organizing-catalog"])
def test_a_collection_beside_a_catalog_keeps_its_items(
    catalog: CatalogBuilder, organized: bool
) -> None:
    """The items, and a catalog that organizes them, belong to the collection of the directory."""
    root = _shared_directory(catalog)
    if organized:
        nest_items_under_organizing_catalog(root, root / "roads")
    structural = ("PTL-LNK-", "PTL-COL-")
    assert [f for f in validate(root).findings if f.rule_id.startswith(structural)] == []


def test_a_file_that_is_not_stac_beside_a_catalog_takes_no_items(catalog: CatalogBuilder) -> None:
    """The organizing catalog keeps its items, so a clean catalog stays clean."""
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()
    organizing = nest_items_under_organizing_catalog(root, root / "roads")
    before = validate(root).findings
    (organizing / "collection.json").write_text('{"foo": 1}', encoding="utf-8")
    assert validate(root).findings == before
    assert not [f for f in before if f.rule_id.startswith("PTL-LNK-")]


@pytest.mark.parametrize("group", ["", "group/"], ids=["direct", "below-a-catalog"])
def test_a_collection_beside_a_catalog_does_not_hide_a_nested_one(
    catalog: CatalogBuilder, group: str
) -> None:
    """The catalog links the nested collection, so only the nesting itself is wrong."""
    root = _shared_directory(catalog)
    if group:
        built = CatalogBuilder(root / "roads" / "group", "group", depth=2)
        built.collection("nested").item("nested-2024")  # so that "group" holds an item too
        built.write()
        _link_child(root / "roads" / "catalog.json", "./group/catalog.json")
    else:
        CollectionBuilder("nested", 1, "Nested").write(root / "roads" / "nested")
        _link_child(root / "roads" / "catalog.json", "./nested/collection.json")
    findings = validate(root, options=_METADATA).findings
    assert [(f.rule_id, f.path) for f in findings] == [
        ("PTL-COL-002", f"roads/{group}nested/collection.json")
    ]
    assert "inside collection 'roads'" in findings[0].message


def test_an_item_linked_from_the_catalog_beside_its_collection(catalog: CatalogBuilder) -> None:
    """Links that give the item to the catalog are wrong at both ends, and the collection's is missing."""
    root = _shared_directory(catalog)
    moved: list[dict[str, Any]] = []

    def drop_item(data: dict[str, Any]) -> None:
        moved.append(data["links"].pop())

    mutate_json(root / "roads" / "collection.json", drop_item)
    mutate_json(root / "roads" / "catalog.json", lambda data: data["links"].append(moved[0]))
    mutate_json(
        root / "roads" / "roads-2024" / "roads-2024.json",
        lambda data: data["links"][1].update(href="../catalog.json"),
    )
    assert {(f.rule_id, f.path) for f in validate(root, options=_METADATA).findings} == {
        ("PTL-LNK-002", "roads/collection.json"),
        ("PTL-LNK-006", "roads/catalog.json"),
        ("PTL-LNK-006", "roads/roads-2024/roads-2024.json"),
    }


def _link_root(root: Path, **link: Any) -> None:
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))


def test_a_link_to_a_file_in_a_hidden_directory_says_why(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / ".assets").mkdir()
    (root / ".assets" / "terms.txt").write_text("Terms.", encoding="utf-8")
    _link_root(root, rel="license", href="./.assets/terms.txt")
    [finding] = validate(root).findings
    assert (finding.rule_id, finding.severity) == ("PTL-LNK-006", Severity.ERROR)
    assert finding.message == (
        "link rel:'license' href './.assets/terms.txt' names a file in a hidden directory,"
        " which rashid does not read"
    )
    assert "does not start with '.'" in str(finding.fix_hint)


@pytest.mark.parametrize("name", ["catalog.json", "collection.json"])
def test_a_linked_object_with_a_wrong_type_is_reported(catalog: CatalogBuilder, name: str) -> None:
    """A translation root with a wrong type is in no tree, so only its link can show the fault."""
    root = catalog.write()
    (root / "ro").mkdir()
    (root / "ro" / name).write_text('{"type": "catalog"}', encoding="utf-8")
    _link_root(root, rel="alternate", href=f"./ro/{name}", type="application/json")
    [finding] = validate(root).findings
    assert finding.rule_id == "PTL-LNK-006"
    assert "not a recognizable STAC object" in finding.message


def test_a_linked_object_that_does_not_parse_is_reported_once(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / "ro").mkdir()
    (root / "ro" / "catalog.json").write_text("{", encoding="utf-8")
    _link_root(root, rel="alternate", href="./ro/catalog.json", type="application/json")
    assert [f.rule_id for f in validate(root).findings] == ["PTL-GEN-001"]


@pytest.mark.parametrize("name", ["AGENTS.md", "README.md"])
def test_an_absent_sidecar_link_is_not_reported_twice(catalog: CatalogBuilder, name: str) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / name).unlink()
    rules = {f.rule_id for f in validate(root, options=_METADATA).findings}
    link_rule = "PTL-FIL-002" if name == "AGENTS.md" else "PTL-FIL-003"
    assert rules == {"PTL-FIL-001", link_rule}


@pytest.mark.parametrize(("rel", "href"), [("license", "#terms"), ([], "./gone.txt")])
def test_a_link_that_names_no_other_file_is_skipped(
    catalog: CatalogBuilder, rel: Any, href: str
) -> None:
    """A fragment names the document itself, and the schema pass reports a rel that is a list."""
    root = catalog.write()
    _link_root(root, rel=rel, href=href)
    assert findings_for(validate(root), "PTL-LNK-006") == []


def test_an_absent_version_is_reported_whatever_its_media_type(catalog: CatalogBuilder) -> None:
    """A version is a STAC object, so its file is not one that git leaves out."""
    root = catalog.write()
    parquet = "application/vnd.apache.parquet"
    _link_root(root, rel="successor-version", href="./v2/catalog.json", type=parquet)
    assert [f.rule_id for f in validate(root).findings] == ["PTL-LNK-006"]


def test_a_version_link_to_a_wrong_type_is_reported_once(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / "v2").mkdir()
    (root / "v2" / "catalog.json").write_text('{"type": "catalog"}', encoding="utf-8")
    _link_root(root, rel="latest-version", href="./v2/catalog.json", type="application/json")
    assert [f.rule_id for f in validate(root).findings] == ["PTL-VER-001"]


@pytest.mark.parametrize(
    ("href", "count"),
    [
        ("./data.zarr/../guide.md", 1),
        ("./data%2Eparquet", 0),
        ("./a.zarr/b/c", 0),
        ("./x.md?f=a.parquet", 1),
    ],
)
def test_the_resolved_path_says_if_a_link_names_data(
    catalog: CatalogBuilder, href: str, count: int
) -> None:
    root = catalog.write()
    _add_link(root / "catalog.json", {"rel": "about", "href": href})
    assert len(findings_for(validate(root), "PTL-LNK-006")) == count


@pytest.mark.parametrize("end", ["/", "%2F", "/."])
@pytest.mark.parametrize("rel", ["child", "latest-version", "about"])
def test_a_link_to_an_object_with_a_last_slash_is_broken(
    catalog: CatalogBuilder, rel: str, end: str
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    link = {"rel": rel, "href": f"./roads/collection.json{end}", "type": "application/json"}
    _add_link(root / "catalog.json", link)
    [finding] = findings_for(validate(root), "PTL-LNK-006")
    assert "does not resolve to any file" in finding.message


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
@pytest.mark.parametrize(
    ("target", "broken"),
    [("README.md", False), ("../logo.png", False), ("gone.png", True), ("logo.png", True)],
)
def test_a_link_to_a_symlink_needs_its_target(tmp_path: Path, target: str, *, broken: bool) -> None:
    """An upload follows a symlink, also to a file outside the catalog."""
    (tmp_path / "logo.png").write_bytes(b"")
    root = CatalogBuilder(tmp_path / "catalog").write()
    (root / "logo.png").symlink_to(target)
    _add_link(root / "catalog.json", {"rel": "about", "href": "./logo.png"})
    messages = [f.message for f in findings_for(validate(root), "PTL-LNK-006")]
    wrong = "link rel:'about' href './logo.png' names a symlink to no file"
    assert messages == ([wrong] if broken else [])


@pytest.mark.skipif(sys.platform == "win32", reason="the directory name has a percent sign")
def test_a_directory_name_with_an_encoded_slash_is_one_directory(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads").rename(root / "a%2Fb")
    _repoint(root / "catalog.json", "child", "./a%252Fb/collection.json")
    _add_link(root / "a%2Fb" / "collection.json", {"rel": "about", "href": "../"})
    _add_link(root / "a%2Fb" / "collection.json", {"rel": "license", "href": "../../"})
    [finding] = findings_for(validate(root), "PTL-LNK-006")
    assert "'../../'" in finding.message


def _add_link(path: Path, link: dict[str, Any]) -> None:
    mutate_json(path, lambda data: data["links"].append(link))


def _repoint(path: Path, rel: str, href: str) -> None:
    mutate_json(
        path, lambda data: next(k for k in data["links"] if k["rel"] == rel).update(href=href)
    )


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
@pytest.mark.parametrize("href", ["./docs/", "./docs/a.html"])
@pytest.mark.parametrize("inside", [True, False])
def test_a_link_through_a_directory_symlink(tmp_path: Path, href: str, inside: bool) -> None:
    root = CatalogBuilder(tmp_path / "catalog").write()
    real = (root if inside else tmp_path) / "site"
    real.mkdir()
    (real / "a.html").write_text("x", encoding="utf-8")
    (root / "docs").symlink_to(real, target_is_directory=True)
    _add_link(root / "catalog.json", {"rel": "about", "href": href})
    assert findings_for(validate(root), "PTL-LNK-006") == []


def test_a_link_with_a_very_long_name_is_reported(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    _add_link(root / "catalog.json", {"rel": "about", "href": f"./{'x' * 300}.html"})
    assert len(findings_for(validate(root), "PTL-LNK-006")) == 1


def test_many_absolute_links_read_the_self_link_once(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a self link, each read goes through every link of the root."""
    root = catalog.write()
    for index in range(50):
        href = f"https://data.example.org/{index}/collection.json"
        link = {"rel": "child", "href": href, "type": "application/json", "title": "Roads"}
        _add_link(root / "catalog.json", link)
    reads: list[object] = []

    def counted(node: Node | None) -> str | None:
        reads.append(node)
        return self_link_base(node)

    monkeypatch.setattr("rashid_core.catalog.self_link_base", counted)
    validate(root, options=ValidationOptions(data=False))
    assert len(reads) < 10


@pytest.mark.parametrize("parsed", [True, False])
def test_a_group_with_items_and_a_failed_collection_can_belong_to_the_failed_catalog(
    catalog: CatalogBuilder, parsed: bool
) -> None:
    catalog.collection("roads").item("seg")
    catalog.subcatalog("roads/2024")
    root = catalog.write()
    roads = root / "roads"
    (roads / "seg").rename(roads / "2024" / "seg")
    (roads / "catalog.json").write_text("{", encoding="utf-8")
    mutate_json(roads / "collection.json", lambda data: data.update(links=[]))
    if not parsed:
        (roads / "2024" / "x").mkdir()
        (roads / "2024" / "x" / "collection.json").write_text("{", encoding="utf-8")
    found = [f.message for f in findings_for(validate(root), "PTL-LNK-002")]
    missing = "contained object 'roads/2024/catalog.json' has no child link"
    assert (missing in found) is parsed


@pytest.mark.parametrize("mark", ["#", "?"])
@pytest.mark.parametrize("rel", ["child", "about"])
def test_a_mark_in_a_file_name_is_explained(catalog: CatalogBuilder, mark: str, rel: str) -> None:
    """An unescaped # or ? ends the path, so the shown part alone looks like another fault."""
    root = catalog.write()
    links = [{"rel": rel, "href": f"./{name}", "title": "T"} for name in (f"r{mark}1/a.json", "s")]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    found = findings_for(validate(root, options=_METADATA), "PTL-LNK-006")
    assert [f.message for f in found] == [
        f"link rel:'{rel}' href './r' does not resolve to any file; a part of the href is not shown",
        f"link rel:'{rel}' href './s' does not resolve to any file",
    ]


@pytest.mark.parametrize("prefix", ["./", PUBLISHED_BASE])
def test_a_published_root_can_name_its_translation_by_url(tmp_path: Path, prefix: str) -> None:
    builder = CatalogBuilder(tmp_path / "catalog", self_base=PUBLISHED_BASE)
    builder.collection("roads")
    root = builder.write()
    language_tree(root)

    def spell(data: dict[str, Any]) -> None:
        alternate = next(link for link in data["links"] if link["rel"] == "alternate")
        alternate["href"] = f"{prefix}{LANGUAGE_DIR}/catalog.json"

    mutate_json(root / "catalog.json", spell)
    assert [f for f in validate(root).findings if f.severity is Severity.ERROR] == []

    child = {
        "rel": "child",
        "href": f"{prefix}{LANGUAGE_DIR}/catalog.json",
        "type": "application/json",
        "title": "Romanian",
    }
    mutate_json(root / "catalog.json", lambda data: data["links"].insert(0, child))
    (finding,) = findings_for(validate(root), "PTL-LNK-010")
    assert finding.json_pointer == "/links/0"
