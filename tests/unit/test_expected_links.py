"""Structural links generated for fixers agree with metadata validation."""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core._href import relative_href
from rashid_core.api import STRUCTURAL_RELS, CatalogGraph, expected_links
from rashid_core.model import Severity
from rashid_core.rules.links import RequiredLinksRule, StructuralLinkTypeRule
from tests.conftest import (
    CatalogBuilder,
    keep_data_out_of_git,
    mutate_json,
    write_language_trees,
    write_organizing_catalog_layout,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("tree", ["reference", "languages", "encoded"])
def test_rebuild_structural_links(catalog: CatalogBuilder, tmp_path: Path, tree: str) -> None:
    if tree == "reference":
        source = Path(__file__).parents[1] / "fixtures" / "reference-catalog"
        root = shutil.copytree(source, tmp_path / "reference")
        keep_data_out_of_git(root)
    elif tree == "languages":
        root = write_language_trees(catalog)
    else:
        # Windows does not allow a colon in a directory name.
        colon = () if sys.platform == "win32" else ("a:b",)
        for directory in ("my roads", "my %20 roads", "東京", *colon):
            catalog.collection(directory).item("été 2024")
        root = catalog.write()
        # Start with valid URI references so the baseline cannot hide encoding failures.
        for path in root.rglob("*.json"):
            mutate_json(
                path,
                lambda data: [
                    link.update(href=quote(link["href"], safe="/")) for link in data["links"]
                ],
            )

    options = ValidationOptions(structural=False, extensions=False, data=False)

    def findings() -> list[str]:
        return [
            finding.rule_id
            for finding in validate(root, options=options).findings
            if finding.rule_id.startswith(("PTL-LNK", "PTL-FIL"))
        ]

    assert not findings()
    graph = CatalogGraph.load(root)
    generated = {node.path: expected_links(graph, node) for node in graph.iter()}
    for node in graph.iter():
        node.data["links"] = [
            link for link in node.data["links"] if link.get("rel") not in STRUCTURAL_RELS
        ]
        node.abs_path.write_text(json.dumps(node.data), encoding="utf-8")
    # Reload after removing links: alternate links alone must identify the language trees.
    graph = CatalogGraph.load(root)
    for node in graph.iter():
        links = expected_links(graph, node)
        assert [(link.rel, link.href, link.type) for link in links] == [
            (link.rel, link.href, link.type) for link in generated[node.path]
        ]
        for link in links:
            assert graph.resolve_structural_link(node, link.href) == (True, link.target)
            assert graph.language_root_of(link.target) is graph.language_root_of(node)
            node.data["links"].append({"rel": link.rel, "href": link.href, "type": link.type})
        node.abs_path.write_text(json.dumps(node.data), encoding="utf-8")
    assert not findings()


def test_expected_ancestors_and_media_types(catalog: CatalogBuilder) -> None:
    root = write_organizing_catalog_layout(catalog, "../../collection.json")
    graph = CatalogGraph.load(root)
    item = next(graph.iter("item"))
    links = expected_links(graph, item)
    assert [(link.rel, str(link.target.path), link.href, link.type) for link in links] == [
        ("root", "catalog.json", "../../../catalog.json", "application/json"),
        ("parent", "roads/2024/catalog.json", "../catalog.json", "application/json"),
        ("collection", "roads/collection.json", "../../collection.json", "application/json"),
    ]
    with pytest.raises(FrozenInstanceError):
        links[0].rel = "parent"  # type: ignore[misc]  # asserts the dataclass is frozen


def test_missing_targets_do_not_hide_required_links(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("road-2024")
    root = catalog.write()
    (root / "catalog.json").unlink()
    (root / "roads" / "collection.json").unlink()
    graph = CatalogGraph.load(root)
    item = next(graph.iter("item"))
    item.data["links"] = []
    assert expected_links(graph, item) == ()
    assert [finding.message for finding in RequiredLinksRule().check(item, graph)] == [
        "missing required structural link rel:'root'",
        "missing required structural link rel:'parent'",
        "item is not in a collection: missing required structural link rel:'collection'",
    ]
    item.data["links"] = [{"rel": "item", "href": "./road-2024.json"}]
    assert [finding.message for finding in StructuralLinkTypeRule().check(item, graph)] == [
        "link rel:'item' has type None, expected 'application/geo+json'"
    ]


def test_missing_item_collection_link_names_the_defect(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("a")
    graph = CatalogGraph.load(catalog.write())
    item = next(graph.iter("item"))
    item.data["links"] = [link for link in item.data["links"] if link["rel"] != "collection"]
    (finding,) = RequiredLinksRule().check(item, graph)
    assert finding.message == (
        "item is not in a collection: missing required structural link rel:'collection'"
    )
    assert finding.rule_id == "PTL-LNK-001"
    assert finding.severity is Severity.ERROR
    assert finding.json_pointer == "/links"
    assert finding.fix_hint == (
        "add a rel:'collection' link to links, with a relative href to"
        " the item's enclosing collection.json and type application/json"
    )


def test_mirror_paths_are_not_encoded_twice(catalog: CatalogBuilder) -> None:
    catalog.collection("my%20roads").item("%C3%A9t%C3%A9")
    graph = CatalogGraph.load(catalog.write())
    graph.base_url = "https://example.org/"
    assert graph.root is not None
    child = next(link for link in expected_links(graph, graph.root) if link.rel == "child")
    assert child.href == "./my%20roads/collection.json"
    assert graph.resolve_link(graph.root, child.href) is child.target
    child.target.kind = "unknown"
    assert expected_links(graph, child.target) == ()
    assert child.target.path == PurePosixPath("my%20roads/collection.json")
    child.target.path = PurePosixPath("a%3Db/collection.json")
    assert graph.href_path(child.target) == child.target.path


@pytest.mark.parametrize("contents", ['{"note": "not STAC"}', "invalid JSON"])
def test_rebuild_ignores_unknown_children(catalog: CatalogBuilder, contents: str) -> None:
    root = catalog.write()
    misc = root / "misc" / "catalog.json"
    misc.parent.mkdir()
    misc.write_text(contents, encoding="utf-8")
    graph = CatalogGraph.load(root)
    assert graph.root is not None
    node = graph.root
    node.data["links"] = [
        {"rel": link.rel, "href": link.href, "type": link.type}
        for link in expected_links(graph, node)
    ]
    node.abs_path.write_text(json.dumps(node.data), encoding="utf-8")
    findings = validate(root).findings
    assert not [
        finding for finding in findings if finding.rule_id in ("PTL-LNK-002", "PTL-LNK-006")
    ]


def test_hive_partition_href_keeps_literal_equals(catalog: CatalogBuilder) -> None:
    catalog.collection("tiles").item("quadkey_prefix=00")
    graph = CatalogGraph.load(catalog.write())
    collection = next(graph.iter("collection"))
    item = next(link for link in expected_links(graph, collection) if link.rel == "item")
    assert item.href == "./quadkey_prefix=00/quadkey_prefix=00.json"


@pytest.mark.parametrize(
    ("name", "spelling"),
    [
        *((f"a{char}b", f"a{char}b") for char in "!$&'()*+,;=:@"),
        ("a b", "a%20b"),
        ("a#b", "a%23b"),
        ("a?b", "a%3Fb"),
        ("a%b", "a%25b"),
        ("été", "%C3%A9t%C3%A9"),
    ],
)
def test_href_path_encodes_only_non_pchar(
    catalog: CatalogBuilder, name: str, spelling: str
) -> None:
    graph = CatalogGraph.load(catalog.write())
    assert graph.root is not None
    graph.root.path = PurePosixPath(f"{name}/catalog.json")
    assert graph.href_path(graph.root) == PurePosixPath(f"{spelling}/catalog.json")


@pytest.mark.parametrize(
    ("source", "href"),
    [("catalog.json", "./a:b/collection.json"), ("x/catalog.json", "../a:b/collection.json")],
)
def test_colon_segment_href_stays_relative(catalog: CatalogBuilder, source: str, href: str) -> None:
    graph = CatalogGraph.load(catalog.write())
    assert graph.root is not None
    graph.root.path = PurePosixPath("a:b/collection.json")
    target = str(graph.href_path(graph.root))
    assert relative_href(source, target) == href


def test_encoded_and_literal_equals_resolve_alike(catalog: CatalogBuilder) -> None:
    catalog.collection("tiles").item("quadkey_prefix=00")
    root = catalog.write()
    options = ValidationOptions(structural=False, extensions=False, data=False)
    collection_path = root / "tiles" / "collection.json"
    for spelling in ("quadkey_prefix=00", "quadkey_prefix%3D00"):
        href = f"./{spelling}/{spelling}.json"
        data = json.loads(collection_path.read_text(encoding="utf-8"))
        for link in data["links"]:
            if link["rel"] == "item":
                link["href"] = href
        collection_path.write_text(json.dumps(data), encoding="utf-8")
        graph = CatalogGraph.load(root)
        collection = next(graph.iter("collection"))
        item = next(graph.iter("item"))
        assert graph.resolve_structural_link(collection, href) == (True, item)
        assert not [
            finding.rule_id
            for finding in validate(root, options=options).findings
            if finding.rule_id.startswith(("PTL-LNK", "PTL-FIL"))
        ]
