"""Invariants of containment over arbitrary trees, valid or not."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Kind, Node

pytestmark = pytest.mark.integration

_CATALOG = {"type": "Catalog"}
#: A root catalog that makes the tree below ``a`` a translation when ``a`` has a catalog.
_TRANSLATED = {
    "type": "Catalog",
    "links": [{"rel": "alternate", "href": "./a/catalog.json", "type": "application/json"}],
}
_COLLECTION = {"type": "Collection"}
#: The kinds that decide whether a catalog organizes items.
_HELD: tuple[Kind, ...] = ("item", "collection")
_ITEM = {"type": "Feature", "stac_version": "1.1.0"}
#: A document whose type is wrong, and one whose top-level value is no object.
_UNREADABLE = ({"type": "collection"}, None)


@st.composite
def _graphs(draw: st.DrawFn) -> CatalogGraph:
    """A tree of up to eight directories, each with any mix of containers and items.

    A catalog.json or collection.json can also hold the other container, or an item.
    """
    names = st.lists(st.sampled_from("ab"), max_size=3).map("/".join)
    documents: dict[str, object] = {}
    for directory in draw(st.lists(names, min_size=1, max_size=8, unique=True)):
        for name, usual in (
            ("catalog.json", _CATALOG),
            ("collection.json", _COLLECTION),
            ("item.json", _ITEM),
        ):
            if draw(st.booleans()):
                others = (
                    ()
                    if name == "item.json"
                    else (usual, usual, _CATALOG, _COLLECTION, _ITEM, *_UNREADABLE)
                )
                path = str(PurePosixPath(directory) / name)
                documents[path] = draw(st.sampled_from((usual, *others)))
    if draw(st.booleans()):
        documents["catalog.json"] = _TRANSLATED
    return CatalogGraph.from_documents(Path("/catalog"), documents)


def _assert_parent_walk_ends(graph: CatalogGraph, node: Node) -> None:
    """Follow parents for as many steps as there are nodes, so a cycle fails and never hangs."""
    current: Node | None = node
    for _ in graph.nodes:
        assert current is not None
        current = graph.parent_of(current)
        if current is None:
            return
    raise AssertionError(f"the parents of {node.path} form a cycle")


@settings(max_examples=200)
@given(_graphs())
def test_every_parent_walk_ends(graph: CatalogGraph) -> None:
    for node in graph.iter():
        _assert_parent_walk_ends(graph, node)


@settings(max_examples=200)
@given(_graphs())
def test_an_item_contains_nothing(graph: CatalogGraph) -> None:
    for node in graph.iter("item"):
        assert graph.children_of(node) == []


def _directories_above(node: Node) -> list[PurePosixPath]:
    """Where a container of ``node`` can be; the root catalog contains a file beside it too."""
    directories = list(node.path.parents)
    return directories if node.kind == "item" or len(directories) == 1 else directories[1:]


def _files_in(graph: CatalogGraph, directory: PurePosixPath) -> list[Node]:
    files = [graph.nodes.get(directory / name) for name in ("catalog.json", "collection.json")]
    return [file for file in files if file is not None]


def _nearest_collection_above(graph: CatalogGraph, node: Node) -> Node | None:
    """The reference: an item can sit beside its collection, and language trees are separate."""
    if str(node.path) == "catalog.json":
        return None  # the root, whatever its type
    for directory in _directories_above(node):
        for found in _files_in(graph, directory):
            if found.kind == "collection" and found is not node:
                homes = {graph.language_directory(one.path) for one in (found, node)}
                return found if len(homes) == 1 else None
    return None


@settings(max_examples=200)
@given(_graphs())
def test_the_enclosing_collection_is_the_nearest_one_above(graph: CatalogGraph) -> None:
    for node in graph.iter():
        _assert_parent_walk_ends(graph, node)  # a cycle would hang the walk below
        assert graph.enclosing_collection_of(node) is _nearest_collection_above(graph, node)


def _expected_parent(graph: CatalogGraph, node: Node) -> Node | None:
    """The reference: the nearest directory with a container, then the better one of its files."""
    if str(node.path) == "catalog.json":
        return None
    below = {
        kind: any(
            node.path.parent in other.path.parents
            and graph.language_root_of(other) is graph.language_root_of(node)
            for other in graph.iter(kind)
        )
        for kind in _HELD
    }
    organizes = node.kind == "catalog" and below["item"] and not below["collection"]
    for directory in _directories_above(node):
        containers = [f for f in _files_in(graph, directory) if f.kind != "item" and f is not node]
        wanted = "collection" if node.kind == "item" or organizes else "catalog"
        for kinds in ((wanted,), ("catalog", "collection"), ("unknown",)):
            for container in containers:
                if container.kind in kinds:
                    return container
    return None


@settings(max_examples=200)
@given(_graphs())
def test_the_parent_is_the_best_container_of_the_nearest_directory(graph: CatalogGraph) -> None:
    for node in graph.iter():
        assert graph.parent_of(node) is _expected_parent(graph, node)
