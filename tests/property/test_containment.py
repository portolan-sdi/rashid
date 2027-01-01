"""Invariants of containment over arbitrary trees, valid or not."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node

pytestmark = pytest.mark.integration

_CATALOG = {"type": "Catalog"}
_COLLECTION = {"type": "Collection"}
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
