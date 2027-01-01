"""Invariants of version navigation over arbitrary histories."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.links import LinkResolutionRule
from rashid_core.rules.versions import VersionChainRule

pytestmark = pytest.mark.integration

_NAMES = ("v0", "v1", "v2", "v3", "v4")
_INVERSE = {"successor-version": "predecessor-version", "predecessor-version": "successor-version"}
#: One link of a history: source, relation, target, and whether its href escapes a letter.
_Link = tuple[str, str, str, bool]


def _graph(links: list[_Link], deprecated: frozenset[str] = frozenset()) -> CatalogGraph:
    documents: dict[str, Any] = {
        f"{name}/{name}.json": {
            "type": "Feature",
            "stac_version": "1.1.0",
            "properties": {"deprecated": name in deprecated},
            "links": [],
        }
        for name in _NAMES
    }
    for source, rel, target, escaped in links:
        file = f"%76{target[1:]}" if escaped else target
        link = {"rel": rel, "href": f"../{target}/{file}.json"}
        documents[f"{source}/{source}.json"]["links"].append(link)
    return CatalogGraph.from_documents(Path("/catalog"), {"catalog.json": {}, **documents})


def _findings(graph: CatalogGraph) -> set[tuple[str, str]]:
    return {(f.path, f.message) for f in VersionChainRule().check_graph(graph)}


#: Steps that only go forward, so a history can fork and merge but never cycle.
_STEPS = st.lists(
    st.sampled_from([(a, b) for a in _NAMES for b in _NAMES if a < b]), min_size=1, unique=True
)


@given(_STEPS, st.data())
def test_only_a_step_without_its_return_link_is_reported(
    steps: list[tuple[str, str]], data: st.DataObject
) -> None:
    links = [(a, "successor-version", b, data.draw(st.booleans())) for a, b in steps]
    links += [(b, "predecessor-version", a, data.draw(st.booleans())) for a, b in steps]
    assert _findings(_graph(links)) == set()

    source, rel, target, _ = links.pop(data.draw(st.integers(0, len(links) - 1)))
    message = f"{_INVERSE[rel]} target '{source}/{source}.json' has no reciprocal {rel} link"
    assert _findings(_graph(links)) == {(f"{target}/{target}.json", message)}


@settings(max_examples=200)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(_NAMES),
            st.sampled_from(sorted(_INVERSE)),
            st.sampled_from(_NAMES),
            st.booleans(),
        )
    ),
    st.sets(st.sampled_from(_NAMES)),
)
def test_a_crawl_reports_no_missing_link_that_the_directory_has(
    links: list[_Link], unloaded: set[str]
) -> None:
    full = _graph(links)
    loaded = {p: n for p, n in full.nodes.items() if p.parent.name not in unloaded}
    crawl = CatalogGraph(full.root_path, nodes=loaded, base_url="https://example.org/catalog.json")
    missing = {f for f in _findings(crawl) if "no reciprocal" in f[1]}
    assert missing <= _findings(full)


@given(
    st.sampled_from(["has-version", "is-version-of", "version-history", *_INVERSE]),
    st.sampled_from(_NAMES),
    st.sampled_from(("v5", "v6")),
    st.booleans(),
)
def test_a_link_to_an_absent_file_is_left_to_the_link_rule(
    rel: str, source: str, target: str, escaped: bool
) -> None:
    graph = _graph([(source, rel, target, escaped)])
    node = graph.nodes[PurePosixPath(source, f"{source}.json")]
    found = [f.rule_id for f in LinkResolutionRule().check(node, graph)]
    assert (found, _findings(graph)) == (["PTL-LNK-006"], set())


@given(
    st.sampled_from(_NAMES),
    st.sampled_from(_NAMES),
    st.frozensets(st.sampled_from(_NAMES)),
)
def test_only_a_deprecated_resource_cannot_be_its_own_latest(
    source: str, target: str, deprecated: frozenset[str]
) -> None:
    graph = _graph([(source, "latest-version", target, False)], deprecated)
    assert bool(_findings(graph)) is (source == target and source in deprecated)
