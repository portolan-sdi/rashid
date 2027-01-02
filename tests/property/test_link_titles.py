"""PTL-TTL-004: one finding for each target and each wrong title, with the number of links."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.titles import LinkTitleMatchRule

_COLLECTIONS = ("a", "b", "c")
_TITLES = st.sampled_from(["Roads", " roads ", "ROADS", "Rail", "rail  lines", "", None, 7])


@given(
    root_title=_TITLES,
    titles=st.fixed_dictionaries(dict.fromkeys(_COLLECTIONS, _TITLES)),
    children=st.fixed_dictionaries(dict.fromkeys(_COLLECTIONS, _TITLES)),
    parents=st.fixed_dictionaries(dict.fromkeys(_COLLECTIONS, _TITLES)),
)
def test_each_wrong_title_gives_one_finding_for_each_target(
    root_title: object,
    titles: dict[str, object],
    children: dict[str, object],
    parents: dict[str, object],
) -> None:
    documents: dict[str, object] = {
        "catalog.json": {
            "type": "Catalog",
            "title": root_title,
            "links": [
                {"rel": "child", "href": f"./{name}/collection.json", "title": title}
                for name, title in children.items()
            ],
        }
    }
    pairs = [(name, children[name], titles[name]) for name in _COLLECTIONS]
    for name in _COLLECTIONS:
        links = [
            {"rel": rel, "href": "../catalog.json", "title": parents[name]}
            for rel in ("parent", "root")
        ]
        documents[f"{name}/collection.json"] = {
            "type": "Collection",
            "title": titles[name],
            "links": links,
        }
        pairs.append(("root", parents[name], root_title))
    wrong: Counter[tuple[str, str]] = Counter()
    for target, link_title, title in pairs:
        if isinstance(link_title, str) and isinstance(title, str) and link_title and title:
            words = " ".join(link_title.lower().split())
            if words != " ".join(title.lower().split()):
                wrong[target, words] += 1
    graph = CatalogGraph.from_documents(Path("/catalog"), documents)
    found: Counter[tuple[str, str]] = Counter()
    for finding in LinkTitleMatchRule().check_graph(graph):
        _, _, named = finding.message.partition(", the title of ")
        path, _, more = named.partition(" (")
        target = "root" if path == "catalog.json" else path.split("/")[0]
        words = " ".join(str(finding.actual).lower().split())
        assert (target, words) not in found
        found[target, words] = int(more.split()[0]) if more else 1
    assert found == wrong
