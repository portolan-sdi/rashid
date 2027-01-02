"""PTL-COL-003 reports a repeated id once for each collection after the first, per language tree."""

from __future__ import annotations

from pathlib import Path

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.collections import CollectionIdRule

_ROOT = {
    "type": "Catalog",
    "links": [{"rel": "alternate", "href": "./ro/catalog.json", "type": "application/json"}],
}
#: The directory of each collection, and its id.
_COLLECTIONS = st.dictionaries(
    st.tuples(st.sampled_from(["", "ro/"]), st.sampled_from("abcd")),
    st.sampled_from([None, "roads", "rivers"]),
)


@given(_COLLECTIONS)
@example({("", "a"): "roads", ("", "b"): "roads", ("", "c"): "roads", ("ro/", "a"): "roads"})
def test_each_repeat_names_the_first_of_its_tree(ids: dict[tuple[str, str], str | None]) -> None:
    documents: dict[str, object] = {"catalog.json": _ROOT, "ro/catalog.json": {"type": "Catalog"}}
    expected: dict[str, str] = {}
    first: dict[tuple[str, str], str] = {}
    for (tree, name), held in sorted(ids.items(), key=lambda entry: entry[0]):
        path = f"{tree}{name}/collection.json"
        documents[path] = {"type": "Collection"} | ({} if held is None else {"id": held})
        if held is not None and first.setdefault((tree, held), path) != path:
            expected[path] = first[tree, held]
    graph = CatalogGraph.from_documents(Path("/catalog"), documents)
    found = list(CollectionIdRule().check_graph(graph))
    assert {finding.path: finding.message.split("'")[3] for finding in found} == expected
    assert len(found) == len(expected)
