"""PTL-PRT-003 reports a repeated glob once for each collection after the first, per language tree."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.partitions import UniquePartitionGlobRule

_ROOT = {
    "type": "Catalog",
    "links": [{"rel": "alternate", "href": "./ro/catalog.json", "type": "application/json"}],
}
_ABSOLUTE = ("s3://b/a/*.parquet", " s3://b/a/*.parquet", "gs://b/a/*.parquet")
#: A relative glob matches the files of its own collection only.
_GLOBS = (None, 7, "", " ", "./a/*.parquet", "a/*.parquet", *_ABSOLUTE)
#: The directory of each collection, and the glob it declares.
_COLLECTIONS = st.dictionaries(
    st.tuples(st.sampled_from(["", "ro/"]), st.sampled_from("abcd")), st.sampled_from(_GLOBS)
)


def _reported(declared: dict[tuple[str, str], object]) -> set[str]:
    documents: dict[str, object] = {"catalog.json": _ROOT, "ro/catalog.json": {"type": "Catalog"}}
    for (tree, name), glob in declared.items():
        document = {"type": "Collection", "id": name}
        documents[f"{tree}{name}/collection.json"] = document | (
            {} if glob is None else {"partition:glob": glob}
        )
    graph = CatalogGraph.from_documents(Path("/catalog"), documents)
    findings = list(UniquePartitionGlobRule().check_graph(graph))
    paths = [str(PurePosixPath(finding.path).parent) for finding in findings]
    assert len(paths) == len(set(paths)), "a collection has one glob, so at most one finding"
    return set(paths)


@given(_COLLECTIONS)
@example({("", "a"): "s3://b/a/*.parquet", ("ro/", "a"): "s3://b/a/*.parquet"})
def test_each_repeat_in_one_tree_is_reported(declared: dict[tuple[str, str], object]) -> None:
    expected: set[str] = set()
    seen: set[tuple[str, str]] = set()
    for (tree, name), glob in sorted(declared.items(), key=lambda entry: entry[0]):
        if not isinstance(glob, str) or glob not in _ABSOLUTE:
            continue
        if (tree, glob.strip()) in seen:
            expected.add(f"{tree}{name}")
        seen.add((tree, glob.strip()))
    assert _reported(declared) == expected
