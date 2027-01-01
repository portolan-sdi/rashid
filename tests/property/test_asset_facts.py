"""PTL-AST-013: each file with two values for one field gives one finding, however its href is spelled."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path, PurePosixPath

from hypothesis import given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.assets import AssetFactsAgreeRule

_BASE = "https://data.example.org/cat/"
_OTHER = "https://upstream.example.org/"
_SHA256, _SHA1 = "1220" + "ab" * 32, "1114" + "ab" * 20
_CHECKSUMS = (_SHA256, _SHA1, _SHA256[:-2] + "00", _SHA1[:-2] + "00", "ab" * 32, None)
_ASSET = st.fixed_dictionaries(
    {
        "file": st.sampled_from(["x.tif", "y.tif", "y.tif?v=1", "é b.tif", f"{_OTHER}x.tif"]),
        "spelling": st.integers(0, 3),
        "owner": st.sampled_from(["a/collection.json", "a/i/i.json", "b/collection.json"]),
        "size": st.sampled_from([1, 2, 2.0, None, "1"]),
        "checksum": st.sampled_from(_CHECKSUMS),
    }
)


def _href(asset: dict[str, object]) -> str:
    """The same file as a relative href, with a detour, or as an absolute href in two spellings."""
    file, depth = str(asset["file"]), str(asset["owner"]).count("/")
    if file.startswith(_OTHER):
        return file
    escaped = file.replace("é b", "%C3%A9%20b")
    return [
        f"{'../' * depth}{file}",
        f"{'../' * depth}a/../{escaped}",
        f"{_BASE}{escaped}",
        f"{_BASE.replace('data.example.org', 'DATA.example.org:443')}{escaped}",
    ][int(str(asset["spelling"]))]


@given(st.lists(_ASSET, min_size=1, max_size=6))
def test_a_file_has_a_finding_exactly_when_its_assets_disagree(
    assets: list[dict[str, object]],
) -> None:
    documents: dict[str, dict[str, object]] = {
        "catalog.json": {
            "type": "Catalog",
            "links": [{"rel": "self", "href": f"{_BASE}catalog.json"}],
        },
        "a/collection.json": {"type": "Collection", "assets": {}},
        "a/i/i.json": {"type": "Feature", "stac_version": "1.1.0", "assets": {}},
        "b/collection.json": {"type": "Collection", "assets": {}},
    }
    values: dict[tuple[str, str], set[object]] = defaultdict(set)
    for index, asset in enumerate(assets):
        size, checksum = asset["size"], asset["checksum"]
        owned = documents[str(asset["owner"])]["assets"]
        assert isinstance(owned, dict)
        owned[str(index)] = {
            "href": _href(asset),
            "file:size": size,
            "file:checksum": checksum,
        }
        if isinstance(size, int | float):
            values[str(asset["file"]), "size"].add(size)
        if isinstance(checksum, str) and checksum[:4] in ("1220", "1114"):
            values[str(asset["file"]), checksum[:4]].add(checksum)
    graph = CatalogGraph.from_documents(Path("/catalog"), documents)
    assert set(graph.nodes) == {PurePosixPath(name) for name in documents}
    found = list(AssetFactsAgreeRule().check_graph(graph))
    assert len(found) == sum(len(seen) > 1 for seen in values.values())
