"""PTL-PRV-004 points at each provider name, url, and email with text in angle brackets, and no other."""

from __future__ import annotations

from pathlib import Path

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph
from rashid_core.rules.providers import ProviderTextRule

_CHECKED = ("name", "url", "email")
_TEXT = st.text("ab <>&é/:@", max_size=6)
_VALUE = _TEXT | st.none() | st.integers() | st.lists(_TEXT, max_size=2)
_PROVIDER = st.dictionaries(st.sampled_from([*_CHECKED, "description", "roles"]), _VALUE)


def _has_bracketed_text(text: str) -> bool:
    """Some '<' has a '>' as the next bracket, and something between them."""
    return any(">" in rest and rest.index(">") > 0 for rest in text.split("<")[1:])


@given(st.lists(_PROVIDER | _VALUE, max_size=4) | _VALUE)
@example([None, {"name": "Agency <https://a.example.org>"}])
@example([{"name": "Agency", "description": "See <https://a.example.org>."}])
def test_exactly_the_fields_with_bracketed_text_are_reported(providers: object) -> None:
    collection = {"type": "Collection", "id": "c", "providers": providers}
    graph = CatalogGraph.from_documents(Path("/catalog"), {"c/collection.json": collection})
    (node,) = graph.iter("collection")
    expected = {
        f"/providers/{index}/{field}"
        for index, provider in enumerate(providers if isinstance(providers, list) else [])
        for field in (_CHECKED if isinstance(provider, dict) else ())
        if isinstance(provider.get(field), str) and _has_bracketed_text(provider[field])
    }
    findings = list(ProviderTextRule().check(node, graph))
    assert {finding.json_pointer for finding in findings} == expected
    assert len(findings) == len(expected)
