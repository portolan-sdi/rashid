"""A document can hold any JSON value in a field, and validation never raises on it."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from tests.conftest import CatalogBuilder, mutate_json
from tests.unit.test_live import FakeProber
from tests.unit.test_remote import DirFetcher

pytestmark = pytest.mark.integration

# JSON can escape a lone surrogate, so the text strategy includes them.
_JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.text(st.characters(exclude_categories=()), max_size=4),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=2), inner, max_size=2)
    ),
    max_leaves=4,
)
#: Numbers that JSON can spell and no float can hold.
_HUGE = st.sampled_from([10**400, -(10**400)])
_FILES = st.sampled_from(
    ["catalog.json", "roads/collection.json", "roads/roads-2024/roads-2024.json"]
)


def _write(directory: str) -> Path:
    catalog = CatalogBuilder(Path(directory) / "catalog")
    catalog.collection("roads").item("roads-2024")
    return catalog.write()


#: Every relation that a rule, the crawl, or the live pass reads.
_RELS = (
    *("root", "parent", "child", "item", "collection", "self", "alternate", "icon", "pmtiles"),
    *("agents", "describedby", "license", "via", "canonical"),
    *("latest-version", "predecessor-version", "successor-version", "version-history"),
)
_LINK = {
    "rel": "",
    "href": "./catalog.json",
    "type": "application/json",
    "title": "Title",
    "hreflang": "en",
    "pmtiles:layers": ["data"],
}


@settings(max_examples=100)
@given(file=_FILES, field=st.sampled_from(sorted(_LINK)), value=_JSON | _HUGE)
@example(file="catalog.json", field="href", value="./\ud800.json")
@example(file="catalog.json", field="href", value="?\ud800")
def test_any_value_in_a_link_field_is_validated(file: str, field: str, value: Any) -> None:
    """One link for each relation carries the value, so one example reaches every reader of a link."""
    links = [{**_LINK, "rel": rel, field: value} for rel in _RELS]
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp)
        mutate_json(root / file, lambda data: data["links"].extend(links))
        validate(root)
        fetcher = DirFetcher(root)
        by_url = ValidationOptions(fetcher=fetcher, live_prober=FakeProber(), data=False)
        validate(f"{fetcher.base}catalog.json", options=by_url)


@settings(max_examples=100)
@given(
    at_item=st.booleans(),
    size=st.sampled_from([4, 6]),
    slot=st.none() | st.integers(0, 5),
    value=_JSON | _HUGE,
)
def test_any_bbox_value_is_validated(
    at_item: bool, size: int, slot: int | None, value: Any
) -> None:
    """The value replaces one number, or the whole bbox when ``slot`` is None."""
    box: Any = [4.0, 50.0, 6.0, 52.0] if size == 4 else [4.0, 50.0, 0.0, 6.0, 52.0, 9.0]
    if slot is None:
        box = value
    else:
        box[slot % size] = value

    def mutate(data: dict[str, Any]) -> None:
        if at_item:
            data["bbox"] = box
        else:
            data["extent"]["spatial"]["bbox"] = [box]

    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp)
        name = "roads-2024/roads-2024.json" if at_item else "collection.json"
        mutate_json(root / "roads" / name, mutate)
        validate(root)
