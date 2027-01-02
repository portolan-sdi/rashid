"""A crawl that misses documents reports no error that the full crawl does not report."""

from __future__ import annotations

import tempfile
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from rashid_core.remote import Fetched
from tests.conftest import (
    add_catalog_beside_collection,
    default_asset,
    mutate_json,
    nest_items_under_organizing_catalog,
)
from tests.property.permitted import (
    LANGUAGE_DIR,
    catalog_files,
    language_tree,
    pmtiles_asset_and_link,
)
from tests.property.strategies import CatalogPlan, catalogs
from tests.unit.test_remote import DirFetcher

pytestmark = pytest.mark.integration


class _Lossy(DirFetcher):
    """Serve a tree, and lose some documents to a transport failure or to a 503."""

    def __init__(self, root: Path, broken: set[str], unavailable: set[str]) -> None:
        super().__init__(root, broken=broken)
        self.unavailable = unavailable

    def get(self, url: str) -> Fetched:
        answer = super().get(url)
        lost = unquote(url.removeprefix(self.base)) in self.unavailable
        return Fetched(status=503) if lost else answer


def _data_on_items(data: dict[str, Any]) -> None:
    """Only the items hold the data that the PMTiles and the item mirror come from."""
    pmtiles_asset_and_link(data)
    data["assets"]["mirror"] = {
        **default_asset(),
        "href": "./items.parquet",
        "roles": ["collection-mirror"],
    }
    del data["assets"]["data"]


def _add_link(link: dict[str, Any], data: dict[str, Any]) -> None:
    data["links"].append(link)


def _errors(fetcher: DirFetcher, limit: int = 10_000) -> set[tuple[str, str, str | None, str]]:
    options = ValidationOptions(fetcher=fetcher, max_documents=limit, live=False, data=False)
    report = validate(f"{fetcher.base}catalog.json", options=options)
    return {
        (f.rule_id, f.path, f.json_pointer, f.message)
        for f in report.findings
        if f.severity is Severity.ERROR
    }


@given(
    data=st.data(),
    plan=catalogs(min_items=2),
    nested=st.booleans(),
    beside=st.booleans(),
    translated=st.booleans(),
)
def test_a_partial_crawl_adds_no_error(
    data: st.DataObject, plan: CatalogPlan, nested: bool, beside: bool, translated: bool
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = plan.write(Path(tmp) / "catalog")
        first = plan.collection_dirs(root)[0]
        mutate_json(first / "collection.json", _data_on_items)
        if nested:
            nest_items_under_organizing_catalog(root, first)
        if beside:
            add_catalog_beside_collection(root, first)
        for path in catalog_files(root):
            mutate_json(path, lambda d: d.pop("updated", None))
        if translated:
            language_tree(root)
            # Each collection names its own translation, so a tree can be read without its root.
            for path in plan.collection_dirs(root):
                inside = path.relative_to(root).as_posix()
                up = "../" * (inside.count("/") + 1)
                link = {
                    "rel": "alternate",
                    "href": f"{up}{LANGUAGE_DIR}/{quote(inside)}/collection.json",
                    "type": "application/json",
                }
                mutate_json(path / "collection.json", partial(_add_link, link))
        names = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.suffix in {".json", ".md"} and path != root / "catalog.json"
        )
        some = st.sets(st.sampled_from(names), max_size=4)
        documents = sum(name.endswith(".json") for name in names)
        lossy = _Lossy(root, data.draw(some), data.draw(some))
        limit = data.draw(st.integers(1, documents + 1))
        extra = _errors(lossy, limit) - _errors(DirFetcher(root))
        assert not extra, sorted(extra)
