"""A host that fails adds no error to the report of the same catalog on a host that works."""

from __future__ import annotations

import gzip
import re
import tempfile
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from rashid_core.remote import Fetched
from rashid_core.report import Report
from tests._https import HttpsServer, Route
from tests.conftest import (
    add_catalog_beside_collection,
    default_asset,
    mutate_json,
    nest_items_under_organizing_catalog,
)
from tests.property.data_live import BASE_URL, Spec, write_catalog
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
    """Serve a tree, and lose some documents to a transport failure or to a status."""

    def __init__(self, root: Path, broken: set[str], unavailable: dict[str, int]) -> None:
        super().__init__(root, broken=broken)
        self.unavailable = unavailable

    def get(self, url: str) -> Fetched:
        answer = super().get(url)
        status = self.unavailable.get(unquote(url.removeprefix(self.base)))
        return answer if status is None else Fetched(status=status)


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


_Errors = set[tuple[str, str, str | None, str]]

# No answer about the file: the host throttles the request, or fails.
_UNSURE = (429, 500, 503)


def _errors(fetcher: DirFetcher, limit: int = 10_000) -> _Errors:
    options = ValidationOptions(fetcher=fetcher, max_documents=limit, live=False, data=False)
    return _errors_of(validate(f"{fetcher.base}catalog.json", options=options))


def _errors_of(report: Report) -> _Errors:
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
        busy = data.draw(
            st.dictionaries(st.sampled_from(names), st.sampled_from(_UNSURE), max_size=4)
        )
        lossy = _Lossy(root, data.draw(some), busy)
        limit = data.draw(st.integers(1, documents + 1))
        extra = _errors(lossy, limit) - _errors(DirFetcher(root))
        assert not extra, sorted(extra)


_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "*",
    "Access-Control-Expose-Headers": "Content-Range, Accept-Ranges, ETag",
    "Accept-Ranges": "bytes",
}


def _routes(root: Path, base: str, query: str) -> dict[str, Route]:
    """Each file of the tree at its URL; ``query`` on every href sends the reads over urllib."""
    routes = {}
    for path in (found for found in root.rglob("*") if found.is_file()):
        body = path.read_bytes()
        if path.suffix == ".json":
            body = body.replace(BASE_URL.encode(), f"{base}/".encode())
            body = re.sub(
                rb'("href": "[^"]+\.(json|parquet))"', rb"\1" + query.encode() + b'"', body
            )
        url = f"/{path.relative_to(root).as_posix()}"
        routes[url] = routes[f"{url}{query}"] = Route(body=body, headers=dict(_CORS))
    return routes


def _faulty(route: Route, fault: int | str) -> Route:
    """The route as a host in trouble answers it. Each fault leaves the file unknown, and not wrong."""
    if isinstance(fault, int):
        return replace(route, status=fault, body=b"")
    if fault == "drop":
        return replace(route, drop=True)
    if fault == "cut":
        return replace(route, sent=len(route.body) // 2)
    packed = gzip.compress(route.body, mtime=0) if fault == "gzip" else b"\x0b" + route.body
    return replace(route, body=packed, headers={**_CORS, "Content-Encoding": fault})


# The live pass reports a link target with an error status, so only an asset gets a status.
_TEXTS = (
    "AGENTS.md",
    "vector-a/README.md",
    "vector-a/collection.json",
    "vector-a/vector-a-0/vector-a-0.json",
    "vector-b/collection.json",
    "zarr-z/collection.json",
)
_ASSETS = (
    "vector-a/data.parquet",
    "vector-a/vector-a-0/data.parquet",
    "vector-b/data.parquet",
    "zarr-z/data.zarr/zarr.json",
)
_FAULTS = st.dictionaries(
    st.sampled_from(_TEXTS), st.sampled_from(["drop", "cut", "gzip", "br"]), max_size=2
)
_ASSET_FAULTS = st.dictionaries(
    st.sampled_from(_ASSETS), st.sampled_from([*_UNSURE, "drop", "cut"]), max_size=2
)
_SPECS = [Spec("vector", "a", 1), Spec("vector", "b", 0), Spec("zarr", "z", 0)]


@example(texts={"vector-a/collection.json": "gzip"}, assets={}, query="")
@example(texts={"vector-a/collection.json": "gzip"}, assets={}, query="?v=1")
@example(texts={"vector-a/collection.json": "cut"}, assets={}, query="?v=1")
@example(texts={}, assets={"vector-b/data.parquet": 503}, query="")
@given(texts=_FAULTS, assets=_ASSET_FAULTS, query=st.sampled_from(["", "?v=1"]))
def test_a_faulty_host_adds_no_error(  # noqa: PLR0913, PLR0917 - three are fixtures
    host: HttpsServer,
    sound: Path,
    healthy: _Errors,
    texts: dict[str, int | str],
    assets: dict[str, int | str],
    query: str,
) -> None:
    """Every pass reads the catalog over HTTPS, and compares it with the host that works."""
    host.routes = _routes(sound, host.base, query)
    for name, fault in {**texts, **assets}.items():
        for path in {f"/{name}", f"/{name}{query}"}:
            for method in ("GET", "HEAD"):
                host.routes[f"{method} {path}"] = _faulty(host.routes[path], fault)
    extra = _errors_of(validate(host.url("catalog.json"))) - healthy
    assert not extra, sorted(extra)


@pytest.fixture(scope="module")
def sound(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A catalog with real files. GDAL cannot read from a server in its own process, so no COG."""
    return write_catalog(tmp_path_factory.mktemp("sound") / "catalog", _SPECS)


@pytest.fixture(scope="module")
def healthy(host: HttpsServer, sound: Path) -> _Errors:
    """The errors that the catalog has on a host that works, which are about its metadata."""
    found = []
    for query in ("", "?v=1"):
        host.routes = _routes(sound, host.base, query)
        found.append(_errors_of(validate(host.url("catalog.json"))))
    assert found[0] == found[1]
    assert {rule for rule, *_ in found[0]} == {"PTL-VIZ-001"}
    return found[0]
