"""Two spellings of one href give one report, on valid catalogs and on broken ones."""

from __future__ import annotations

import posixpath
import random
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rashid_core._media import is_zarr_store_asset
from rashid_core.rules.item_mirror import _names_items
from tests.conftest import CatalogBuilder, default_asset, mutate_json
from tests.property.permitted import FORMS
from tests.property.respelled import METADATA_BREAKERS, RANDOMS, Found, break_one, found, respell
from tests.property.strategies import PUBLISHED_BASE, CatalogPlan, catalogs

pytestmark = pytest.mark.integration

#: Links that the spec lets a publisher write as absolute URLs under the self link of the root.
_PLACED = {"root", "parent", "child", "item", "collection", "alternate"}
_RELATIVE = re.compile(r"(?![A-Za-z][A-Za-z0-9+.-]*:|/)[^?#]+")


def _escape_some(segment: str, rng: random.Random) -> str:
    """RFC 3986, section 2.3: an unreserved character and its escape are equivalent."""
    if segment in {".", ".."}:
        return segment  # a dot segment is no name
    parts = re.findall(r"%[0-9A-Fa-f]{2}|.", segment)
    return "".join(
        f"%{ord(part):02X}"
        if re.fullmatch("[A-Za-z0-9._~-]", part) and rng.random() < 0.3
        else part
        for part in parts
    )


def _respell(entry: dict[str, Any], directory: str, rng: random.Random, published: bool) -> None:
    href, rel = entry.get("href"), entry.get("rel")
    if not isinstance(href, str) or not _RELATIVE.fullmatch(href):
        return
    if published and (rel is None or rel in _PLACED) and rng.random() < 0.3:
        inside = posixpath.normpath(posixpath.join(quote(directory), href))
        prefix, href = PUBLISHED_BASE, inside
    else:
        prefix, href = rng.choice(["", "./", "./x/../"]), href.removeprefix("./")
    entry["href"] = prefix + "/".join(_escape_some(part, rng) for part in href.split("/"))
    if rel is None and rng.random() < 0.3:
        entry["href"] += rng.choice(["?sig=1", "?a=b/c", "#part"])


#: The first two ask what a query sends, and PTL-AST-015 asks no disk for an absolute href.
_BY_SPELLING = {"PTL-AST-013", "PTL-AST-014", "PTL-AST-015"}


def _without_spelling_rules(root: Path) -> Counter[Found]:
    return Counter({key: n for key, n in found(root).items() if key[0] not in _BY_SPELLING})


def _is_published(root: Path) -> bool:
    return f'"{PUBLISHED_BASE}catalog.json"' in (root / "catalog.json").read_text(encoding="utf-8")


@given(catalogs(), st.sets(st.sampled_from(["PORTO-CORE-079", "PORTO-FMT-013"])), RANDOMS)
def test_each_spelling_of_a_valid_catalog_is_clean(
    plan: CatalogPlan, forms: set[str], rng: random.Random
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = plan.write(Path(tmp) / "catalog")
        for requirement in sorted(forms, reverse=True):  # the translation is a copy, so it is last
            FORMS[requirement](root)
        published = _is_published(root)
        respell(root, lambda entry, directory: _respell(entry, directory, rng, published))
        assert {rule for rule, *_ in found(root)} <= {"PTL-AST-015"}  # the tree has no style file


@pytest.mark.parametrize("check_id", sorted(set(METADATA_BREAKERS) - _BY_SPELLING))
@settings(max_examples=3)
@given(rng=RANDOMS)
def test_a_defect_is_reported_in_each_spelling(check_id: str, rng: random.Random) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        builder = CatalogBuilder(Path(tmp) / "catalog", self_base=PUBLISHED_BASE)
        builder.collection("roads").item("a")
        root = builder.write()
        break_one(root, check_id)
        before = _without_spelling_rules(root)
        assert check_id in {rule for rule, *_ in before}
        respell(root, lambda entry, directory: _respell(entry, directory, rng, True))
        assert _without_spelling_rules(root) == before


_SPELLED = st.sampled_from(["./{}", "{}", "./x/../{}", "https://data.example.org/cat/roads/{}"])


@given(
    st.lists(st.sampled_from(["a 1", "b", "c%20", "d#1", "\u56f3"]), min_size=2, unique=True),
    _SPELLED,
    st.sampled_from(["", "?sig=1"]),
    st.booleans(),
)
@example(["a 1", "b"], "./{}", "", True)
def test_a_declared_raster_file_is_no_undeclared_scene(
    names: list[str], spelling: str, query: str, declared: bool
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        builder = CatalogBuilder(Path(tmp) / "catalog", self_base=PUBLISHED_BASE)
        builder.collection("roads")
        root = builder.write()
        for name in names:
            (root / "roads" / f"{name}.tif").write_bytes(b"II*\x00")

        def declare(data: dict[str, Any]) -> None:
            for name in names if declared else ():
                href = spelling.format(quote(f"{name}.tif")) + query
                data["assets"][name] = {
                    **default_asset(),
                    "href": href,
                    "type": "image/tiff",
                    "roles": ["source"],
                }

        mutate_json(root / "roads" / "collection.json", declare)
        scenes = [rule for rule, *_ in found(root) if rule == "PTL-COL-005"]
        assert scenes == ([] if declared else ["PTL-COL-005"])


@pytest.mark.parametrize(
    "href", ["./items%2Eparquet", "./items.parquet?sig=1", "https://h.example/items.parquet?a=b/c"]
)
def test_a_mirror_is_found_in_each_spelling(tmp_path: Path, href: str) -> None:
    builder = CatalogBuilder(tmp_path / "catalog")
    builder.collection("roads")
    root = builder.write()
    mirror = {**default_asset(), "href": href}
    mutate_json(root / "roads/collection.json", lambda d: d["assets"].update(items=mirror))
    assert ("PTL-MIR-002", "roads/collection.json", "/assets/items/roles", "ERROR") in found(root)


@pytest.mark.parametrize("href", ["./a.zarr", "./a%2Ezarr", "./a%2ezarr/", "./a.zarr?v=1"])
def test_a_zarr_store_is_found_in_each_spelling(href: str) -> None:
    assert is_zarr_store_asset({"href": href, "roles": ["data"]})


@pytest.mark.parametrize(
    "href", ["./scene items.parquet", "./scene%20items.parquet", "./%69tems/a"]
)
def test_items_is_found_in_each_spelling(href: str) -> None:
    assert _names_items("index", {"href": href})


@pytest.mark.parametrize("href", ["./a%2Epmtiles", "./a.pmtiles?sig=1"])
def test_pmtiles_are_found_in_each_spelling(tmp_path: Path, href: str) -> None:
    builder = CatalogBuilder(tmp_path / "catalog")
    builder.collection("roads")
    root = builder.write()
    tiles = {**default_asset(), "href": href, "type": "application/octet-stream"}
    mutate_json(root / "roads/collection.json", lambda d: d["assets"].update(tiles=tiles))
    rules = {rule for rule, *_ in found(root)}
    assert {"PTL-AST-009", "PTL-VIZ-002", "PTL-VIZ-003"} <= rules
