"""Hypothesis strategies that generate valid Portolan catalogs.

Strategies draw a frozen :class:`CatalogPlan`, not a directory, since Hypothesis bars ``tmp_path``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from hypothesis import strategies as st

from tests.conftest import CatalogBuilder, mirror_providers, mutate_json
from tests.property.permitted import mirror_links

# core.md, Collection IDs (PORTO-CORE-016): unique, lowercase [a-z0-9_-], starting with a letter.
# A collection's directory is named with its ID, so a collection never needs an escape.
_IDS = st.from_regex(r"[a-z][a-z0-9_-]{0,11}", fullmatch=True)

# No sentence limits the other names, so sub-catalogs, items, and data files can need escapes.
# Each ending follows an ID, which keeps names unique, and is legal on Windows.
_ENDINGS = st.sampled_from(["", " 2024", "%20", "#1", "\u00e9", "\u56f3", "&a=b+c", "(1)", "100%"])

# core.md, Human-Readable Titles (PORTO-CORE-038, PORTO-CORE-040): space-separated words of
# letters and digits, any script; only a run joined by "_" or "." is a slug.
_LETTERS = st.characters(categories=("Lu", "Ll", "Lo"), include_characters="0123456789")
_WORD = st.text(alphabet=_LETTERS, min_size=1, max_size=8)
_TITLES = st.lists(_WORD, min_size=1, max_size=3).map(" ".join)

_SYNCED = "2026-07-01T12:00:00Z"
#: Where a published plan's root self link says the catalog is; DirFetcher's default base.
PUBLISHED_BASE = "https://data.example.org/cat/"


@dataclass(frozen=True)
class ItemPlan:
    item_id: str
    #: The name of the item's directory, and of its file before ``.json``.
    name: str
    #: In a published catalog, the link to this object and its own root link are absolute.
    absolute: bool


@dataclass(frozen=True)
class CollectionPlan:
    collection_id: str
    title: str
    items: tuple[ItemPlan, ...]
    # core.md, Provenance: a mirror's producer and host differ.
    mirror: bool
    data_file: str
    absolute: bool


@dataclass(frozen=True)
class CatalogPlan:
    catalog_id: str
    title: str
    collections: tuple[CollectionPlan, ...]
    subcatalogs: tuple[CatalogPlan, ...]
    #: The directory name of a sub-catalog; the root's is the caller's choice.
    name: str
    absolute: bool
    #: Does the root have a self link, under which links can be absolute? Only the root's counts.
    published: bool = False

    def write(self, root: Path) -> Path:
        """Write the tree under ``root`` and return the root directory."""
        base = PUBLISHED_BASE if self.published else None
        builder = CatalogBuilder(root, self.catalog_id, self.title, self_base=base)
        self._fill(builder)
        written = builder.write()
        self._place(written, base)
        return written

    def _fill(self, builder: CatalogBuilder) -> None:
        # PORTO-CORE-057 wants 'updated' on all-mirror catalogs; it is plain STAC common
        # metadata elsewhere, so every catalog records one.
        builder.overrides["updated"] = _SYNCED
        for plan in self.collections:
            overrides: dict[str, Any] = {}
            if plan.mirror:
                overrides = {"providers": mirror_providers(), "updated": _SYNCED}
            collection = builder.collection(plan.collection_id, plan.title, **overrides)
            for item in plan.items:
                collection.item(item.item_id)
        for sub in self.subcatalogs:
            sub._fill(builder.subcatalog(sub.catalog_id, sub.title))

    def _place(self, directory: Path, prefix: str | None) -> None:
        """Give the written files their planned names, and point the links at them."""
        hrefs: dict[str, str] = {}
        for plan in self.collections:
            inside = f"{plan.collection_id}/"
            hrefs[f"./{inside}collection.json"] = _href(prefix, plan.absolute, inside) + (
                "collection.json"
            )
            _place_items(plan, directory / plan.collection_id, prefix and prefix + inside)
        for sub in self.subcatalogs:
            inside = f"{quote(sub.name)}/"
            hrefs[f"./{sub.catalog_id}/catalog.json"] = _href(prefix, sub.absolute, inside) + (
                "catalog.json"
            )
            written = (directory / sub.catalog_id).rename(directory / sub.name)
            sub._place(written, prefix and prefix + inside)
        _rewrite(directory / "catalog.json", hrefs, prefix is not None and self.absolute)

    def collection_dirs(self, root: Path) -> list[Path]:
        """Every collection directory, depth first, in plan order."""
        found = [root / c.collection_id for c in self.collections]
        for sub in self.subcatalogs:
            found.extend(sub.collection_dirs(root / sub.name))
        return found


def _href(prefix: str | None, absolute: bool, inside: str) -> str:
    return f"{prefix if prefix is not None and absolute else './'}{inside}"


def _rewrite(document: Path, hrefs: dict[str, str], absolute: bool, mirror: bool = False) -> None:
    """Replace the hrefs of links and assets that ``hrefs`` maps, and maybe the root link's."""

    def mutate(data: dict[str, Any]) -> None:
        for holder in (*data["links"], *data.get("assets", {}).values()):
            holder["href"] = hrefs.get(holder["href"], holder["href"])
            if absolute and holder.get("rel") == "root":
                holder["href"] = f"{PUBLISHED_BASE}catalog.json"
        if mirror:
            mirror_links(data)

    mutate_json(document, mutate)


def _place_items(plan: CollectionPlan, directory: Path, prefix: str | None) -> None:
    """:meth:`CatalogPlan._place` for one collection, its items, and their data files."""
    data = {"./data.parquet": f"./{quote(plan.data_file)}"}
    hrefs = dict(data)
    for item in plan.items:
        inside = f"{quote(item.name)}/{quote(item.name)}.json"
        hrefs[f"./{item.item_id}/{item.item_id}.json"] = _href(prefix, item.absolute, inside)
        written = (directory / item.item_id).rename(directory / item.name)
        document = (written / f"{item.item_id}.json").rename(written / f"{item.name}.json")
        _rewrite(document, data, prefix is not None and item.absolute)
    absolute = prefix is not None and plan.absolute
    _rewrite(directory / "collection.json", hrefs, absolute, plan.mirror)


@st.composite
def catalogs(draw: st.DrawFn, *, min_items: int = 0, max_depth: int = 2) -> CatalogPlan:
    """A valid catalog: a root with one to three collections and up to two sub-catalogs.

    Nesting stops at ``max_depth`` (PORTO-CORE-003); the first collection has ``min_items`` items.
    """
    ids = iter(draw(st.lists(_IDS, min_size=40, max_size=40, unique=True)))

    def item() -> ItemPlan:
        item_id = next(ids)
        return ItemPlan(item_id, item_id + draw(_ENDINGS), draw(st.booleans()))

    def collection(min_count: int) -> CollectionPlan:
        count = draw(st.integers(min_count, max(min_count, 2)))
        return CollectionPlan(
            next(ids),
            draw(_TITLES),
            tuple(item() for _ in range(count)),
            mirror=draw(st.booleans()),
            data_file=f"data{draw(_ENDINGS)}.parquet",
            absolute=draw(st.booleans()),
        )

    def catalog(depth: int, first_items: int) -> CatalogPlan:
        # Each level is smaller than the one above, so 40 ids cover the largest tree.
        most = (3, 2, 1)[min(depth, 2)]
        count = draw(st.integers(1 if depth == 0 else 0, most))
        cols = tuple(collection(first_items if i == 0 else 0) for i in range(count))
        most_subs = 0 if depth == max_depth else (2, 1)[min(depth, 1)]
        subs = tuple(catalog(depth + 1, 0) for _ in range(draw(st.integers(0, most_subs))))
        catalog_id = next(ids)
        name = catalog_id + draw(_ENDINGS)
        absolute = draw(st.booleans())
        published = depth == 0 and draw(st.booleans())
        return CatalogPlan(catalog_id, draw(_TITLES), cols, subs, name, absolute, published)

    return catalog(0, min_items)
