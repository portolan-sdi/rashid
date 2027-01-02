"""Item-mirror rules (spec: formats.md, Raster § Item mirror; PORTO-FMT-040, PORTO-FMT-041).

Metadata only: the data pass checks the mirror's rows (PTL-DAT-016) and its columns (PTL-MIR-004).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

from rashid_core._href import split_href
from rashid_core._media import PARQUET_MEDIA_TYPE, is_raster_data_asset
from rashid_core._stac import (
    MIRROR_ROLE,
    assets_of,
    is_mirror_asset,
    is_source_asset,
    mirror_assets,
    roles_of,
    stac_item_columns,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

#: Role spellings a publisher reaches for in place of ``collection-mirror``.
_ITEM_ROLES = frozenset({"stac-items", "stac_items", "items", "item-mirror", "items-mirror"})
#: The word an item-mirror filename, path segment, or asset key contains.
_ITEMS_WORD = "items"
#: Characters that separate the words of an asset key or a filename.
_WORD_SPLIT = re.compile(r"[^a-z0-9]+")


class _Unmarked(NamedTuple):
    """One Parquet asset that reads as an item mirror without the role."""

    pointer: str
    key: str
    asset: dict[str, Any]
    evidence: str
    strong: bool


def _scene_items(node: Node, graph: CatalogGraph) -> list[Node]:
    return [
        item
        for item in graph.items_of(node)
        if any(is_raster_data_asset(asset) for _pointer, _key, asset in assets_of(item))
    ]


def _words(text: str) -> set[str]:
    """The lowercase words of a key or a filename, split on every separator."""
    return {word for word in _WORD_SPLIT.split(text.casefold()) if word}


def _names_items(key: str, asset: dict[str, Any]) -> bool:
    """Whether ``items`` is a whole word of the asset key, or of its path.

    ``line_items`` matches and ``lineitems`` does not; a sharded ``stac/items/`` directory counts.
    """
    if _ITEMS_WORD in _words(key):
        return True
    href = asset.get("href")
    parsed = split_href(href) if isinstance(href, str) else None
    if parsed is None:
        return False
    segments = [segment for segment in parsed.path.split("/") if segment]
    if any(segment.casefold() == _ITEMS_WORD for segment in segments[:-1]):
        return True
    return bool(segments) and _ITEMS_WORD in _words(segments[-1])


def _mirror_evidence(node: Node, key: str, asset: dict[str, Any]) -> tuple[str, bool] | None:
    """The reason one Parquet asset reads as an item mirror, and its strength."""
    columns = stac_item_columns(node, asset)
    if columns is not None and columns[1]:
        where = "it declares" if columns[0] == "asset" else "the collection declares"
        return (f"{where} the STAC item columns", True)
    if _ITEM_ROLES & {role.casefold() for role in roles_of(asset)}:
        return ("one role is an items-like spelling", True)
    if columns is not None and _names_items(key, asset):
        where = "it declares" if columns[0] == "asset" else "the collection declares"
        return (f"its name contains 'items' and {where} a STAC item column", False)
    return None


def _unmarked_mirrors(node: Node) -> Iterator[_Unmarked]:
    """Each mirror of ``node`` that carries no ``collection-mirror`` role.

    Lazy, so PTL-MIR-001 stops at the first strong entry; PTL-MIR-002 owns ``is_mirror_asset``.
    """
    for pointer, key, asset in assets_of(node):
        if asset.get("type") != PARQUET_MEDIA_TYPE or is_source_asset(asset):
            continue
        if is_mirror_asset(asset):
            continue
        evidence = _mirror_evidence(node, key, asset)
        if evidence is not None:
            yield _Unmarked(pointer, key, asset, evidence[0], evidence[1])


class ItemMirrorPresentRule(Rule):
    """A raster collection with scene items publishes an items.parquet mirror (SHOULD: WARNING).

    PTL-MIR-003's strong evidence counts as a mirror; weak evidence, such as a name, does not.
    """

    id = "PTL-MIR-001"
    spec_ids = ("PORTO-FMT-040",)
    default_severity = Severity.WARNING
    description = "raster collections with scene items should publish an items.parquet mirror"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        scenes = _scene_items(node, graph)
        if not scenes:
            return
        if mirror_assets(node) or any(found.strong for found in _unmarked_mirrors(node)):
            return
        yield self.finding(
            node,
            f"raster collection models {len(scenes)} scene(s) as items but publishes no"
            " stac-geoparquet mirror",
            json_pointer=json_pointer("assets"),
            fix_hint="write the items to items.parquet in the collection root, then register it"
            f' as a collection-level asset with roles ["{MIRROR_ROLE}"] and type'
            f" {PARQUET_MEDIA_TYPE}",
        )


class ItemMirrorRegistrationRule(Rule):
    """A published mirror carries the role and media type the spec names.

    A client finds the file by its role and reads it by its type, so either error hides it.
    """

    id = "PTL-MIR-002"
    spec_ids = ("PORTO-FMT-041",)
    default_severity = Severity.ERROR
    description = (
        "an items.parquet mirror must be registered as a collection-level asset"
        " with the collection-mirror role"
    )
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in mirror_assets(node):
            if MIRROR_ROLE not in roles_of(asset):
                yield self.finding(
                    node,
                    f"mirror asset '{key}' does not carry the '{MIRROR_ROLE}' role",
                    json_pointer=json_pointer("roles", prefix=pointer),
                    fix_hint=f'add "{MIRROR_ROLE}" to the asset\'s roles',
                )
            if asset.get("type") != PARQUET_MEDIA_TYPE:
                yield self.finding(
                    node,
                    f"mirror asset '{key}' has type {asset.get('type')!r},"
                    f" expected '{PARQUET_MEDIA_TYPE}'",
                    json_pointer=json_pointer("type", prefix=pointer),
                    fix_hint=f"set the mirror asset's type to '{PARQUET_MEDIA_TYPE}'",
                    expected=PARQUET_MEDIA_TYPE,
                    actual=asset.get("type"),
                )


class UnmarkedItemMirrorRule(Rule):
    """A Parquet asset that holds STAC items carries the mirror role (PORTO-FMT-041).

    Covers mirrors PTL-MIR-002 misses: the evidence is weaker, so it warns; ``source`` is exempt.
    """

    id = "PTL-MIR-003"
    spec_ids = ("PORTO-FMT-041",)
    default_severity = Severity.WARNING
    description = (
        "a collection Parquet asset that holds STAC items should carry the collection-mirror role"
    )
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset, evidence, _strong in _unmarked_mirrors(node):
            yield self.finding(
                node,
                f"Parquet asset '{key}' reads as a stac-geoparquet item mirror"
                f" because {evidence}, but it has no '{MIRROR_ROLE}' role",
                json_pointer=json_pointer("roles", prefix=pointer),
                fix_hint=f'add "{MIRROR_ROLE}" to the asset\'s roles, so a client finds the'
                " item index by role and a tile service can build a mosaic from it",
                expected=MIRROR_ROLE,
                actual=roles_of(asset),
            )
