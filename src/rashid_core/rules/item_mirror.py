"""Item-mirror rules (spec: formats.md, Raster § Item mirror).

A raster collection that models scenes as items SHOULD publish a
stac-geoparquet mirror of those items at ``items.parquet``
(``PORTO-FMT-040``), and a published mirror MUST be registered as a
collection-level asset typed ``application/vnd.apache.parquet`` with the role
``collection-mirror`` (``PORTO-FMT-041``). That single registration is the
whole requirement: the stac-geoparquet spec asks for no companion link, and
neither does Portolan.

``PTL-MIR-003`` covers the mirror that ``PTL-MIR-002`` cannot see. That rule
finds a mirror by the ``collection-mirror`` role or the ``items.parquet``
filename. A publisher who gets the role wrong and names the file something
else escapes both signals, so the asset reads as ordinary collection data.
``PTL-MIR-003`` reads the other evidence the metadata carries.

All three checks read metadata only. Whether the mirror's rows match the
collection's items is a bytes question, so it lives in the data pass
(``PTL-DAT-016``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from rashid_core._href import split_href
from rashid_core._media import PARQUET_MEDIA_TYPE, is_raster_data_asset
from rashid_core._stac import (
    MIRROR_ROLE,
    assets_of,
    declared_columns,
    is_mirror_asset,
    is_source_asset,
    mirror_assets,
    roles_of,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

#: Columns every stac-geoparquet row carries. ``assets`` is the decisive one.
#: An ordinary spatial table has no column of STAC asset objects.
_ITEM_COLUMNS = frozenset({"id", "geometry", "assets"})
#: Columns that only a STAC table has, as the second half of the signature.
_STAC_ONLY_COLUMNS = frozenset({"stac_version", "collection", "links"})
#: Role spellings a publisher reaches for in place of ``collection-mirror``.
_ITEM_ROLES = frozenset({"stac-items", "stac_items", "items", "item-mirror", "items-mirror"})
#: The word an item-mirror filename or asset key contains.
_ITEMS_WORD = "items"


def _scene_items(node: Node, graph: CatalogGraph) -> list[Node]:
    return [
        item
        for item in graph.items_of(node)
        if any(is_raster_data_asset(asset) for _pointer, _key, asset in assets_of(item))
    ]


def _declares_item_columns(node: Node, asset: dict[str, Any]) -> bool:
    """Whether the column list that reaches this asset is a STAC item schema.

    ``declared_columns`` reads the object, its properties, and the asset, so a
    collection that declares one list for several Parquet assets puts that
    list on each of them. Metadata cannot say which file holds the items, so
    rashid names every candidate rather than guess.
    """
    columns = declared_columns(node, asset)
    if not columns:
        return False
    names = {str(column.get("name", "")) for column in columns}
    return names >= _ITEM_COLUMNS and bool(_STAC_ONLY_COLUMNS & names)


def _names_items(key: str, asset: dict[str, Any]) -> bool:
    """Whether the asset key or the file it names contains the word ``items``."""
    if _ITEMS_WORD in key.casefold():
        return True
    href = asset.get("href")
    parsed = split_href(href) if isinstance(href, str) else None
    return parsed is not None and _ITEMS_WORD in parsed.path.rsplit("/", 1)[-1].casefold()


def _mirror_evidence(node: Node, key: str, asset: dict[str, Any]) -> str | None:
    """What makes one Parquet asset read as an item mirror, or None."""
    if _declares_item_columns(node, asset):
        return "it declares STAC item columns"
    if _ITEM_ROLES & {role.casefold() for role in roles_of(asset)}:
        return "a role names STAC items"
    if _names_items(key, asset):
        return "its name contains 'items'"
    return None


def _unmarked_mirrors(node: Node) -> list[tuple[str, str, dict[str, Any], str]]:
    """``(pointer, key, asset, evidence)`` for each mirror that carries no role.

    An ``is_mirror_asset`` asset is left out. ``PTL-MIR-002`` owns every
    mirror it recognizes, and two findings for one asset help nobody.
    """
    found: list[tuple[str, str, dict[str, Any], str]] = []
    for pointer, key, asset in assets_of(node):
        if asset.get("type") != PARQUET_MEDIA_TYPE or is_source_asset(asset):
            continue
        if is_mirror_asset(asset):
            continue
        evidence = _mirror_evidence(node, key, asset)
        if evidence is not None:
            found.append((pointer, key, asset, evidence))
    return found


class ItemMirrorPresentRule(Rule):
    """A raster collection with scene items publishes an items.parquet mirror.

    Scoped to the shape the spec names: items that carry raster data, which
    Portolan requires to be COGs. Raster intent is detected independently of
    a correct COG media type so ``PTL-AST-006`` and this rule can both report
    in one run. A collection
    whose single COG sits at collection level has no items and owes no
    mirror, and a vector or point-cloud collection is outside the ratified
    SHOULD (mirroring those is still incubating). SHOULD-level, so WARNING.

    A mirror that carries the wrong role is still a mirror. This rule accepts
    the evidence ``PTL-MIR-003`` reads, so the two never contradict each other
    on one collection.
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
        if mirror_assets(node) or _unmarked_mirrors(node):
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

    Fires only once a mirror exists in some form. A client finds the file by
    its role and reads it by its type, so getting either wrong hides the
    mirror from the readers it was written for.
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
    """A Parquet asset that holds STAC items carries the mirror role.

    PORTO-FMT-041 binds a published mirror. PTL-MIR-002 enforces it on every
    asset that ``is_mirror_asset`` recognizes, which means the
    ``collection-mirror`` role or the ``items.parquet`` filename. A publisher
    who writes neither leaves the mirror invisible to its readers. A client
    keys on the role to find the item index. tiles.portolan-sdi.org keys on it
    to build a mosaic of the collection's scenes. A survey of five raster
    catalogs in 2026-12 found three with the wrong role.

    The evidence here is weaker than a role or a filename, so the finding is
    a warning and PTL-MIR-002 keeps the clear cases. A ``source`` asset is an
    upstream original and owes no role.
    """

    id = "PTL-MIR-003"
    spec_ids = ("PORTO-FMT-041",)
    default_severity = Severity.WARNING
    description = (
        "a collection Parquet asset that holds STAC items should carry the collection-mirror role"
    )
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset, evidence in _unmarked_mirrors(node):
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
