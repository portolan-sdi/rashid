"""Collection-modeling rules (spec: core.md, Core Structure, Collections, Raster Collections).

One data file sits at collection level, several scenes sit on items, and collections never nest.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from rashid_core._media import TIFF_SUFFIXES, is_raster_data_asset
from rashid_core._stac import assets_of, is_partitioned, mirror_assets, roles_of
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

_HAS_DATA_ASSET = "has-data-asset"
_NO_DATA_ASSET = "no-data-asset"
_UNKNOWN = "unknown"

# core.md, Collections: IDs SHOULD use lowercase letters, digits, hyphens, and underscores, and
# start with a letter. A nested collection's ID is a POSIX path, so each segment is checked.
_ID_SEGMENT = re.compile(r"^[a-z][a-z0-9_-]*$")

# PORTO-CORE-071 binds a collection "holding multiple raster scenes": one stray file is a
# leftover, and a lone COG is a collection-level asset by PORTO-CORE-072.
_MIN_SCENES = 2

# Scenes count by raster intent, not a correct COG type, so a bad type cannot hide the defect.
# PTL-AST-006 owns the media-type finding.


class SingleFileCollectionRule(Rule):
    """A collection's only data file belongs at collection level, not in an item.

    Fires on one item with one data asset; partitioned and roleless collections are exempt.
    """

    id = "PTL-COL-001"
    spec_ids = ("PORTO-CORE-017", "PORTO-FMT-034")
    default_severity = Severity.ERROR
    description = "a single-file collection must expose its data as a collection-level asset"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        if is_partitioned(node):
            return
        if _data_asset_state(node) is not _NO_DATA_ASSET:
            return
        items = graph.items_of(node)
        if len(items) != 1 or graph.is_incomplete(node):
            return
        item = items[0]
        data_assets = [
            (key, asset) for _p, key, asset in assets_of(item) if "data" in roles_of(asset)
        ]
        if len(data_assets) != 1:
            return
        key, _asset = data_assets[0]
        yield self.finding(
            node,
            f"collection holds a single data file, but item {item.id or item.path!s} wraps it"
            f" as asset '{key}'; single-file collections carry their data at collection level",
            json_pointer=json_pointer("assets"),
            fix_hint=f"move the item's '{key}' asset into the collection's assets, then delete"
            f" the item JSON, its directory, and the collection's rel:'item' link to it",
        )


class RasterSceneItemRule(Rule):
    """Scene COGs belong on items; only a lone COG sits at collection level (PORTO-CORE-071/072).

    Fires on 2+ collection COGs, or one beside COG items; a COG in a lone item is PTL-COL-001's.
    """

    id = "PTL-COL-004"
    spec_ids = ("PORTO-CORE-071", "PORTO-CORE-072")
    default_severity = Severity.ERROR
    description = "raster scenes belong on items; only a single-COG collection carries one itself"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        keys = _raster_asset_keys(node)
        if len(keys) > 1:
            listed = ", ".join(f"'{key}'" for key in keys)
            yield self.finding(
                node,
                f"collection lists {len(keys)} scene COGs as collection-level assets"
                f" ({listed}); each raster scene belongs on its own item",
                json_pointer=json_pointer("assets"),
                fix_hint="create one item per scene, move each COG onto its item as an"
                " item-level asset with that scene's geometry and datetime, and link the"
                " items from the collection with rel:'item'",
            )
            return
        if not keys:
            return
        scene_items = [item for item in graph.items_of(node) if _raster_asset_keys(item)]
        if not scene_items:
            return
        names = ", ".join(str(item.id or item.path) for item in scene_items[:3])
        yield self.finding(
            node,
            f"collection exposes COG asset '{keys[0]}' at collection level while items"
            f" ({names}) carry scene COGs; a collection-level COG is only for a"
            " single-COG collection, which has no item directory",
            json_pointer=json_pointer("assets", keys[0]),
            fix_hint=f"move the '{keys[0]}' asset onto an item of its own alongside the"
            " other scenes",
        )


class MissingItemTreeRule(Rule):
    """A collection whose undeclared scene files or item mirror imply items must publish them.

    Undeclared scenes on disk outrank a mirror; once item JSON exists, PTL-LNK-002 takes over.
    """

    id = "PTL-COL-005"
    spec_ids = ("PORTO-CORE-015", "PORTO-CORE-032", "PORTO-CORE-071", "PORTO-FMT-042")
    default_severity = Severity.ERROR
    description = "a collection whose scene files or item mirror imply items must publish them"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        # A partitioned collection MAY leave its parts off items
        # (PORTO-CORE-021), so partition files are not scenes.
        if is_partitioned(node):
            return
        # items_of, not children_of: the spec lets a catalog below a
        # collection organize its items, and those items still count.
        if graph.items_of(node) or graph.is_incomplete(node):
            return
        scenes = _undeclared_scene_files(node, graph)
        if len(scenes) >= _MIN_SCENES:
            yield self.finding(
                node,
                f"collection directory holds {len(scenes)} raster scene file(s)"
                f" ({_name_some(scenes)}) but the collection publishes no items:"
                " no item JSON, no item directory, and no rel:'item' link"
                " (PORTO-CORE-015, PORTO-CORE-032, PORTO-CORE-071)",
                json_pointer=json_pointer("links"),
                fix_hint="create one item per scene, each in its own subdirectory,"
                " carrying that scene's COG as an item-level asset with its own"
                " geometry and datetime, and add a rel:'item' link to each",
            )
            return
        for pointer, key, _asset in mirror_assets(node):
            yield self.finding(
                node,
                f"collection registers item mirror '{key}' but publishes no items;"
                " the mirror is a derived copy and the item JSON remains the"
                " normative representation (PORTO-CORE-015, PORTO-CORE-032,"
                " PORTO-FMT-042)",
                json_pointer=pointer,
                fix_hint="write one item JSON per mirror row into its own subdirectory,"
                " add a rel:'item' link to each, and regenerate the mirror from them",
            )
            return


class NestedCollectionRule(Rule):
    """Collections are leaves; a collection inside a collection is forbidden.

    A catalog may sit below a collection, so the check walks the whole containment chain.
    """

    id = "PTL-COL-002"
    spec_ids = ("PORTO-CORE-004", "PORTO-CORE-014", "PORTO-CORE-018")
    default_severity = Severity.ERROR
    description = "collections must never nest: no collection may contain another collection"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        ancestor = graph.enclosing_collection_of(node)
        if ancestor is not None:
            yield self.finding(
                node,
                f"collection is nested inside collection"
                f" '{ancestor.id or ancestor.path!s}'; collections must be one level deep",
                fix_hint="restructure so intermediate levels are catalogs"
                " and collections are leaves",
            )


class CollectionIdRule(Rule):
    """Collection IDs follow the naming convention and are unique (SHOULD, so a WARNING).

    Uniqueness is per language tree: translations of one collection share its ID.
    """

    id = "PTL-COL-003"
    spec_ids = ("PORTO-CORE-016", "PORTO-CORE-080")
    default_severity = Severity.WARNING
    description = (
        "collection IDs should be lowercase [a-z0-9_-], start with a letter, and be unique"
    )
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        if node.id is None:
            return  # the structural pass reports a missing id
        if not all(_ID_SEGMENT.match(segment) for segment in node.id.split("/")):
            yield self.finding(
                node,
                f"collection id '{node.id}' does not follow the naming convention"
                " (lowercase letters, numbers, hyphens, underscores; starts with a letter)",
                json_pointer=json_pointer("id"),
                fix_hint="rename the id to lowercase, replacing spaces and other characters"
                " with hyphens, e.g. 'road-centerlines-2024'",
                actual=node.id,
            )
        # Report a duplicate on every collection after the first, so the first
        # occurrence (in path order) stays clean and each clash is flagged once.
        here = (graph.language_root_of(node), graph.lost_translations(node.path))
        for other in graph.iter("collection"):
            if other is node or other.id != node.id or other.path >= node.path:
                continue
            # The same id is correct in another language tree, and a lost root can make one.
            if (graph.language_root_of(other), graph.lost_translations(other.path)) == here:
                yield self.finding(
                    node,
                    f"collection id '{node.id}' is not unique within the catalog"
                    f" (also used by '{other.path}')",
                    json_pointer=json_pointer("id"),
                    fix_hint="give this collection a distinct id, e.g. prefix it with its"
                    " parent catalog's name",
                    actual=node.id,
                )
                return


def _name_some(names: list[str], limit: int = 3) -> str:
    """The first few names, with a count standing in for the rest."""
    shown = ", ".join(names[:limit])
    remaining = len(names) - limit
    return f"{shown}, and {remaining} more" if remaining > 0 else shown


def _declared_filenames(node: Node) -> set[str]:
    """Basenames of every href the collection's own assets declare.

    Role is ignored: a kept GeoTIFF (PORTO-FMT-035) or an alternate (PORTO-CORE-031) is declared too.
    """
    declared: set[str] = set()
    for _pointer, _key, asset in assets_of(node):
        href = asset.get("href")
        if isinstance(href, str) and href:
            declared.add(href.rsplit("/", 1)[-1])
    return declared


def _undeclared_scene_files(node: Node, graph: CatalogGraph) -> list[str]:
    """Raster files beside the collection that no asset of it declares."""
    listing = graph.dir_listing.get(node.path.parent, set())
    declared = _declared_filenames(node)
    return sorted(
        name for name in listing if name.lower().endswith(TIFF_SUFFIXES) and name not in declared
    )


def _raster_asset_keys(node: Node) -> list[str]:
    """Keys of the node's primary raster assets, in declaration order."""
    return [key for _pointer, key, asset in assets_of(node) if is_raster_data_asset(asset)]


def _data_asset_state(node: Node) -> str:
    """Whether the collection exposes its data itself, and whether that is knowable."""
    for _pointer, _key, asset in assets_of(node):
        roles = roles_of(asset)
        if not roles:
            return _UNKNOWN
        if "data" in roles:
            return _HAS_DATA_ASSET
    return _NO_DATA_ASSET
