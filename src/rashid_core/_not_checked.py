"""What a run left out, for the text report and the JSON report."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import PurePosixPath

from rashid_core._jsonschema import schema_nodes
from rashid_core._media import is_zarr_store_asset
from rashid_core._stac import asset_refers_to_self, assets_of
from rashid_core.catalog import Absence, CatalogGraph
from rashid_core.config import RulesConfig
from rashid_core.data.reader import LocalOnlyReader
from rashid_core.extensions import declared_extensions, unfetched_schemas
from rashid_core.ids import STR_UNAVAILABLE
from rashid_core.registry import CHECKS, check_ids
from rashid_core.report import NotChecked
from rashid_core.rule import Rule


def files_not_read(
    graph: CatalogGraph, scope: str | None, *, disabled: bool, offline: bool
) -> list[NotChecked]:
    """The files that the data pass left out; ``disabled`` says that no data rule was enabled."""
    found: list[NotChecked] = []
    if scope == "none":
        reason = "disabled" if disabled else "no_data"
        assets, globs = _declared(graph)
        found += [
            NotChecked("assets", assets, reason),
            NotChecked("partition_globs", globs, reason),
        ]
    elif scope == "local":
        reason = "offline" if offline else "local_scope"
        assets, globs = LocalOnlyReader(graph).count_unread()
        found += [
            NotChecked("remote_assets", assets, reason),
            NotChecked("remote_partition_globs", globs, reason),
        ]
    absences = Counter(graph.absences.values())
    for absence in (Absence.IGNORED, Absence.POINTER, Absence.SPARSE):
        found.append(NotChecked("files", absences[absence], absence.value))
    unexplained = (Absence.MISSING, Absence.EMPTY, Absence.UNCLEAR)
    absent = sum(absences[absence] for absence in unexplained)
    found.append(NotChecked("files", absent, Absence.MISSING.value))
    found.append(NotChecked("directories", len(set(_directories(graph))), "directory"))
    return [left_out for left_out in found if left_out.count]


def collections_not_read(graph: CatalogGraph, ran: Sequence[str]) -> list[NotChecked]:
    """What the data and live passes left alone, because the caller chose other collections."""
    if graph.selected is None or not {"data", "live"} & set(ran):
        return []
    catalogs = sum(1 for _ in graph.iter("catalog")) if "live" in ran else 0
    total = sum(1 for _ in graph.iter("collection"))
    left_out = total - sum(1 for _ in graph.checked("collection"))
    found = [
        NotChecked("collections", left_out, "collection", total=total),
        NotChecked("catalogs", catalogs, "collection"),
        NotChecked("collection_ids", len(graph.unmatched), "not_found", graph.unmatched),
    ]
    return [entry for entry in found if entry.count]


def schemas_not_fetched(graph: CatalogGraph) -> list[NotChecked]:
    """The extension schemas that an offline run did not fetch."""
    uris = unfetched_schemas(graph)
    return [NotChecked("extension_schemas", len(uris), "offline", uris)] if uris else []


def schemas_not_used(
    graph: CatalogGraph, *, structural: bool, extensions: bool
) -> list[NotChecked]:
    """The schemas that the caller's options left out."""
    objects = 0 if structural else sum(1 for _ in schema_nodes(graph))
    declared = 0 if extensions else len(declared_extensions(graph))
    found = [
        NotChecked("objects", objects, "no_structural"),
        NotChecked("extension_schemas", declared, "no_extensions"),
    ]
    return [left_out for left_out in found if left_out.count]


def disabled_rules(config: RulesConfig, rules: Sequence[Rule]) -> list[NotChecked]:
    """The checks that the configuration disables; no configuration hides what ``always`` holds."""
    always = check_ids("runner") | {STR_UNAVAILABLE}
    known = {*CHECKS, *(rule.id for rule in rules)}
    names = tuple(sorted(config.disabled & known - always))
    return [NotChecked("rules", len(names), "disabled", names)] if names else []


def _directories(graph: CatalogGraph) -> Iterator[PurePosixPath]:
    """The directories that assets name; the checks read files and Zarr stores only."""
    for node in graph.iter("collection", "item"):
        for _pointer, _key, asset in assets_of(node):
            href = asset.get("href")
            path = graph.local_path(node, href) if isinstance(href, str) and href else None
            if path in graph.dir_listing and not is_zarr_store_asset(asset):
                yield path


def _declared(graph: CatalogGraph) -> tuple[int, int]:
    """How many assets, except the object itself, and how many partition globs there are."""
    assets = globs = 0
    for node in graph.iter("collection", "item"):
        globs += isinstance(node.data.get("partition:glob"), str)
        for _pointer, _key, asset in assets_of(node):
            href = asset.get("href")
            assets += isinstance(href, str) and not asset_refers_to_self(node, href, graph)
    return assets, globs
