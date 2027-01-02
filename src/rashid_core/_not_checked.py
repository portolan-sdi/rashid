"""What a run left out, for the text report and the JSON report."""

from __future__ import annotations

from collections.abc import Sequence

from rashid_core._absence import absent_assets
from rashid_core._jsonschema import schema_nodes
from rashid_core._stac import asset_refers_to_self, assets_of
from rashid_core.catalog import CatalogGraph
from rashid_core.config import RulesConfig
from rashid_core.data.reader import LocalOnlyReader
from rashid_core.extensions import declared_extensions
from rashid_core.ids import STR_UNAVAILABLE
from rashid_core.registry import CHECKS, check_ids
from rashid_core.report import NotChecked
from rashid_core.rule import Rule


def files_not_read(graph: CatalogGraph, scope: str | None, *, disabled: bool) -> list[NotChecked]:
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
        assets, globs = LocalOnlyReader(graph).count_unread()
        found += [
            NotChecked("remote_assets", assets, "local_scope"),
            NotChecked("remote_partition_globs", globs, "local_scope"),
        ]
    absent = {asset.path or (asset.node.path, asset.href) for asset in absent_assets(graph)}
    found.append(NotChecked("files", len(absent), "absent"))
    return [left_out for left_out in found if left_out.count]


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


def _declared(graph: CatalogGraph) -> tuple[int, int]:
    """How many assets, except the object itself, and how many partition globs there are."""
    assets = globs = 0
    for node in graph.iter("collection", "item"):
        globs += isinstance(node.data.get("partition:glob"), str)
        for _pointer, _key, asset in assets_of(node):
            href = asset.get("href")
            assets += isinstance(href, str) and not asset_refers_to_self(node, href, graph)
    return assets, globs
