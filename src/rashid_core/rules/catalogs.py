"""Catalog-organization rules (spec: core.md, Nested Catalogs, Flat Collections).

PORTO-CORE-078 is a SHOULD on catalogs and collections alike, so a WARNING.
"""

from __future__ import annotations

from collections.abc import Iterable

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity
from rashid_core.rule import Rule

# The spec's threshold, counted over ungrouped children only.
_FANOUT_THRESHOLD = 20


class SubcatalogFanoutRule(Rule):
    """A catalog or collection groups its children at twenty or more of them.

    Child catalogs are the grouping, so only the ungrouped collections and items count.
    """

    id = "PTL-CAT-001"
    spec_ids = ("PORTO-CORE-078",)
    default_severity = Severity.WARNING
    description = (
        "a catalog or collection with twenty or more ungrouped children should use subcatalogs"
    )
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        ungrouped = [child for child in graph.children_of(node) if child.kind != "catalog"]
        if len(ungrouped) < _FANOUT_THRESHOLD:
            return
        yield self.finding(
            node,
            f"{node.kind} holds {len(ungrouped)} children with no subcatalog grouping them;"
            " a flat list this long is hard to browse",
            fix_hint="group the children under thematic subcatalogs, each with its own"
            " catalog.json, and relink this object to those subcatalogs",
            actual=len(ungrouped),
            expected=f"fewer than {_FANOUT_THRESHOLD}",
        )
