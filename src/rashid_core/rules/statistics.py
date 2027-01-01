"""Band statistics that hold the start values of an exporter, not a result."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any, TypeGuard

from rashid_core._stac import BAND_FIELDS, SENTINEL_MAGNITUDE, assets_of, is_source_asset
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule


class PlaceholderStatisticsRule(Rule):
    """A minimum of DBL_MAX or a maximum of -DBL_MAX: no pixel was read.

    A mean and a standard deviation of 0 are correct for a band of zeros, so they alone pass.
    """

    id = "PTL-DAT-028"
    default_severity = Severity.ERROR
    description = "band statistics must be computed, not placeholders such as DBL_MAX"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, name, statistics in _band_statistics(node):
            bounds = {key: statistics.get(key) for key in ("minimum", "maximum")}
            minimum, maximum = bounds.values()
            if _is_number(minimum) and minimum >= SENTINEL_MAGNITUDE:
                found = f"minimum {minimum}"
            elif _is_number(maximum) and maximum <= -SENTINEL_MAGNITUDE:
                found = f"maximum {maximum}"
            else:
                continue
            yield self.finding(
                node,
                f"{name} has placeholder statistics: its {found} is the start value of a"
                " calculation that read no pixel",
                json_pointer=json_pointer("statistics", prefix=pointer),
                fix_hint="compute the statistics from the pixels, or remove the statistics object",
                # An infinite value is not valid in the JSON report.
                actual={key: _reportable(value) for key, value in bounds.items()},
            )


def _reportable(value: object) -> object:
    finite = _is_number(value) and (isinstance(value, int) or math.isfinite(value))
    return value if finite or value is None else repr(value)


def _is_number(value: object) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _band_statistics(node: Node) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """(pointer, name, statistics) of each asset, item or collection, and of each of its bands."""
    holders: list[tuple[str, str, Any]] = [("", node.kind, node.data)]
    holders.append((json_pointer("properties"), node.kind, node.data.get("properties")))
    holders.append((json_pointer("summaries"), node.kind, node.data.get("summaries")))
    assets = [(pointer, f"asset '{key}'", asset) for pointer, key, asset in assets_of(node)]
    templates = node.data.get("item_assets")
    for key, template in (templates if isinstance(templates, dict) else {}).items():
        if isinstance(template, dict):
            assets.append((json_pointer("item_assets", key), f"item_assets '{key}'", template))
    # Nobody has to correct the bytes of a source original.
    holders += [asset for asset in assets if not is_source_asset(asset[2])]
    for pointer, name, holder in holders:
        if not isinstance(holder, dict):
            continue
        if isinstance(own := holder.get("statistics"), dict):
            yield pointer, name, own
        for field in BAND_FIELDS:
            bands = holder.get(field)
            for index, band in enumerate(bands if isinstance(bands, list) else []):
                statistics = band.get("statistics") if isinstance(band, dict) else None
                if isinstance(statistics, dict):
                    place = json_pointer(field, index, prefix=pointer)
                    yield place, f"{name} band {index + 1}", statistics
