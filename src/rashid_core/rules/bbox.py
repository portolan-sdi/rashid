"""Bounding-box sanity rules (spec: core.md, Bounding Boxes and Spatial Extent)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from rashid_core._stac import bboxes_of
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity
from rashid_core.rule import Rule

# DBL_MAX and friends written out by broken exporters as "effectively
# infinite" sentinels. Anything at or beyond this magnitude is garbage.
_SENTINEL_MAGNITUDE = 1.7e308
_MAX_LON = 180
_MAX_LAT = 90
# [west, south, east, north]; a 3D bbox adds zmin and zmax.
_BBOX_2D = 4


class BboxValidRule(Rule):
    """Every bbox is finite, sentinel-free, in WGS84 range, with south <= north."""

    id = "PTL-BBX-001"
    spec_ids = ("PORTO-CORE-041",)
    default_severity = Severity.ERROR
    description = "bboxes must be finite WGS84 coordinates with south <= north"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, box in bboxes_of(node):
            yield from self._check_bbox(node, pointer, box)

    def _check_bbox(self, node: Node, pointer: str, box: Any) -> Iterable[Finding]:
        values = self._numeric_values(node, pointer, box)
        if isinstance(values, Finding):
            yield values
            return
        invalid = self._nonfinite_finding(node, pointer, values)
        if invalid is not None:
            yield invalid
            return
        yield from self._range_findings(node, pointer, values)

    def _numeric_values(self, node: Node, pointer: str, box: Any) -> list[int | float] | Finding:
        """Validate array shape and number types, stopping at the first fault."""
        if not isinstance(box, list) or len(box) not in (4, 6):
            return self.finding(
                node,
                f"bbox must be an array of 4 or 6 numbers, got {box!r}",
                json_pointer=pointer,
                fix_hint="replace the value with [west, south, east, north] in WGS84 degrees"
                " (or [west, south, min_elev, east, north, max_elev])",
                actual=box,
            )
        values: list[int | float] = []
        for value in box:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return self.finding(
                    node,
                    f"bbox contains a non-numeric value: {value!r}",
                    json_pointer=pointer,
                    fix_hint="replace the entry with an unquoted WGS84 degree value",
                    actual=value,
                )
            # Not as a float: an integer can be past the largest one, or lose precision.
            values.append(value)
        return values

    def _nonfinite_finding(
        self, node: Node, pointer: str, values: list[int | float]
    ) -> Finding | None:
        """Reject the first nonfinite or sentinel coordinate."""
        for value in values:
            if isinstance(value, float) and not math.isfinite(value):
                return self.finding(
                    node,
                    f"bbox contains a NaN or infinite value: {value!r}",
                    json_pointer=pointer,
                    fix_hint="recompute the bbox from the data's geometries and write finite"
                    " WGS84 degrees",
                )
            if abs(value) >= _SENTINEL_MAGNITUDE:
                return self.finding(
                    node,
                    f"bbox contains an effectively-infinite sentinel value: {value!r}",
                    json_pointer=pointer,
                    fix_hint="recompute the bbox from the data's geometries; the exporter wrote"
                    " a placeholder instead of a real extent",
                    actual=value,
                )
        return None

    def _range_findings(
        self, node: Node, pointer: str, values: list[int | float]
    ) -> Iterable[Finding]:
        """Check WGS84 ranges and coordinate ordering after structural validation."""
        if len(values) == _BBOX_2D:
            west, south, east, north = values
            elevations: tuple[float, float] | None = None
        else:
            west, south, zmin, east, north, zmax = values
            elevations = (zmin, zmax)
        for name, lon in (("west", west), ("east", east)):
            if not -_MAX_LON <= lon <= _MAX_LON:
                yield self.finding(
                    node,
                    f"bbox {name} longitude {lon} outside WGS84 range [-180, 180]",
                    json_pointer=pointer,
                    fix_hint="reproject the extent to EPSG:4326; bbox coordinates are decimal"
                    " degrees, not projected units",
                    actual=lon,
                )
        for name, lat in (("south", south), ("north", north)):
            if not -_MAX_LAT <= lat <= _MAX_LAT:
                yield self.finding(
                    node,
                    f"bbox {name} latitude {lat} outside WGS84 range [-90, 90]",
                    json_pointer=pointer,
                    fix_hint="reproject the extent to EPSG:4326; bbox coordinates are decimal"
                    " degrees, not projected units",
                    actual=lat,
                )
        if south > north:
            yield self.finding(
                node,
                f"bbox south ({south}) is greater than north ({north})",
                json_pointer=pointer,
                fix_hint="swap the two latitudes; bbox order is [west, south, east, north]",
                expected=[north, south],
                actual=[south, north],
            )
        # west > east is legal: it means the bbox crosses the antimeridian.
        if elevations is not None and elevations[0] > elevations[1]:
            yield self.finding(
                node,
                f"bbox minimum elevation ({elevations[0]}) exceeds maximum ({elevations[1]})",
                json_pointer=pointer,
                fix_hint="swap the two elevations; 6-element bbox order is"
                " [west, south, min_elev, east, north, max_elev]",
                expected=[elevations[1], elevations[0]],
                actual=[elevations[0], elevations[1]],
            )
