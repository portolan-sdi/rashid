"""Shared spatial metadata, bounds, and CRS comparisons."""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from pyproj.network import (  # type: ignore[attr-defined]
    is_network_enabled,
    set_network_enabled,
)

from rashid_core._media import is_overview_asset
from rashid_core._stac import is_integer, is_mirror_asset, roles_of
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import Locator
from rashid_core.data.storage import PMTILES_MAGIC
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Severity, json_pointer

# bbox comparison tolerance in degrees (~1 km); absorbs rounding and
# reprojection gridding so only genuine divergence trips PTL-DAT-005.
_BBOX_TOL = 0.01
_LENGTH_TOL = 1000.0  # The same in metres, for a bbox in the units of a projected CRS.
_WGS84 = 4326
_PMTILES_HEADER_BYTES = 127
# [minx, miny, maxx, maxy], or with z: [minx, miny, minz, maxx, maxy, maxz].
BBOX_2D = 4
BBOX_3D = 6

# Points per bbox edge when reprojecting: a projected edge curves in WGS84 and its extremes
# usually fall between the corners.
_DENSIFY_PTS = 21

# Rounding noise, in degrees, on a box edge that lies on the antimeridian.
_EDGE_NOISE = 1e-9

# A CRS draws a pole as one point when its meridians end within this many CRS units of each
# other, and a latitude this close to 90 degrees is the pole.
_POLE_SPREAD = 1000.0
_POLE_LATITUDE = 90 - 1e-6

# Longitude is a circle. Boxes are compared unrolled: east >= west, and east can pass 180.
_TURN = 360.0


@contextmanager
def no_grid_downloads() -> Iterator[None]:
    """Turn off the network of PROJ, in every thread."""
    allowed = is_network_enabled()
    set_network_enabled(active=False)
    try:
        yield
    finally:
        set_network_enabled(active=allowed)


@dataclass(frozen=True)
class _EpsgDeclaration:
    """The EPSG code of a declared CRS and the document node that declares it.

    ``pointer`` is ``None`` when the asset declares it; else it locates the inherited field.
    """

    value: int
    pointer: str | None
    field: str = "proj:epsg"

    def __str__(self) -> str:
        """The declaration as a message names it: ``proj:code EPSG:3857``."""
        return f"{self.field} {self.as_written(self.value) or f'EPSG:{self.value}'}"

    def as_written(self, code: int) -> int | str | None:
        """``code`` as the value of the field; None if the field holds a whole CRS definition."""
        if self.field == "proj:epsg":
            return code
        return f"EPSG:{code}" if self.field == "proj:code" else None


@dataclass(frozen=True)
class Geo:
    """Actual spatial metadata read from an asset's bytes."""

    bbox: list[float] | None
    epsg: int | None
    crs: Any | None  # pyproj CRS, when EPSG alone doesn't capture it
    # Whether ``bbox`` is tight to the data (a geometry column) or only contains it (a raster
    # grid, whose nodata collar can be wide).
    tight: bool = True
    # Reads the boxes of the row groups behind ``bbox``, for a file that can state them.
    parts: Callable[[], Sequence[Sequence[float]]] | None = None


@dataclass(frozen=True)
class Wgs84Bounds:
    """Where the WGS84 envelope of an asset's data must lie: inside ``outer``, around ``inner``.

    ``outer`` is unrolled; ``inner`` shares its turn, and is None for a loose bbox.
    """

    outer: list[float]
    inner: list[float] | None
    reprojected: bool = False
    # A plain min/max box cannot say that its data is split at the seam; a west > east one can.
    min_max: bool = True
    parts: tuple[Wgs84Bounds, ...] = ()


def unreadable_spatial_metadata(key: str, error: str, *, subject: str | None = None) -> DataDefect:
    subject = subject or f"asset '{key}'"
    return DataDefect(
        DAT_CONSISTENCY,
        Severity.INFO,
        f"{subject} spatial metadata could not be read ({error})",
        key,
    )


def check_collection_extent(
    node: Node, bounds: list[Wgs84Bounds], *, complete: bool = True
) -> list[DataDefect]:
    declared = declared_bbox(node)
    if node.kind != "collection" or not bounds or declared is None:
        return []
    outers = [box.outer for box in bounds]
    # Unread assets can extend the union, so only a missed asset can contradict the extent.
    contained = not complete or _is_extent_of(declared, bounds)
    if contained and all(_reaches(declared, box) for box in bounds):
        return []
    return [
        DataDefect(
            DAT_CONSISTENCY,
            Severity.WARNING,
            f"collection '{node.id}' declared bbox {format_bbox(declared)} is inconsistent with "
            f"its asset union {format_bbox(wrapped_bbox(shortest_arc_union(outers)))}",
            "",
            json_pointer=json_pointer("extent", "spatial", "bbox", 0),
        )
    ]


def epsg_defect(node: Node, key: str, declared: _EpsgDeclaration, actual: int) -> DataDefect:
    """Fault the document node that carries the declaration, not its inheritor.

    Inherited values are faulted where written; ``expected`` is the file CRS, ``actual`` the field.
    """
    if declared.pointer is None:
        return DataDefect(
            DAT_CONSISTENCY,
            Severity.WARNING,
            f"asset '{key}' declares {declared} but its data is EPSG:{actual}",
            key,
            expected=declared.as_written(actual),
            actual=declared.as_written(declared.value),
        )
    where = (
        "in its properties"
        if declared.pointer.startswith(json_pointer("properties"))
        else "at its root"
    )
    return DataDefect(
        DAT_CONSISTENCY,
        Severity.WARNING,
        f"{node.kind} '{node.id}' declares {declared} {where}, which its "
        f"assets inherit, but the asset data is EPSG:{actual}",
        key,
        json_pointer=declared.pointer,
        expected=declared.as_written(actual),
        actual=declared.as_written(declared.value),
    )


def bbox_mismatch_message(
    key: str, declared: list[float], bounds: Wgs84Bounds, epsg: int | None
) -> str:
    """Say what the declared bbox had to satisfy, not just that it failed."""
    if bounds.inner is None:
        return (
            f"asset '{key}' declared bbox {format_bbox(declared)} is not contained by the "
            f"asset's extent {format_bbox(bounds.outer)}"
        )
    if not bounds.reprojected:
        return (
            f"asset '{key}' data bbox {format_bbox(bounds.outer)} does not match the "
            f"declared bbox {format_bbox(declared)}"
        )
    return (
        f"asset '{key}' declared bbox {format_bbox(declared)} is inconsistent with its "
        f"EPSG:{epsg} data, whose envelope contains {format_bbox(bounds.inner)} and "
        f"lies within {format_bbox(bounds.outer)}"
    )


def bbox_union(
    bboxes: Sequence[Sequence[float]],
) -> tuple[float, float, float, float]:
    return (
        min(b[0] for b in bboxes),
        min(b[1] for b in bboxes),
        max(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
    )


def shortest_arc_union(bboxes: Sequence[Sequence[float]]) -> list[float]:
    """The WGS84 union that leaves out the widest longitude gap, as an unrolled box."""
    return _shortest_arcs(bboxes)[0]


def _shortest_arcs(bboxes: Sequence[Sequence[float]]) -> list[list[float]]:
    """Every shortest union: gaps that are equally wide leave a choice of arcs."""
    boxes = [_unrolled(bbox) for bbox in bboxes]
    _, south, _, north = bbox_union(boxes)
    if not all(math.isfinite(v) for box in boxes for v in box):
        return [list(bbox_union(boxes))]
    arcs = sorted((box[0] % _TURN, _width(box)) for box in boxes)
    reached = max(west + width for west, width in arcs) - _TURN
    gaps: list[tuple[float, float]] = []
    for west, width in arcs:
        gaps.append((west - reached, west - _TURN if west >= _TURN / 2 else west))
        reached = max(reached, west + width)
    widest = max(gap for gap, _ in gaps)
    if widest <= 0:
        return [[-180.0, south, 180.0, north]]
    return [
        [west, south, west + _TURN - gap, north]
        for gap, west in gaps
        if gap > 0 and gap >= widest - _BBOX_TOL
    ]


def wrapped_bbox(bbox: list[float]) -> list[float]:
    """The bbox as STAC writes it: within [-180, 180], west > east across the antimeridian."""
    box = _unrolled(bbox)
    if _is_full(box):
        return [-180.0, box[1], 180.0, box[3]]
    west, south, east, north = _aligned(box, 0.0)
    if west < -180 - _BBOX_TOL:
        west += _TURN
    elif east > 180 + _BBOX_TOL:
        east -= _TURN
    return [max(west, -180.0), south, min(east, 180.0), north]


def _crosses(box: Sequence[float]) -> bool:
    west, _, east, _ = _aligned(box, 0.0)
    return not _is_full(box) and (west < -180 - _EDGE_NOISE or east > 180 + _EDGE_NOISE)


def _unrolled(bbox: Sequence[float]) -> list[float]:
    west, south, east, north = bbox[:4]
    return [west, south, east + _TURN if east < west else east, north]


def _width(box: Sequence[float]) -> float:
    return box[2] - box[0]


def _centre(box: Sequence[float]) -> float:
    return (box[0] + box[2]) / 2


def _is_full(box: Sequence[float]) -> bool:
    """Every longitude is inside the box or within the tolerance of it."""
    return _width(box) >= _TURN - 2 * _BBOX_TOL


def _whole_turns(longitude: float, target: float) -> float:
    """The whole turns, in degrees, that bring ``longitude`` nearest to ``target``."""
    turns = (target - longitude) / _TURN
    return _TURN * round(turns) if math.isfinite(turns) else 0.0


def _aligned(box: Sequence[float], target: float) -> list[float]:
    shift = _whole_turns(_centre(box), target)
    return [box[0] + shift, box[1], box[2] + shift, box[3]]


def geo_from_pmtiles(located: Locator) -> Geo | None:
    with located.open_binary() as handle:
        header = handle.read(_PMTILES_HEADER_BYTES)
    if len(header) < _PMTILES_HEADER_BYTES or header[:7] != PMTILES_MAGIC:
        return None
    # v3 header: min/max lon/lat are int32 E7 at byte offsets 102, 106, 110, 114.
    min_lon, min_lat, max_lon, max_lat = struct.unpack_from("<iiii", header, 102)
    bbox = [min_lon / 1e7, min_lat / 1e7, max_lon / 1e7, max_lat / 1e7]
    return Geo(bbox=bbox, epsg=_WGS84, crs=CRS.from_epsg(_WGS84))


def as_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, list) or len(bbox) < BBOX_2D:
        return None
    try:
        values = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    # Drop any z coordinates: [minx, miny, (minz,) maxx, maxy, (maxz)].
    if len(values) == BBOX_3D:
        return [values[0], values[1], values[3], values[4]]
    return values[:4]


def wgs84_bounds(geo: Geo) -> Wgs84Bounds | None:
    """Bracket the WGS84 envelope of the data; None if its bounds have no place in WGS84."""
    try:
        return _wgs84_bounds(geo)
    except ProjError:  # the surface of another planet, or a bbox that the projection cannot hold
        return None


def _wgs84_bounds(geo: Geo) -> Wgs84Bounds | None:
    if geo.bbox is None:
        return None
    transformer = None
    if geo.crs is not None and geo.epsg != _WGS84:
        transformer = Transformer.from_crs(geo.crs, CRS.from_epsg(_WGS84), always_xy=True)
    bounds = _bracket(transformer, geo.crs, geo.bbox, tight=geo.tight)
    if bounds is None or geo.parts is None or not bounds.min_max:
        return bounds
    if _width(bounds.outer) < _TURN / 2:
        return bounds  # no narrower bbox can join both of its ends
    parts = [_bracket(transformer, geo.crs, part, tight=True) for part in geo.parts()]
    return replace(bounds, parts=tuple(part for part in parts if part is not None))


def _bracket(
    transformer: Transformer | None, crs: Any, native: Sequence[float], *, tight: bool
) -> Wgs84Bounds | None:
    # The longitudes of a derived CRS, such as a rotated pole, are not WGS84 longitudes.
    geographic = crs is None or (crs.is_geographic and not crs.is_derived)
    bbox = _unrolled(native) if geographic else list(native[:4])
    min_max = bbox[2] == native[2]
    if transformer is None:
        return Wgs84Bounds(outer=bbox, inner=bbox if tight else None, min_max=min_max)
    poles = _pole_points(transformer) if crs.is_projected else []
    if geographic:
        # transform_bounds wraps some points past 180 and not others; the edges hold the extremes.
        edges = _reprojected_edges(transformer, bbox, None)
        if edges is None:
            return None
        outer = [
            min(min(lons) for lons, _ in edges),
            min(min(lats) for _, lats in edges),
            max(max(lons) for lons, _ in edges),
            max(max(lats) for _, lats in edges),
        ]
    else:
        minx, miny, maxx, maxy = bbox
        outer = list(transformer.transform_bounds(minx, miny, maxx, maxy, densify_pts=_DENSIFY_PTS))
        # West > east crosses the antimeridian, where writers state several forms: not checked.
        if not all(math.isfinite(v) for v in outer) or outer[0] > outer[2]:
            return None
        outer = _with_nearest_latitudes(outer, transformer, bbox, poles)
        edges = _reprojected_edges(transformer, bbox, _centre(outer), poles) if tight else None
        if tight and edges is None:
            return None
    inner = _inner_bounds(edges) if tight and edges is not None else None
    if inner and poles and max(-outer[1], outer[3]) >= _POLE_LATITUDE:
        # All meridians meet at a pole, so an edge pins no longitude: each bbox covers this range.
        inner = [180.0, inner[1], -180.0, inner[3]]
    return Wgs84Bounds(outer=outer, inner=inner, reprojected=True, min_max=min_max)


_Edge = tuple[list[float], list[float]]
_Point = tuple[float, float]


def _pole_points(transformer: Transformer) -> list[_Point]:
    """Where the source CRS draws each pole, for a pole that it draws as one point."""
    points: list[_Point] = []
    for latitude in (-90.0, 90.0):
        xs, ys = transformer.transform(
            [-90.0, 0.0, 90.0, 180.0], [latitude] * 4, direction="INVERSE"
        )
        if not all(math.isfinite(v) for v in (*xs, *ys)):
            continue
        if max(max(xs) - min(xs), max(ys) - min(ys)) < _POLE_SPREAD:
            points.append((xs[1], ys[1]))
    return points


def _nearest(point: _Point, x0: float, y0: float, x1: float, y1: float) -> _Point:
    return min(max(point[0], x0), x1), min(max(point[1], y0), y1)


def _with_nearest_latitudes(
    outer: list[float], transformer: Transformer, bbox: list[float], poles: list[_Point]
) -> list[float]:
    """Extend ``outer`` to the bbox point nearest each pole, which falls between edge samples."""
    west, south, east, north = outer
    for pole in poles:
        _, latitude = transformer.transform(*_nearest(pole, *bbox))
        if math.isfinite(latitude):
            south, north = min(south, latitude), max(north, latitude)
    return [west, south, east, north]


def _reprojected_edges(
    transformer: Transformer, bbox: list[float], centre: float | None, poles: Sequence[_Point] = ()
) -> list[_Edge] | None:
    """WGS84 longitudes and latitudes along each bbox edge; None when a point has none.

    Each longitude takes the turn nearest ``centre``, or nearest its own native x without one.
    """
    minx, miny, maxx, maxy = bbox
    steps = [i / (_DENSIFY_PTS + 1) for i in range(_DENSIFY_PTS + 2)]
    edges: list[_Edge] = []
    for x0, y0, x1, y1 in (
        (minx, miny, minx, maxy),
        (maxx, miny, maxx, maxy),
        (minx, miny, maxx, miny),
        (minx, maxy, maxx, maxy),
    ):
        nearest = [_nearest(pole, x0, y0, x1, y1) for pole in poles]
        xs = [*(x0 + (x1 - x0) * f for f in steps), *(x for x, _ in nearest)]
        ys = [*(y0 + (y1 - y0) * f for f in steps), *(y for _, y in nearest)]
        lons, lats = transformer.transform(xs, ys)
        if not all(math.isfinite(v) for v in (*lons, *lats)):
            return None
        targets = xs if centre is None else [centre] * len(xs)
        turned = [lon + _whole_turns(lon, t) for lon, t in zip(lons, targets, strict=True)]
        edges.append((turned, list(lats)))
    return edges


def _inner_bounds(edges: list[_Edge]) -> list[float]:
    """The largest box the reprojected envelope is guaranteed to *contain*.

    Each edge of a tight native bbox touches data, so its reprojection pins one side from inside.
    """
    return [
        min(max(lons) for lons, _ in edges),
        min(max(lats) for _, lats in edges),
        max(min(lons) for lons, _ in edges),
        max(min(lats) for _, lats in edges),
    ]


def bbox_within(declared: list[float], bounds: Wgs84Bounds) -> bool:
    """Does a declared bbox sit inside the bracket, side by side?

    Each side lies within ``outer`` and reaches ``inner`` when known, so under-declaring is caught.
    """
    if not _has_longitudes(declared):
        return False
    if _lies_in(declared, bounds.outer) and _covers(declared, bounds.inner):
        return True
    return _joins(declared, bounds.parts or (bounds,)) and _reaches(declared, bounds)


def extent_agrees(stated: list[float], boxes: Sequence[Sequence[float]], crs: CRS) -> bool:
    """Is a bbox that a file states the union of its row-group ``boxes``, in the CRS of the file?

    Longitudes compare on the circle; a projected bbox compares edge by edge, to about 1 km.
    """
    union = list(bbox_union(boxes))
    if not crs.is_geographic:
        return _edges_agree(stated, union, _LENGTH_TOL / crs.axis_info[0].unit_conversion_factor)
    if not in_degrees(crs):  # an old CRS can count in grads
        degrees = math.degrees(crs.axis_info[0].unit_conversion_factor)
        stated = [side * degrees for side in stated]
        boxes = [[side * degrees for side in box] for box in boxes]
        union = list(bbox_union(boxes))
    if any(west > east for west, _, east, _ in boxes):
        union = shortest_arc_union(boxes)
    elif _edges_agree(stated, union, _BBOX_TOL):
        return True  # also for coordinates past 180, which the circle cannot place
    bounds = wgs84_bounds(Geo(bbox=union, epsg=_WGS84, crs=None, parts=lambda: boxes))
    if bounds is not None and bbox_within(stated, bounds):
        return True
    return _hides_longitudes(stated, boxes, union)


def in_degrees(crs: CRS) -> bool:
    return math.isclose(math.degrees(crs.axis_info[0].unit_conversion_factor), 1.0)


def _edges_agree(stated: list[float], union: list[float], tolerance: float) -> bool:
    return all(abs(a - b) <= tolerance for a, b in zip(stated, union, strict=True))


def _hides_longitudes(
    stated: list[float], boxes: Sequence[Sequence[float]], union: list[float]
) -> bool:
    """Can min/max boxes hide that ``stated`` is right: every longitude, or a gap inside a box?

    A row that crosses the antimeridian, or rows on both sides of it, make a box too wide.
    """
    latitudes = _latitudes_lie_in(stated, union) and _latitudes_cover(stated, union)
    if not latitudes or not _has_longitudes(stated):
        return False
    if _is_full(_unrolled(stated)):
        rows_cross = any(west > east for west, _, east, _ in boxes)
        return rows_cross or _width(_unrolled(union)) >= _TURN / 2 or _crosses(_unrolled(union))
    west, _, east, _ = stated
    gaps = [box[0] <= east + _BBOX_TOL and box[2] >= west - _BBOX_TOL for box in boxes]
    sides = (side for box in boxes for side in (box[0], box[2]))
    return west > east and any(gaps) and all(_holds(stated, side) for side in sides)


def _has_longitudes(declared: list[float]) -> bool:
    """False for an infinite or huge edge, which no whole turn brings next to a file box."""
    box = _unrolled(declared)
    return 0 <= box[2] - box[0] <= _TURN + _BBOX_TOL


def _latitudes_lie_in(declared: list[float], outer: Sequence[float]) -> bool:
    return all(
        outer[1] - _BBOX_TOL <= v <= outer[3] + _BBOX_TOL for v in (declared[1], declared[3])
    )


def _lies_in(declared: list[float], outer: list[float]) -> bool:
    box = _aligned(_unrolled(declared), _centre(outer))
    return _latitudes_lie_in(declared, outer) and (
        _is_full(outer) or (box[0] >= outer[0] - _BBOX_TOL and box[2] <= outer[2] + _BBOX_TOL)
    )


def _latitudes_cover(declared: list[float], inner: Sequence[float]) -> bool:
    return declared[1] <= inner[1] + _BBOX_TOL and declared[3] >= inner[3] - _BBOX_TOL


def _covers(declared: list[float], inner: list[float] | None) -> bool:
    if inner is None:
        return True
    box = _aligned(_unrolled(declared), _centre(inner))
    return _latitudes_cover(declared, inner) and (
        _is_full(box) or (box[0] <= inner[0] + _BBOX_TOL and box[2] >= inner[2] - _BBOX_TOL)
    )


def _holds(declared: list[float], longitude: float) -> bool:
    return _covers(declared, [longitude, declared[1], longitude, declared[3]])


def _reaches(declared: list[float], bounds: Wgs84Bounds) -> bool:
    """Does the declared bbox hold the data: the whole box, each part, or both ends of a split?"""
    if _covers(declared, bounds.inner):
        return True
    if bounds.parts:
        west, _, east, _ = inner = bounds.inner or bounds.outer
        return (
            _latitudes_cover(declared, inner)
            and all(_holds(declared, longitude) for longitude in (west, east))
            and all(_reaches(declared, part) for part in bounds.parts)
        )
    return (
        bounds.min_max
        and _latitudes_cover(declared, bounds.inner or bounds.outer)
        and _spans_seam(declared, bounds.outer)
    )


def _joins(declared: list[float], pieces: Sequence[Wgs84Bounds]) -> bool:
    """Does the declared bbox lie in a shortest arc of the pieces, or across a split in them?"""
    outers = [piece.outer for piece in pieces]
    if not _latitudes_lie_in(declared, bbox_union(outers)):
        return False
    return any(_lies_in(declared, arc) for arc in _shortest_arcs(outers)) or any(
        piece.min_max and _spans_seam(declared, piece.outer) for piece in pieces
    )


def _spans_seam(declared: list[float], outer: list[float]) -> bool:
    """Does the declared bbox join both ends of a min/max box across its seam, the short way?

    Data on both sides of the seam has a min/max box that is wider than its real footprint.
    """
    box = _unrolled(declared)
    if not _width(box) < _width(outer) < math.inf:
        return False
    west, _, east, _ = _aligned(box, _centre(outer) + _TURN / 2)
    joins = west <= outer[2] + _BBOX_TOL and east >= outer[0] + _TURN - _BBOX_TOL
    # The ends of a full turn are one meridian, so a bbox up to the seam holds only one of them.
    return joins and (not _is_full(outer) or west < outer[0] + _TURN < east)


def _overlaps(declared: list[float], outer: list[float]) -> bool:
    west, south, east, north = _aligned(_unrolled(declared), _centre(outer))
    return (
        west <= outer[2] + _BBOX_TOL
        and east >= outer[0] - _BBOX_TOL
        and south <= outer[3] + _BBOX_TOL
        and north >= outer[1] - _BBOX_TOL
    )


def _is_extent_of(declared: list[float], bounds: list[Wgs84Bounds]) -> bool:
    """Is the declared bbox inside the union, as a shortest arc or as writers min/max it?"""
    outers = [box.outer for box in bounds]
    if not _has_longitudes(declared) or not any(_overlaps(declared, o) for o in outers):
        return False
    if _joins(declared, [piece for box in bounds for piece in box.parts or (box,)]):
        return True
    for west, south, east, north in _shortest_arcs(outers):
        ends = [west, declared[1], east, declared[3]]
        if _lies_in(declared, [west, south, east, north]) and _covers(declared, ends):
            return True
    return _is_min_max_of(declared, bounds)


def _is_min_max_of(declared: list[float], bounds: list[Wgs84Bounds]) -> bool:
    """Writers state every longitude when a box crosses, and else the plain min/max."""
    pairs = [(box.outer, wrapped_bbox(box.outer)) for box in bounds]
    # A crossing box stays as the file stores it, because its wrapped edges have no plain order.
    west, south, east, north = bbox_union([w if w[0] <= w[2] else outer for outer, w in pairs])
    if not _latitudes_lie_in(declared, [west, south, east, north]):
        return False
    if _is_full(_unrolled(declared)) and any(_may_cross(box) for box in bounds):
        return True
    return west - _BBOX_TOL <= declared[0] <= declared[2] <= east + _BBOX_TOL


def _may_cross(bounds: Wgs84Bounds) -> bool:
    """A reprojected min/max box at least half a turn wide can hide data that crosses."""
    hidden = bounds.reprojected and bounds.min_max and _width(bounds.outer) >= _TURN / 2
    return hidden or _crosses(bounds.outer)


def format_bbox(bbox: list[float]) -> str:
    return "[" + ", ".join(f"{v:.4f}" for v in bbox[:4]) + "]"


def declared_bbox(node: Node) -> list[float] | None:
    """The document's own bbox, or None when it gives no numbers to compare an asset with."""
    if node.kind == "item":
        declared = node.data.get("bbox")
    else:
        extent = node.data.get("extent", {})
        spatial = extent.get("spatial", {}) if isinstance(extent, dict) else {}
        boxes = spatial.get("bbox") if isinstance(spatial, dict) else None
        declared = boxes[0] if isinstance(boxes, list) and boxes else None
    try:
        return as_bbox(declared)
    except OverflowError:  # an integer past the largest float, which PTL-BBX-001 reports
        return None


#: The fields that state the CRS of the data; STAC Projection v2 replaced ``proj:epsg``.
_CRS_FIELDS = ("proj:epsg", "proj:code", "proj:wkt2", "proj:projjson")


def declared_epsg(node: Node, asset: dict[str, Any]) -> list[_EpsgDeclaration]:
    """The EPSG codes that the nearest CRS declaration of an asset resolves to, even when null.

    The asset's own fields win; only a data asset inherits from ``properties``, then the root.
    """
    sources: list[tuple[Any, str | None]] = [(asset, None)]
    derived = is_mirror_asset(asset) or is_overview_asset(asset)
    if "data" in roles_of(asset) and not derived:
        # An overview can be in Web Mercator, and an item mirror is in OGC:CRS84.
        sources += [(node.data.get("properties"), json_pointer("properties")), (node.data, "")]
    for source, prefix in sources:
        if not isinstance(source, dict) or not any(field in source for field in _CRS_FIELDS):
            continue
        return [
            _EpsgDeclaration(
                code, None if prefix is None else json_pointer(field, prefix=prefix), field
            )
            for field in _CRS_FIELDS
            if (code := _epsg_code(field, source.get(field))) is not None
        ]
    return []


_CRS_CODE = re.compile(r"[A-Za-z][\w-]*:[\w.-]+")


def _epsg_code(field: str, value: Any) -> int | None:
    """The EPSG code of one CRS field, None when it is null, malformed, or has no code."""
    if field == "proj:epsg":
        return int(value) if is_integer(value) else None
    try:
        code: int | None = None
        if field == "proj:projjson" and isinstance(value, dict):
            # pyproj reads an object with either key as PROJ parameters, not as PROJJSON.
            code = None if {"proj", "init"} & value.keys() else CRS.from_json_dict(value).to_epsg()
        elif field == "proj:wkt2" and isinstance(value, str):
            code = CRS.from_wkt(value).to_epsg()
        elif field == "proj:code" and isinstance(value, str) and _CRS_CODE.fullmatch(value):
            code = CRS.from_user_input(value).to_epsg()
    except Exception:  # not a CRS that pyproj knows, so nothing to compare
        return None
    return code


def horizontal_code(geo: Geo) -> int | None:
    """The EPSG code of the horizontal part of the file's CRS: 28992 for EPSG:7415."""
    return None if geo.crs is None else geo.crs.to_2d().to_epsg()
