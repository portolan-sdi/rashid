"""The full scan of the geometry columns: every row against the declared types and bounds."""

from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import shapely
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError
from shapely.errors import GEOSException

from rashid_core.catalog import Node
from rashid_core.data._results import UNREAD, DataDefect
from rashid_core.data.checks import unchecked
from rashid_core.data.formats._files import AssetFiles, error_text
from rashid_core.data.formats._wkb import from_wkb
from rashid_core.data.formats.geoparquet import (
    _Boxes,
    _column_index,
    _column_of,
    _covering_bboxes,
    _covering_leaf_indices,
    _describes_primary,
    _geo_crs,
    _is_binary,
    _MalformedGeo,
    _native_bboxes,
    _native_geo_columns,
    _native_primary,
    _primary_entry,
    _resolve_native_crs,
    geo_metadata,
)
from rashid_core.data.formats.spatial import (
    _BBOX_TOL,
    _LENGTH_TOL,
    _POLE_LATITUDE,
    _TURN,
    _WGS84,
    BBOX_2D,
    BBOX_3D,
    declared_bbox,
    format_bbox,
)
from rashid_core.ids import DAT_GEOMETRY_BOUNDS, DAT_GEOMETRY_TYPES
from rashid_core.model import Severity

# A batch holds about this many bytes of geometry, by the mean size in its row group.
_BATCH_BYTES = 8 << 20
_MAX_BATCH_ROWS = 1 << 16
_MAX_PLAIN_ROWS = 1 << 10
# The largest column chunk that is read with its dictionary.
_DICTIONARY_BYTES = 32 << 20
# pyarrow reads no page in another encoding, such as DELTA_BYTE_ARRAY, into a dictionary.
_DICTIONARY_ENCODINGS = {"PLAIN", "RLE", "BIT_PACKED", "PLAIN_DICTIONARY", "RLE_DICTIONARY"}
# Files whose rows a full scan reads at once, because each can hold some hundred MB.
AT_ONCE = threading.BoundedSemaphore(8)
_BBOX_ZM = 8  # [minx, miny, minz, minm, maxx, maxy, maxz, maxm]
# Other types that one finding names before it counts the rest.
_SHOWN = 5
# One unit, because a bbox can be rounded to whole numbers and the unit is not known.
_UNKNOWN_TOL = 1.0

# The type codes of ISO WKB from 1, and what it adds to them for Z, M, and ZM.
_WKB_TYPES = [
    "Point",
    "LineString",
    "Polygon",
    "MultiPoint",
    "MultiLineString",
    "MultiPolygon",
    "GeometryCollection",
    "CircularString",
    "CompoundCurve",
    "CurvePolygon",
    "MultiCurve",
    "MultiSurface",
    "Curve",
    "Surface",
    "PolyhedralSurface",
    "TIN",
    "Triangle",
]
_DIMENSIONS = ("", " Z", " M", " ZM")
_WKB_HEADER = 5  # the byte order and the type
_EWKB_Z, _EWKB_M, _EWKB_CODE = 0x80000000, 0x40000000, 0x0FFFFFFF
# The encodings of GeoParquet that are a GeoArrow type.
_ARROW_TYPES = {name.casefold(): name for name in _WKB_TYPES[:6]}

_Floats = Any  # a NumPy array of floats


class _UnknownEncodingError(ValueError):
    """The values of the column are in no layout that a scan reads."""


@dataclass
class _Batch:
    """The different geometries of some rows. An empty one has no type and no place."""

    index: Any  # for each row, the position of its geometry, or -1 for a null
    types: Any  # for each geometry, the position in ``names``, or -1
    names: list[str | None]
    lost: Any  # which values are no geometry that can be decoded
    owners: Any  # for each coordinate, the position of its geometry
    x: _Floats
    y: _Floats
    placed: Any = field(init=False)  # which geometries have a coordinate

    def __post_init__(self) -> None:
        known = ~(np.isnan(self.x) & np.isnan(self.y))
        self.owners, self.x, self.y = self.owners[known], self.x[known], self.y[known]
        self.placed = np.zeros(len(self.types), dtype=bool)
        self.placed[self.owners] = True

    def rows(self, chosen: Any) -> Any:
        """The numbers of the rows that hold one of the ``chosen`` geometries."""
        return np.flatnonzero(np.append(chosen, False)[self.index])


@dataclass
class _Bounds:
    """One declared bbox, and the rows that have a coordinate outside it."""

    label: str
    bbox: list[float]
    tolerance: float
    turn: float | None  # the length of the longitude circle, None for a projected CRS
    crs: CRS | None = None  # of the file, when the bbox is in WGS84 and the file is not
    groups: dict[int, list[float]] | None = None  # the bbox of each row group, if they differ
    covering: bool = False  # whether the boxes are those of a bbox covering
    outside: int = 0
    example: tuple[int, float, float] | None = None
    shown: list[float] = field(default_factory=list)  # the bbox that the example is outside
    _transformer: Transformer | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.crs is None:
            return
        with contextlib.suppress(ProjError):  # the surface of another planet has no WGS84
            self._transformer = Transformer.from_crs(
                self.crs, CRS.from_epsg(_WGS84), always_xy=True
            )

    def _misses(self, x: _Floats, y: _Floats, owners: Any) -> Any:
        """Which points are not in the bbox. NaN is no coordinate, so it is never outside."""
        west, south, east, north = self.bbox
        slack = self.tolerance
        out = (y < south - slack) | (y > north + slack)
        if self.turn is None:
            return out | (x < west - slack) | (x > east + slack)
        if self.covering:
            # A reader compares the plain numbers of a covering. GeoParquet says that it does not
            # apply to a geometry that crosses the antimeridian.
            beside = (x < west - slack) | (x > east + slack)
            return out | (beside & ~_can_cross(x, owners, self.turn) if beside.any() else beside)
        width = (east - west + (self.turn if east < west else 0)) + 2 * slack
        out |= np.isinf(x) & ((x < west) | (x > east))
        if width >= self.turn:
            return out
        with np.errstate(invalid="ignore"):
            return out | (np.mod(x - west + slack, self.turn) > width)

    def add(self, batch: _Batch, first_row: int) -> Any:
        """Count the rows outside. Returns the geometries that have no place in WGS84."""
        x, y = batch.x, batch.y
        unplaced = np.zeros(len(batch.placed), dtype=bool)
        at_pole = np.zeros(len(x), dtype=bool)
        if self.crs is not None:
            if self._transformer is None:
                return batch.placed
            known = ~(np.isnan(x) | np.isnan(y))
            x, y = self._transformer.transform(x, y)
            failed = ~(np.isfinite(x) & np.isfinite(y))
            unplaced[batch.owners[failed & known]] = True
            x, y = np.where(failed, np.nan, x), np.where(failed, np.nan, y)
            at_pole = np.abs(y) >= _POLE_LATITUDE  # all meridians meet there
        out = self._misses(np.where(at_pole, np.nan, x), y, batch.owners)
        outside = np.zeros(len(batch.placed), dtype=bool)
        outside[batch.owners[out]] = True
        rows = batch.rows(outside)
        if rows.size and self.example is None:
            at = np.flatnonzero(out & (batch.owners == batch.index[rows[0]]))[0]
            self.example = (first_row + int(rows[0]), float(x[at]), float(y[at]))
            self.shown = self.bbox
        self.outside += len(rows)
        return unplaced


def _can_cross(x: _Floats, owners: Any, turn: float) -> Any:
    """For each coordinate, whether its geometry can cross the antimeridian.

    Its range then has half a turn inside it, or is wider than that when its parts are split.
    """
    x = np.where(np.isfinite(x), x, np.nan)
    low, high = np.full(owners.max() + 1, np.inf), np.full(owners.max() + 1, -np.inf)
    np.fmin.at(low, owners, x)
    np.fmax.at(high, owners, x)
    half = turn / 2
    past = ((low < half) & (high > half)) | ((low < -half) & (high > -half))
    return (past | (high - low > half))[owners]


@dataclass
class _Column:
    """One geometry column, what the metadata says about it, and what the rows say."""

    name: str
    encoding: str
    declared: list[str]  # empty when the types are not known
    bounds: list[_Bounds]
    skipped: dict[str, str]  # the statistics that are not all compared, how many are, and why
    found: dict[str, tuple[int, int]] = field(default_factory=dict)  # count and first row
    read: int = 0  # rows, which is fewer than the file has when a read failed
    lost: int = 0
    first_lost: int | None = None
    empty: int = 0  # rows that are null or have no coordinate

    def add(self, batch: _Batch, first_row: int, group: int) -> None:
        self.empty += len(batch.index) - len(batch.rows(batch.placed | batch.lost))
        named = np.zeros(len(batch.lost), dtype=bool)
        for code, name in enumerate(batch.names):
            if name is None:  # text or other bytes can have a different header in each row
                continue
            chosen = (batch.types == code) & (batch.placed | batch.lost)
            named |= chosen
            rows = batch.rows(chosen)
            if rows.size:
                # Two headers can give one type, such as in big-endian and in little-endian order.
                first = first_row + int(rows[0])
                count, lowest = self.found.get(name, (0, first))
                self.found[name] = (count + len(rows), min(first, lowest))
        # Without a bbox, only the type of a geometry matters, and its header is enough.
        lost = batch.lost.copy() if self.bounds else batch.lost & ~named
        for bounds in self.bounds:
            if bounds.groups is not None:
                if group not in bounds.groups:
                    continue  # the statistics say that the row group has no geometry
                bounds.bbox = bounds.groups[group]
            lost |= bounds.add(batch, first_row)
        rows = batch.rows(lost)
        if rows.size:
            self.lost += len(rows)
            if self.first_lost is None:
                self.first_lost = first_row + int(rows[0])


def check_geometries(
    node: Node, key: str, files: AssetFiles, *, subject: str, check_ended: Callable[[], object]
) -> list[DataDefect]:
    """Compare each geometry of the file with its ``geo`` metadata and the bbox of ``node``.

    Reads every row, in batches. ``check_ended`` runs before each, and raises once the pass ended.
    """
    try:
        parquet = files.parquet()
    except Exception:  # unreadable Parquet: other checks report it
        return []
    total = parquet.metadata.num_rows
    defects: list[DataDefect] = []
    with AT_ONCE:  # the boxes of a row group can need its rows
        check_ended()
        columns = list(_columns(node, files))
    for column in columns:
        defects += _skipped_defects(key, column, subject)
        if not (column.bounds or column.declared):
            continue  # nothing to compare the rows with
        try:
            with AT_ONCE:
                for group, first_row, values in _batches(files, parquet, column.name):
                    check_ended()
                    batch = _batch(values, column.encoding)
                    column.read += len(batch.index)
                    column.add(batch, first_row, group)
        except _UnknownEncodingError as exc:
            message = f"{subject} geometry column '{column.name}' was not scanned: {exc}"
            claim = f"layout of {column.name}"
            defects.append(
                DataDefect(DAT_GEOMETRY_BOUNDS, Severity.INFO, message, key, claim=claim)
            )
            continue
        except Exception as exc:  # bytes that cannot be read must not hide the other findings
            check_ended()
            what = f"{subject} geometry column '{column.name}'"
            defect = replace(unchecked(what, key, error_text(exc, files)), claim=UNREAD)
            if column.read:
                message = (
                    f"{what} was read only for its first {column.read} of {total} rows, and the rest was"
                    f" not checked: {error_text(exc, files)}"
                )
                defect = replace(defect, message=message)
            defects.append(defect)
        # What the rows before a failed read say is still true.
        rows = f"{total} rows" if column.read == total else f"the first {column.read} rows"
        defects += _type_defects(key, column, rows, subject)
        defects += _bounds_defects(key, column, rows, subject)
    return defects


def _columns(node: Node, files: AssetFiles) -> Iterator[_Column]:
    """The geometry columns that the metadata states something about."""
    parquet = files.parquet()
    geo = geo_metadata(parquet)
    if isinstance(geo, _MalformedGeo):
        return
    geo = geo or {}
    columns = geo.get("columns")
    entries = {
        name: entry
        for name, entry in (columns.items() if isinstance(columns, dict) else ())
        if isinstance(entry, dict) and name in parquet.schema_arrow.names
    }
    described = _describes_primary(parquet, geo)
    primary = geo.get("primary_column") if described else _native_primary(parquet, geo)
    for name in dict.fromkeys([*entries, *_native_geo_columns(parquet)]):
        entry = entries.get(name, {})
        # The geo key can have an entry for the primary column that says nothing about it.
        by_key = name in entries and (described or name != primary)
        crs = _crs(parquet, {**geo, "primary_column": name}, described=by_key)
        types = _listed_types(entry)
        bounds = [_file_bounds(name, entry, crs)]
        if crs is not None and name == primary:
            bounds.append(_catalog_bounds(node, crs))
        by_group, skipped = _group_bounds(files, {**geo, "primary_column": name}, crs)
        bounds += by_group
        claims = [claim for claim in bounds if claim is not None]
        if claims or types or skipped:
            encoding = str(entry.get("encoding", "WKB"))
            yield _Column(name, encoding, types, claims, skipped)


def _listed_types(entry: dict[str, Any]) -> list[str]:
    listed = entry.get("geometry_types")
    return [name for name in listed if isinstance(name, str)] if isinstance(listed, list) else []


def _skipped_defects(key: str, column: _Column, subject: str) -> Iterator[DataDefect]:
    for what, problem in column.skipped.items():
        yield DataDefect(
            DAT_GEOMETRY_BOUNDS,
            Severity.INFO,
            f"{subject} has {what} statistics for column '{column.name}', and {problem}",
            key,
            claim=f"unusable {what} statistics of {column.name}",
        )


def _crs(parquet: Any, geo: dict[str, Any], *, described: bool) -> CRS | None:
    """The CRS of the column; None when the file does not say it, so that no catalog bbox compares."""
    name = geo["primary_column"]
    if described and geo["columns"][name].get("crs", "") is None:
        return None
    try:
        return _geo_crs(geo) if described else _resolve_native_crs(parquet, name)
    except Exception:  # PTL-DAT-005 reports a CRS that cannot be read
        return None


def _file_bounds(name: str, entry: dict[str, Any], crs: CRS | None) -> _Bounds | None:
    """The bbox of the column, which has the CRS of the column and can have z and m."""
    bbox = entry.get("bbox")
    if not isinstance(bbox, list) or len(bbox) not in {BBOX_2D, BBOX_3D, _BBOX_ZM}:
        return None
    half = len(bbox) // 2
    try:
        corners = [float(side) for side in (*bbox[:2], *bbox[half : half + 2])]
    except (TypeError, ValueError, OverflowError):
        return None
    if not all(map(math.isfinite, corners)):
        return None
    label = f"the bbox of column '{name}' in the geo metadata"
    tolerance, turn = _scale(crs, corners)
    return _Bounds(label, corners, tolerance, turn)


def _scale(crs: CRS | None, numbers: list[float]) -> tuple[float, float | None]:
    """The tolerance in the unit of ``crs``, and the length of its longitude circle if it has one."""
    if crs is None:  # the rows and the bbox still share one, and small numbers can be degrees
        small = max(map(abs, numbers), default=0) <= _TURN
        return (_UNKNOWN_TOL, _TURN) if small else (_LENGTH_TOL, None)
    unit = crs.axis_info[0].unit_conversion_factor if crs.axis_info else 1.0
    if not crs.is_geographic:
        return _LENGTH_TOL / unit, None
    degrees = math.degrees(unit)
    return _BBOX_TOL / degrees, _TURN / degrees


def _group_bounds(
    files: AssetFiles, geo: dict[str, Any], crs: CRS | None
) -> tuple[list[_Bounds], dict[str, str]]:
    """The boxes that let a reader skip a row group, and why some of them cannot be compared."""
    name = geo["primary_column"]
    bounds: list[_Bounds] = []
    skipped: dict[str, str] = {}
    for read, what in ((_covering_bboxes, "covering"), (_native_bboxes, "native")):
        label = f"the {what} statistics of its row group for column '{name}'"
        covering = what == "covering"
        found, problem = _read_boxes(read, files, geo)
        boxes = dict(zip(found[1], found[0], strict=True)) if found else {}
        groups = {number: list(box) for number, box in boxes.items() if not np.isnan(box).any()}
        if len(groups) < len(boxes):
            problem = "a box has a side that is not a number"
        elif found is None and not problem:
            problem = _why_no_boxes(files.parquet(), geo, what)
        if problem:
            amount = "not all" if groups else "none"
            skipped[what] = f"{amount} of them were compared with the rows: {problem}"
        if groups:
            finite = [side for box in groups.values() for side in box if math.isfinite(side)]
            tolerance, turn = _scale(crs, finite)
            bounds.append(_Bounds(label, [], tolerance, turn, groups=groups, covering=covering))
    return bounds, skipped


def _why_no_boxes(parquet: Any, geo: dict[str, Any], what: str) -> str:
    """Why a covering, or native statistics in some row group, give no boxes. Empty without them."""
    meta = parquet.metadata
    if not meta.num_rows:
        return ""
    no_box = "a row group has no usable box"
    if what == "covering":
        if _primary_entry(geo).get("covering") is None:
            return ""
        named = _covering_leaf_indices(parquet, geo) is not None
        return no_box if named else "the covering does not name four number columns of the file"
    leaf = _column_index(meta).get(geo["primary_column"])
    some = leaf is not None and any(
        getattr(meta.row_group(i).column(leaf), "geo_statistics", None) is not None
        for i in range(meta.num_row_groups)
    )
    return no_box if some else ""


def _read_boxes(
    read: Callable[[Any, dict[str, Any]], _Boxes | None], files: AssetFiles, geo: dict[str, Any]
) -> tuple[_Boxes | None, str]:
    """The boxes, or why they cannot be read."""
    try:
        return read(files.parquet(), geo), ""
    except Exception as exc:
        return None, error_text(exc, files) or type(exc).__name__


def _catalog_bounds(node: Node, crs: CRS) -> _Bounds | None:
    """The bbox of the item, or the extent of the collection, in WGS84."""
    bbox = declared_bbox(node)
    if bbox is None or not all(map(math.isfinite, bbox)):
        return None
    label = "the bbox of the item" if node.kind == "item" else "the extent of the collection"
    wgs84 = crs.to_epsg() == _WGS84 or crs.to_authority() == ("OGC", "CRS84")
    return _Bounds(label, bbox, _BBOX_TOL, _TURN, None if wgs84 else crs)


def _batches(files: AssetFiles, parquet: Any, name: str) -> Iterator[tuple[int, int, Any]]:
    """The row group, the first row, and the values of each batch of a column."""
    plain = files.parquet_stream()
    leaves = (parquet.schema.column(j) for j in range(len(parquet.schema)))
    is_binary = any(leaf.path == name and leaf.physical_type == "BYTE_ARRAY" for leaf in leaves)
    shared = files.parquet_stream(name) if is_binary else plain
    meta = parquet.metadata
    first_row = 0
    for number in range(meta.num_row_groups):
        group = meta.row_group(number)
        chunks = [
            chunk
            for chunk in (group.column(j) for j in range(group.num_columns))
            if chunk.path_in_schema == name or chunk.path_in_schema.startswith(f"{name}.")
        ]
        size = sum(chunk.total_uncompressed_size for chunk in chunks)
        if not is_binary:  # a dictionary can make the numbers small, but each has 8 bytes here
            size = max(size, 8 * sum(chunk.num_values for chunk in chunks))
        # Rows can share a large geometry, which is in memory once only as a dictionary. pyarrow
        # adds each value of the group to that dictionary, so a large group is read without it.
        encodings = {encoding for chunk in chunks for encoding in chunk.encodings}
        small = size <= _DICTIONARY_BYTES and encodings <= _DICTIONARY_ENCODINGS
        reader = shared if small else plain
        rows = _BATCH_BYTES * group.num_rows // max(size, 1)
        # Without the dictionary, the size in the file does not limit the size in memory.
        limit = _MAX_PLAIN_ROWS if is_binary and reader is plain else _MAX_BATCH_ROWS
        rows = max(1, min(rows, limit))
        for batch in reader.iter_batches(batch_size=rows, row_groups=[number], columns=[name]):
            try:
                values = _column_of(pa.Table.from_batches([batch]), name)
            except KeyError:  # structs are opened, but a row of a list has many geometries
                raise _UnknownEncodingError("it is inside a list or a map") from None
            yield number, first_row, values
            first_row += batch.num_rows


def _batch(values: Any, encoding: str) -> _Batch:
    array = values.combine_chunks()
    if isinstance(array, pa.ChunkedArray):
        array = pa.concat_arrays(array.chunks)
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    index = None
    if pa.types.is_dictionary(array.type):
        # Many rows can share one large geometry, so only the different ones are decoded.
        codes = array.indices.fill_null(-1).to_numpy(zero_copy_only=False)
        used, index = np.unique(codes, return_inverse=True)
        if used.size and used[0] < 0:
            used, index = used[1:], index - 1
        array = array.dictionary.take(pa.array(used))
    if _is_binary(array.type):
        return _wkb_batch(array, np.arange(len(array)) if index is None else index)
    return _arrow_batch(array, encoding)


def _wkb_batch(array: Any, index: Any) -> _Batch:
    headers = pc.binary_slice(array.cast(pa.large_binary()), 0, _WKB_HEADER).dictionary_encode()
    names = [_wkb_type(header) for header in headers.dictionary.to_pylist()]
    types = headers.indices.fill_null(-1).to_numpy(zero_copy_only=False)
    # A value without a WKB header can be text, which shapely decodes as hexadecimal.
    readable = np.array([*(name is not None for name in names), False])[types]
    wkb = np.where(readable, array.to_numpy(zero_copy_only=False), None)
    with np.errstate(invalid="ignore"):  # NaN is no error here
        missing, points, owners = _decoded(wkb)
    return _Batch(index, types, names, missing & (types >= 0), owners, points[:, 0], points[:, 1])


def _decoded(wkb: Any) -> tuple[Any, _Floats, Any]:
    """Which values shapely cannot decode, the coordinates of the others, and their owners."""
    try:
        geometries = from_wkb(wkb, on_invalid="ignore")
        points, owners = shapely.get_coordinates(geometries, return_index=True)
    except (NotImplementedError, GEOSException):  # one curve stops the whole array
        if len(wkb) == 1:
            return np.ones(1, dtype=bool), np.empty((0, 2)), np.empty(0, dtype=int)
        middle = len(wkb) // 2
        low, high = _decoded(wkb[:middle]), _decoded(wkb[middle:])
        parts = zip(low, (high[0], high[1], high[2] + middle), strict=True)
        missing, points, owners = (np.concatenate(pair) for pair in parts)
        return missing, points, owners
    return shapely.is_missing(geometries), points, owners


def _wkb_type(header: bytes) -> str | None:
    """The GeoParquet name of the type in a WKB header, ISO or extended; None if it has none."""
    if len(header) < _WKB_HEADER or header[0] > 1:
        return None
    code = int.from_bytes(header[1:], "little" if header[0] else "big")
    extended = bool(code & _EWKB_Z) + 2 * bool(code & _EWKB_M)
    dimensions, code = divmod(code & _EWKB_CODE, 1000)
    if not 0 < code <= len(_WKB_TYPES) or dimensions >= len(_DIMENSIONS):
        return None
    return _WKB_TYPES[code - 1] + _DIMENSIONS[dimensions | extended]


def _arrow_batch(array: Any, encoding: str) -> _Batch:
    """A GeoArrow column: lists of positions, each a struct of x, y, and other dimensions."""
    name = _ARROW_TYPES.get(encoding.casefold())
    if name is None:
        raise _UnknownEncodingError(f"its encoding is '{encoding}' and its type is {array.type}")
    count, present = len(array), array.is_valid().to_numpy(zero_copy_only=False)
    starts = np.arange(count + 1)  # where the positions of each row start
    while pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        starts = array.offsets.to_numpy()[starts]
        array = array.values
    fields = [f.name for f in array.type] if pa.types.is_struct(array.type) else []
    if not {"x", "y"} <= set(fields):
        raise _UnknownEncodingError(f"its positions are {array.type}, not a struct of x and y")
    x, y = (_floats(array.flatten()[fields.index(axis)]) for axis in ("x", "y"))
    owners = np.repeat(np.arange(count), np.diff(starts))
    x, y = x[starts[0] : starts[-1]], y[starts[0] : starts[-1]]
    known = present[owners]
    dimensions = ("z" in fields) + 2 * ("m" in fields)
    return _Batch(
        index=np.arange(count),
        types=np.zeros(count, dtype=int),
        names=[name + _DIMENSIONS[dimensions]],
        lost=np.zeros(count, dtype=bool),
        owners=owners[known],
        x=x[known],
        y=y[known],
    )


def _floats(array: Any) -> _Floats:
    if not pa.types.is_floating(array.type):
        raise _UnknownEncodingError(f"its coordinates are {array.type}")
    return array.to_numpy(zero_copy_only=False).astype(float)


def _type_defects(key: str, column: _Column, scanned: str, subject: str) -> list[DataDefect]:
    """GeoParquet: the list of types "is expected" to be "strictly correct", so this only warns."""
    others = {name: seen for name, seen in column.found.items() if name not in column.declared}
    if not column.declared or not others:
        return []
    shown = [f"{count} {name}, first in row {row}" for name, (count, row) in others.items()]
    empty = f"; {column.empty} are null or empty" if column.empty else ""
    more = f"; and {len(shown) - _SHOWN} more types" if len(shown) > _SHOWN else ""
    return [
        DataDefect(
            DAT_GEOMETRY_TYPES,
            Severity.WARNING,
            f"{subject} declares the geometry types {', '.join(column.declared)} for column"
            f" '{column.name}', but {sum(count for count, _ in others.values())} of {scanned}"
            f" hold others: {'; '.join(shown[:_SHOWN])}{more} (rows count from 0{empty})",
            key,
            expected=sorted(column.found),
            actual=column.declared,
            fix_hint="write each type that the rows hold to geometry_types, with its Z, or an"
            " empty list if the types are not known",
            rows=sum(count for count, _ in others.values()),
            claim=f"types of {column.name}",
        )
    ]


def _bounds_defects(key: str, column: _Column, scanned: str, subject: str) -> list[DataDefect]:
    """GeoParquet and STAC: the bbox is the range of the coordinates, so it holds each of them."""
    defects = []
    for bounds in column.bounds:
        if bounds.example is None:
            continue
        row, x, y = bounds.example
        defects.append(
            DataDefect(
                DAT_GEOMETRY_BOUNDS,
                Severity.WARNING,
                f"{subject} has {bounds.outside} of {scanned} with a coordinate outside"
                f" {bounds.label}, {format_bbox(bounds.shown)}; for example, row {row} (counted"
                f" from 0) has the point {x:.4f}, {y:.4f}",
                key,
                fix_hint="compute the bbox from the geometries, or correct these rows",
                rows=bounds.outside,
                claim=bounds.label,
            )
        )
    if column.lost:
        defects.append(
            DataDefect(
                DAT_GEOMETRY_BOUNDS,
                Severity.INFO,
                f"{subject} has {column.lost} of {scanned} in column '{column.name}' with a"
                " geometry that rashid cannot decode or cannot place in WGS84, so the scan"
                f" did not check them in full; for example, row {column.first_lost} (counted from 0)",
                key,
                rows=column.lost,
                claim=f"geometries of {column.name}",
            )
        )
    return defects
