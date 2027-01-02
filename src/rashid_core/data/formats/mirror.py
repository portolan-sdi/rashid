"""Item mirror membership and field comparisons."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pyarrow as pa
import pyarrow.types as pt
import shapely
from shapely.errors import ShapelyError
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.checks import unchecked
from rashid_core.data.formats._files import AssetFiles, error_text
from rashid_core.data.formats._footer import UnsafeFooterError
from rashid_core.data.formats._wkb import from_wkb
from rashid_core.data.formats.geoparquet import bbox_column_values, bbox_struct, geo_metadata
from rashid_core.data.formats.spatial import declared_bbox
from rashid_core.ids import DAT_MIRROR
from rashid_core.model import Severity

# --- item mirrors -----------------------------------------------------------


# Mirror coordinate tolerance in degrees (about 0.11 m): six-decimal item JSON lands within
# 5e-7 of the float64 the mirror stores.
_MIRROR_COORD_TOL = 1e-6

# Timestamp tolerance: a Parquet column stores one fixed unit, so a conformant mirror rounds the
# fraction away, while a mirror left behind by an edited item is off by minutes.
_MIRROR_TIME_TOL = timedelta(seconds=1)

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_TICKS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}

# A value in the file that has no Python form. No item has it, and it is not a null.
_UNREADABLE = object()

# RFC 3339: fromisoformat on Python 3.10 rejects the 'Z' suffix and any
# fraction that is not three or six digits, both of which the grammar allows.
_RFC3339 = re.compile(
    r"(?P<stamp>\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}:\d{2})"
    r"(?:\.(?P<fraction>\d+))?(?P<offset>[Zz]|[+-]\d{2}:?\d{2})?$"
)


@dataclass(frozen=True)
class _MirrorRows:
    """The mirror columns the comparison reads, one entry per row.

    A field is None when the file has no such column, unlike a column full of nulls.
    """

    ids: list[Any]
    geometry: list[Any] | None
    datetimes: list[Any] | None
    bboxes: list[Any] | None


def check_mirror(
    node: Node, key: str, files: AssetFiles, graph: CatalogGraph | None
) -> list[DataDefect]:
    """A mirror MUST reproduce the collection's items (PORTO-FMT-042).

    Compares row count, ids, geometry, datetime, and bbox; stac-geoparquet loses other fields.
    """
    defects: list[DataDefect] = []
    try:
        defects.extend(_compare_mirror(node, key, files, graph))
    except UnsafeFooterError:
        raise  # the file opens, so no other check reports it
    except Exception as exc:  # keep the findings before it, and the storage checks after it
        defects.append(unchecked(f"item mirror '{key}'", key, error_text(exc, files)))
    return defects


def _compare_mirror(
    node: Node, key: str, files: AssetFiles, graph: CatalogGraph | None
) -> Iterator[DataDefect]:
    if graph is None or node.kind != "collection":
        return
    items = graph.items_of(node)
    identified = {item.id: item for item in items if isinstance(item.id, str) and item.id}
    if not identified:
        return  # PTL-COL-005 owns no items; PTL-STR/PTL-GEN own items without an id

    try:
        parquet = files.parquet()
    except UnsafeFooterError:
        raise
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return

    if "id" not in parquet.schema_arrow.names:
        yield DataDefect(
            DAT_MIRROR,
            Severity.ERROR,
            f"mirror asset '{key}' has no 'id' column, so its rows cannot be matched"
            " to the collection's items",
            key,
        )
        return

    rows = _read_mirror_rows(parquet)
    if rows is not None:
        partial = graph.is_incomplete(node)
        yield from _mirror_membership_defects(key, identified, rows, partial=partial)
        yield from _mirror_field_defects(key, identified, rows)


def _mirror_membership_defects(
    key: str, identified: dict[str, Node], rows: _MirrorRows, *, partial: bool
) -> list[DataDefect]:
    """One row per item, and the two id sets equal; a repeated id shows only in the count.

    ``partial``: the crawl did not read every item, so a row of an unknown item does not count.
    """
    present_ids = [value for value in rows.ids if isinstance(value, str)]
    defects: list[DataDefect] = []
    unknown = [v for v in rows.ids if _is_id(v) and v not in identified] if partial else []
    # An unknown id can be an item that was not read, but only once.
    counted = len(rows.ids) - len(set(unknown))
    if counted != len(identified):
        defects.append(
            DataDefect(
                DAT_MIRROR,
                Severity.ERROR,
                f"mirror asset '{key}' holds {counted} row(s) for {len(identified)} "
                "item(s); the mirror must carry one row per item",
                key,
            )
        )
    present = set(present_ids)
    missing = sorted(set(identified) - present)
    extra = [] if partial else sorted(present - set(identified))
    parts = []
    if missing:
        parts.append(f"{len(missing)} item(s) absent from the mirror ({_sample(missing)})")
    if extra:
        parts.append(f"{len(extra)} mirror row(s) with no item ({_sample(extra)})")
    if parts:
        defects.append(
            DataDefect(
                DAT_MIRROR,
                Severity.ERROR,
                f"mirror asset '{key}' disagrees with the collection's items: " + ", ".join(parts),
                key,
            )
        )
    return defects


def _is_id(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _mirror_field_defects(
    key: str, identified: dict[str, Node], rows: _MirrorRows
) -> list[DataDefect]:
    """Geometry, datetime, and bbox of each matched row against its item.

    A missing column is left to its owning rule, except datetime, which has no other owner.
    """
    index = {value: i for i, value in enumerate(rows.ids) if isinstance(value, str)}
    off: dict[str, list[str]] = {"geometry": [], "datetime": [], "bbox": []}
    for item_id in sorted(set(identified) & set(index)):
        item, i = identified[item_id], index[item_id]
        if rows.geometry is not None and not _geometry_agrees(item, rows.geometry[i]):
            off["geometry"].append(item_id)
        if rows.datetimes is not None and not _datetime_agrees(item, rows.datetimes[i]):
            off["datetime"].append(item_id)
        if rows.bboxes is not None and not _bbox_agrees(item, rows.bboxes[i]):
            off["bbox"].append(item_id)
    defects = [
        DataDefect(
            DAT_MIRROR,
            Severity.ERROR,
            f"mirror asset '{key}' {field} disagrees with the item it names for "
            f"{len(ids)} item(s) ({_sample(ids)})",
            key,
        )
        for field, ids in off.items()
        if ids
    ]
    if rows.datetimes is None and any(_item_datetime(item) for item in identified.values()):
        defects.append(
            DataDefect(
                DAT_MIRROR,
                Severity.ERROR,
                f"mirror asset '{key}' has no 'datetime' column, so it does not carry the "
                "items' datetimes",
                key,
            )
        )
    return defects


def _read_mirror_rows(parquet: Any) -> _MirrorRows | None:
    """Read id, geometry, datetime, and bbox in one pass over the file."""
    names = parquet.schema_arrow.names
    metadata = geo_metadata(parquet)
    geo = metadata if isinstance(metadata, dict) else {}
    primary = geo.get("primary_column")
    geometry_name = primary if isinstance(primary, str) and primary in names else None
    if geometry_name is None and "geometry" in names:
        geometry_name = "geometry"
    datetime_name = "datetime" if "datetime" in names else None
    bbox = bbox_struct(parquet, geo)
    # Only the corners of the box: its other fields can hold anything.
    corners = [f"{bbox[0]}.{corner}" for corner in bbox[1]] if bbox is not None else []
    wanted = ["id", *(name for name in (geometry_name, datetime_name) if name), *corners]
    try:
        table = parquet.read(columns=wanted)
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return None
    rows = _MirrorRows(
        ids=_values(table.column("id")),
        geometry=_values(table.column(geometry_name)) if geometry_name else None,
        datetimes=_values(table.column(datetime_name)) if datetime_name else None,
        bboxes=None,
    )
    if bbox is None:
        return rows
    kinds = _corner_types(table, bbox)
    if not all(pt.is_floating(kind) or pt.is_integer(kind) for kind in kinds):
        return replace(rows, bboxes=[None] * table.num_rows)
    return replace(rows, bboxes=bbox_column_values(table, bbox))


def _values(column: Any) -> list[Any]:
    """The Python values of a column; one that has no Python form is ``_UNREADABLE``.

    A timestamp is read from its count: ``datetime`` has no nanoseconds, and ends with year 9999.
    """
    if pt.is_timestamp(column.type):
        per_second = _TICKS[column.type.unit]
        return [_instant(ticks, per_second) for ticks in column.cast(pa.int64()).to_pylist()]
    try:
        values: list[Any] = column.to_pylist()
    except Exception:  # one odd value must not hide the other rows
        values = [_value(scalar) for scalar in column]
    return values


def _value(scalar: Any) -> Any:
    try:
        return scalar.as_py()
    except Exception:  # such as text that is not UTF-8
        return _UNREADABLE


def _instant(ticks: int | None, per_second: int) -> Any:
    if ticks is None:
        return None
    try:
        return _EPOCH + timedelta(microseconds=ticks * 10**6 // per_second)
    except OverflowError:
        return _UNREADABLE


def _corner_types(table: Any, bbox: tuple[str, list[str]]) -> list[Any]:
    """The stored type of each corner; null for one that the file lacks."""
    root, corners = bbox
    kind = table.schema.field(root).type if root in table.column_names else pa.null()
    types = {field.name: field.type for field in kind} if pt.is_struct(kind) else {}
    return [types.get(corner, pa.null()) for corner in corners]


def _geometry_agrees(item: Node, blob: Any) -> bool:
    """Does one mirror row's geometry reproduce the item's?

    ``equals_exact`` within ``_MIRROR_COORD_TOL``: structure and vertex order count. Bad WKB passes.
    """
    declared = _shape(item.data.get("geometry"))
    if declared is None:
        return True  # a null or unreadable item geometry is nothing to compare against
    if blob is None:
        return False
    if not isinstance(blob, bytes):
        return True
    actual = _from_wkb(blob)
    if actual is None:
        return True
    return bool(shapely.equals_exact(declared, actual, tolerance=_MIRROR_COORD_TOL))


def _shape(geometry: Any) -> BaseGeometry | None:
    """A GeoJSON geometry mapping as a shapely geometry, or None if unusable or empty."""
    if not isinstance(geometry, dict):
        return None
    try:
        built = shape(geometry)
    except (ShapelyError, AttributeError, LookupError, OverflowError, TypeError, ValueError):
        return None
    return None if built.is_empty else built


def _from_wkb(blob: bytes) -> BaseGeometry | None:
    """A WKB blob as a shapely geometry, or None if shapely cannot read it."""
    try:
        geometry: BaseGeometry | None = from_wkb([blob], on_invalid="raise")[0]
    except (ShapelyError, TypeError, ValueError):
        return None
    return geometry


def _datetime_agrees(item: Node, value: Any) -> bool:
    """Does one mirror row's timestamp reproduce the item's ``datetime``?

    Both sides compare in UTC; an item with a null ``datetime`` has nothing to compare.
    """
    declared = _item_datetime(item)
    if declared is None:
        return True
    if isinstance(value, str):
        value = _parse_timestamp(value)
    if not isinstance(value, datetime):
        return False
    return abs(_as_utc(value) - declared) <= _MIRROR_TIME_TOL


def _bbox_agrees(item: Node, value: Any) -> bool:
    """Does one mirror row's covering box reproduce the item's ``bbox``?"""
    declared = declared_bbox(item)
    if declared is None:
        return True  # no declared bbox is nothing to compare against
    if not isinstance(value, list) or len(value) != len(declared):
        return False
    return all(abs(a - b) <= _MIRROR_COORD_TOL for a, b in zip(declared, value, strict=True))


def _item_datetime(item: Node) -> datetime | None:
    properties = item.data.get("properties")
    raw = properties.get("datetime") if isinstance(properties, dict) else None
    return _parse_timestamp(raw) if isinstance(raw, str) else None


def _parse_timestamp(value: str) -> datetime | None:
    """An RFC 3339 timestamp as an aware UTC datetime, or None if unparseable."""
    match = _RFC3339.match(value.strip())
    if match is None:
        return None
    fraction = (match["fraction"] or "").ljust(6, "0")[:6]
    offset = (match["offset"] or "Z").replace("Z", "+00:00").replace("z", "+00:00")
    if len(offset) == len("+HHMM"):  # fromisoformat wants +HH:MM
        offset = f"{offset[:3]}:{offset[3:]}"
    try:
        return _as_utc(datetime.fromisoformat(f"{match['stamp']}.{fraction}{offset}"))
    except (OverflowError, ValueError):  # an offset can move year 1 or 9999 out of range
        return None


def _as_utc(value: datetime) -> datetime:
    """A naive timestamp is read as UTC: stac-geoparquet writes the column so."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _sample(ids: list[str], limit: int = 3) -> str:
    shown = ", ".join(ids[:limit])
    return shown if len(ids) <= limit else f"{shown}, …"
