"""GeoParquet metadata, storage checks, and table declarations."""

from __future__ import annotations

import contextlib
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import shapely
from pyproj import CRS

from rashid_core import _json
from rashid_core._stac import has_table_columns, roles_of
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.checks import has_data_asset, unchecked
from rashid_core.data.formats._files import NOT_READ, AssetFiles, error_text
from rashid_core.data.formats._footer import UnsafeFooterError, key_values
from rashid_core.data.formats._wkb import from_wkb
from rashid_core.data.formats.spatial import (
    BBOX_2D,
    BBOX_3D,
    Geo,
    as_bbox,
    bbox_union,
    extent_agrees,
    format_bbox,
    in_degrees,
    shortest_arc_union,
    unreadable_spatial_metadata,
    wrapped_bbox,
)
from rashid_core.ids import (
    DAT_COMPRESSION,
    DAT_CONSISTENCY,
    DAT_GEO_BBOX,
    DAT_GEO_KEYS,
    DAT_GEOPARQUET_VERSION,
    DAT_NATIVE_CRS,
    DAT_ORDERING,
    DAT_ROWGROUP_SIZE,
    DAT_ROWGROUP_STATS,
    DAT_TABULAR,
    DAT_VECTOR_COLUMNS,
)
from rashid_core.model import Severity, json_pointer

# formats.md:75 — a GeoParquet row group MUST hold no more than this many rows.
_MAX_ROW_GROUP_ROWS = 150_000

# spatial-order.md: expected share of bytes a row-weighted query window skips, versus an ideal
# tiling with as many row groups. Closed form, O(n^2), footer only, no seed, so reproducible.
_QUERY_FRACTION = 0.10
_CORNERS = ("xmin", "ymin", "xmax", "ymax")
# A row covering path is [struct column, corner field]: the one struct level the spec uses.
_ROW_PATH_DEPTH = 2
# Windows whose read share a verdict reports: spatial-order.md names the query window plus
# the 1% and 25% windows.
_REPORT_FRACTIONS = (0.01, _QUERY_FRACTION, 0.25)
# Spec calibration: sorted registry copies score 0.696 to 0.944, so 0.70 failed a sorted file
# (Manitoba buildings) while 0.65 accepts every sorted copy and still fails the shuffled band.
_MIN_SKIP_EFFICIENCY = 0.65
# A reference skip rate at or under this is zero: one row group, a window as
# large as the extent, or an extent with no area. Float noise, not a layout.
_NO_SKIP = 1e-9

# spatial-order.md: below eight row groups the grid reference models a curve sort poorly
# (sorted files score 0.60 to 0.88 at five), so those files take the row check instead.
_MIN_ORDERING_ROW_GROUPS = 8

# Row ordering binds every file (formats.md:30): the rows, cut into _ORDERING_CHUNKS chunks, take
# the same skip metric. The chunk count and the row floors are local choices, not spec thresholds.
_ORDERING_CHUNKS = 10
_MIN_CHUNK_ROWS = 20
_MIN_ORDERING_ROWS = _ORDERING_CHUNKS * _MIN_CHUNK_ROWS
# The fix hint: Hilbert-sorted rows had a median efficiency of 0.90 in the spec's row-check
# calibration, while a one-strip `gpio sort str` orders a small file on X alone and can fail.
_ORDERING_HINT = (
    "sort the rows along a space-filling curve such as Hilbert, for example with gpio sort hilbert"
)

# --- GeoParquet cloud-native structure -------------------------------------


def check_geoparquet(
    key: str, files: AssetFiles, *, subject: str | None = None, rows: bool = True
) -> list[DataDefect]:
    """Check any Parquet file's compression, and the structure of a GeoParquet file.

    ``subject`` names the file in messages; ``rows=False`` reads only the footer (no PTL-DAT-006).
    """
    subject = subject or f"asset '{key}'"
    defects: list[DataDefect] = []
    try:
        _check_structure(key, files, defects, subject=subject, rows=rows)
    except Exception as exc:
        if not defects:
            raise  # the caller reports it, and skips the checks that would raise again
        defects.append(unchecked(subject, key, error_text(exc, files)))
    return defects


def _check_compression(key: str, files: AssetFiles, *, subject: str) -> list[DataDefect]:
    if not files.uncompressed:
        return []
    return [
        DataDefect(
            DAT_COMPRESSION,
            Severity.WARNING,
            f"{subject} is not compressed: the codec of every column is UNCOMPRESSED",
            key,
            fix_hint="write the file again with a compression codec; the spec recommends zstd",
        )
    ]


def _check_geo_keys(key: str, files: AssetFiles, *, subject: str) -> list[DataDefect]:
    """GeoParquet: "a ``geo`` key in the Parquet metadata", so not two, and not only in Arrow's."""
    parquet = files.parquet()
    if b"geo" not in (parquet.metadata.metadata or {}) and _arrow_geo(parquet) is not None:
        message = (
            f"{subject} has its 'geo' key only inside the Arrow schema, and not in the Parquet"
            " footer, where a GeoParquet reader looks for it"
        )
        geo = geo_metadata(parquet)
        primary = geo.get("primary_column") if isinstance(geo, dict) else None
        stale = primary is not None and primary not in parquet.schema_arrow.names
        hint = (
            "remove the geo key from the Arrow schema; the file does not have its primary column"
            if stale
            else "write the geo key to the key-value metadata of the Parquet footer"
        )
        return [DataDefect(DAT_GEO_KEYS, Severity.WARNING, message, key, fix_hint=hint)]
    footer = files.footer()
    # The length and the text of the key. Only a second one needs the slow read of the footer.
    values = key_values(footer, b"geo") if footer.count(b"\x03geo") > 1 else []
    if len(values) <= 1:
        return _check_arrow_geo(key, parquet, subject=subject)
    same = "the same value" if len(set(values)) == 1 else "different values"
    return [
        DataDefect(
            DAT_GEO_KEYS,
            Severity.WARNING,
            f"{subject} has {len(values)} 'geo' keys in its Parquet footer, with {same};"
            " a reader uses one of them, and another reader can use another one",
            key,
            fix_hint="write the file again with one geo key",
        )
    ]


def _check_arrow_geo(key: str, parquet: Any, *, subject: str) -> list[DataDefect]:
    """A reader of the Arrow schema, such as GeoPandas, can use its copy before the footer's."""
    footer, copy = (parquet.metadata.metadata or {}).get(b"geo", b""), _arrow_geo(parquet)
    if copy is None or copy == footer:
        return []
    with contextlib.suppress(ValueError, TypeError):
        if _json.loads(copy) == _json.loads(footer):
            return []
    message = (
        f"{subject} has one 'geo' key in its Parquet footer and a different one inside the Arrow"
        " schema; a reader uses one of them, and another reader can use another one"
    )
    hint = "write the file again with one geo key"
    return [DataDefect(DAT_GEO_KEYS, Severity.WARNING, message, key, fix_hint=hint)]


def _check_structure(
    key: str, files: AssetFiles, defects: list[DataDefect], *, subject: str, rows: bool
) -> None:
    try:
        parquet = files.parquet()
    except UnsafeFooterError:
        raise  # the file opens, so no other check reports it
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return

    geo = geo_metadata(parquet)
    defects.extend(_check_compression(key, files, subject=subject))
    defects.extend(_check_geo_keys(key, files, subject=subject))
    if isinstance(geo, _MalformedGeo):
        defects.append(unreadable_spatial_metadata(key, geo.message, subject=subject))
        return
    native = _native_geo_columns(parquet)
    # PORTO-FMT-008 recommends a covering beside native statistics for GeoParquet 2.x only.
    version = geo.get("version") if isinstance(geo, dict) else None
    recommend = (
        isinstance(version, str)
        and version.startswith("2.")
        and _GEOPARQUET_VERSION.fullmatch(version) is not None
    )
    if geo is None and native:
        # PORTO-FMT-004 accepts a native-geo file with no ``geo`` key. Its crs field is held to
        # PORTO-FMT-081 instead, and the version rule applies only to a ``geo`` key.
        defects.extend(_check_native_crs(key, parquet, native, subject=subject))
        geo = {"primary_column": _primary_geometry_column(parquet, {})}
    elif isinstance(geo, dict):
        defects.extend(_check_geoparquet_version(key, geo, native=bool(native), subject=subject))
        defects.extend(
            _check_geometry_columns(key, parquet, geo, native=bool(native), subject=subject)
        )
    if not isinstance(geo, dict):
        return  # plain Parquet
    replaced = bool(native) and not _describes_primary(parquet, geo)
    if replaced:
        geo = _native_geo(parquet, geo)
    meta = parquet.metadata
    row_counts = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    if any(n > _MAX_ROW_GROUP_ROWS for n in row_counts):
        defects.append(
            DataDefect(
                DAT_ROWGROUP_SIZE,
                Severity.ERROR,
                f"{subject} has a row group of {max(row_counts)} rows, "
                f"over the {_MAX_ROW_GROUP_ROWS} limit",
                key,
            )
        )

    bboxes, stat_defects = _rowgroup_stat_defects(
        key, parquet, geo, recommend_covering=recommend, subject=subject
    )
    defects.extend(stat_defects)
    # A covering can hide a row that crosses the antimeridian, and the native extent cannot tell.
    files.row_boxes = None if replaced and _declares_covering(geo) else bboxes
    defects.extend(_stated_extent_defects(key, parquet, geo, files.row_boxes, subject=subject))
    if rows:
        defects.extend(_order_defects(key, parquet, geo, bboxes, subject=subject))


def _order_defects(
    key: str,
    parquet: Any,
    geo: dict[str, Any],
    bboxes: _Boxes | None,
    *,
    subject: str,
) -> list[DataDefect]:
    """Spatial ordering, from the row-group boxes when the footer gives them, else from the rows."""
    meta = parquet.metadata
    shape = (meta.num_rows, meta.num_row_groups)
    if bboxes is None:
        # Without per-row-group boxes the footer check cannot run, so the
        # row check judges the file (formats.md, Row check).
        return _row_ordering_defects(key, parquet, geo, shape, subject=subject)
    boxes, kept = bboxes
    if not boxes:
        return []  # no row has a position, so the rows have no spatial order
    row_counts = [meta.row_group(i).num_rows for i in kept]
    sizes = _rowgroup_compressed_sizes(meta)
    layout = _RowGroupLayout(boxes, kept, row_counts, [sizes[i] for i in kept], shape)
    return _ordering_defects(key, parquet, geo, layout, subject=subject)


def _check_geoparquet_version(
    key: str, geo: dict[str, Any], *, native: bool, subject: str | None = None
) -> list[DataDefect]:
    """The ``geo`` metadata MUST declare GeoParquet 1.1 or 2.x (PORTO-FMT-004).

    A pre-release, or a stale ``geo`` key on a file with native geo columns, is only a warning.
    """
    subject = subject or f"asset '{key}'"
    version = geo.get("version")
    matched = _GEOPARQUET_VERSION.fullmatch(version) if isinstance(version, str) else None
    if matched is not None and matched.group("pre") is None:
        return []
    described = repr(version) if version is not None else "no version"
    if matched is not None:
        message = f"{subject} geo metadata declares the pre-release {described}"
        severity = Severity.WARNING
    else:
        message = f"{subject} geo metadata declares {described}"
        severity = Severity.WARNING if native else Severity.ERROR
    if native:
        message += "; the native geospatial columns meet the rule, but the geo key is stale"
    return [
        DataDefect(
            DAT_GEOPARQUET_VERSION,
            severity,
            f"{message}; data must be GeoParquet 1.1 or 2.x",
            key,
        )
    ]


def _check_geometry_columns(
    key: str, parquet: Any, geo: dict[str, Any], *, native: bool, subject: str
) -> list[DataDefect]:
    """GeoParquet: each column that the ``geo`` metadata describes is in the file.

    On a file with native geo columns, such a ``geo`` key is stale, which is only a warning.
    """
    columns = geo.get("columns")
    described = [geo.get("primary_column"), *(columns if isinstance(columns, dict) else ())]
    present = set(parquet.schema_arrow.names)
    missing = sorted({name for name in described if name is not None and name not in present})
    if not missing:
        return []
    return [
        DataDefect(
            DAT_GEOPARQUET_VERSION,
            Severity.WARNING if native else Severity.ERROR,
            f"{subject} geo metadata describes geometry column(s) {', '.join(map(repr, missing))},"
            " which the file does not have",
            key,
        )
    ]


# GeoParquet 1.1 or 2.x, with an optional semver pre-release suffix.
_GEOPARQUET_VERSION = re.compile(r"(?:1\.1|2\.\d+)(?:\.\d+)*(?P<pre>-[0-9A-Za-z.-]+)?")


def _native_geometry(parquet: Any) -> str | None:
    """The primary native GEOMETRY/GEOGRAPHY column, None when the file has none."""
    return _primary_geometry_column(parquet, {})


def _native_primary(parquet: Any, geo: dict[str, Any]) -> str | None:
    """The native column that the ``geo`` key names as primary, else the file's own primary one."""
    declared = geo.get("primary_column")
    return declared if declared in _native_geo_columns(parquet) else _native_geometry(parquet)


def _native_geo(parquet: Any, geo: dict[str, Any]) -> dict[str, Any]:
    """The key for a native file whose own key does not describe the primary geometry.

    An entry can still give the covering of its column. The native statistics come before it.
    """
    primary, columns = _native_primary(parquet, geo), geo.get("columns")
    described = dict(columns) if isinstance(columns, dict) else {}
    found = {"primary_column": primary, "columns": described}
    entry = described.pop(primary, None)
    if isinstance(entry, dict) and _native_bboxes(parquet, found) is None:
        described[primary] = {"covering": entry.get("covering")}
        if not _covering_bboxes(parquet, found):
            del described[primary]
    return found


def _native_geo_columns(parquet: Any) -> list[str]:
    """Columns whose Parquet logical type is ``GEOMETRY`` or ``GEOGRAPHY``.

    Read from the Parquet schema, so no geoarrow extension is needed; pyarrow < 21 finds none.
    """
    schema = getattr(parquet.metadata, "schema", None)
    if schema is None:
        return []
    names: list[str] = []
    for i in range(len(schema)):
        column = schema.column(i)
        logical = getattr(column, "logical_type", None)
        if logical is None:
            continue
        try:
            kind = _json.loads(logical.to_json()).get("Type")
        except (ValueError, TypeError, AttributeError):
            continue
        if kind in ("Geometry", "Geography"):
            names.append(column.path)
    return names


def _primary_geometry_column(parquet: Any, geo: dict[str, Any]) -> str | None:
    """The column the per-row-group statistics are read from.

    The ``geo`` key names it; otherwise ``geometry``, else the first native geospatial column.
    """
    primary = geo.get("primary_column")
    if isinstance(primary, str):
        return primary
    native = _native_geo_columns(parquet)
    if not native:
        return None
    return "geometry" if "geometry" in native else native[0]


def _native_crs(parquet: Any, name: str) -> str | None:
    """The ``crs`` string of a native geospatial column, None when absent."""
    schema = getattr(parquet.metadata, "schema", None)
    if schema is None:
        return None
    for i in range(len(schema)):
        column = schema.column(i)
        if column.path != name:
            continue
        logical = getattr(column, "logical_type", None)
        if logical is None:
            return None
        try:
            crs = _json.loads(logical.to_json()).get("crs")
        except (ValueError, TypeError, AttributeError):
            return None
        return crs if isinstance(crs, str) else None
    return None


# A CRS registry identifier `<authority>:<code>`, which also matches `srid:<identifier>`.
# Resolving one needs a registry, so PORTO-FMT-081 prefers inline PROJJSON or `projjson:<key>`.
_AUTHORITY_CODE = re.compile(r"[A-Za-z][A-Za-z0-9_]*:[A-Za-z0-9_.]+\Z")


def _check_native_crs(
    key: str, parquet: Any, columns: list[str], *, subject: str | None = None
) -> list[DataDefect]:
    """Each native geospatial column's CRS resolves from the file alone (PORTO-FMT-081, SHOULD).

    Only for a file with no ``geo`` key. Absent is OGC:CRS84; else PROJJSON or ``projjson:<key>``.
    """
    subject = subject or f"asset '{key}'"
    defects: list[DataDefect] = []
    for name in columns:
        crs = _native_crs(parquet, name)
        if crs is None:
            continue  # absent: OGC:CRS84 by definition
        value = crs.strip()
        if not value or value == "OGC:CRS84":
            continue
        if value.startswith("{"):
            try:
                _json.loads(value)
                continue  # inline PROJJSON
            except ValueError:
                defects.append(
                    DataDefect(
                        DAT_NATIVE_CRS,
                        Severity.WARNING,
                        f"{subject} geometry column '{name}' carries a crs that opens "
                        "like JSON but does not parse; use inline PROJJSON or a "
                        "projjson:<key> reference",
                        key,
                    )
                )
                continue
        if value.startswith("projjson:"):
            defects.extend(_projjson_reference_defects(key, parquet, name, value, subject=subject))
            continue
        if _AUTHORITY_CODE.match(value):
            defects.append(
                DataDefect(
                    DAT_NATIVE_CRS,
                    Severity.WARNING,
                    f"{subject} geometry column '{name}' declares its CRS as '{value}', "
                    "which needs a CRS registry to resolve; inline PROJJSON lets a "
                    "reader resolve it from the file alone",
                    key,
                )
            )
            continue
        defects.append(
            DataDefect(
                DAT_NATIVE_CRS,
                Severity.WARNING,
                f"{subject} geometry column '{name}' crs '{value}' is not inline PROJJSON "
                "or a projjson:<key> reference, so a reader cannot resolve it from the file",
                key,
            )
        )
    return defects


def _projjson_reference_defects(
    key: str, parquet: Any, name: str, value: str, *, subject: str
) -> list[DataDefect]:
    """A ``projjson:<key>`` crs resolves against the file's key-value metadata."""
    meta_key = value[len("projjson:") :]
    kv = getattr(parquet.metadata, "metadata", None) or {}
    raw = kv.get(meta_key.encode())
    if raw is None:
        return [
            DataDefect(
                DAT_NATIVE_CRS,
                Severity.WARNING,
                f"{subject} geometry column '{name}' crs names file metadata key "
                f"'{meta_key}', which the file does not carry",
                key,
            )
        ]
    try:
        _json.loads(raw)
    except (ValueError, TypeError):
        return [
            DataDefect(
                DAT_NATIVE_CRS,
                Severity.WARNING,
                f"{subject} geometry column '{name}' crs names file metadata key "
                f"'{meta_key}', which does not hold PROJJSON",
                key,
            )
        ]
    return []


@dataclass(frozen=True)
class _MalformedGeo:
    message: str


def _arrow_geo(parquet: Any) -> bytes | None:
    """The ``geo`` key in the copy of the Arrow schema that an Arrow writer stores."""
    raw: bytes | None = (parquet.schema_arrow.metadata or {}).get(b"geo")
    return raw


def geo_metadata(parquet: Any) -> dict[str, Any] | _MalformedGeo | None:
    """The ``geo`` key: absent, malformed, or parsed.

    A ``primary_column`` that is not text names no column, so the object is returned without it.
    """
    # The Arrow schema can hold the key that the file had before an edit, so the footer comes first.
    raw = (parquet.metadata.metadata or {}).get(b"geo", _arrow_geo(parquet))
    if raw is None:
        return None
    try:
        geo = _json.loads(raw)
    except (ValueError, TypeError) as exc:
        return _MalformedGeo(str(exc))
    if not isinstance(geo, dict):
        return _MalformedGeo(f"'{type(geo).__name__}' object has no attribute 'get'")
    if not isinstance(geo.get("primary_column"), str):
        geo.pop("primary_column", None)
    return geo


def _primary_entry(geo: dict[str, Any]) -> dict[str, Any]:
    """The ``geo`` metadata of the primary column, empty when it is missing or malformed."""
    columns, primary = geo.get("columns"), geo.get("primary_column")
    entry = columns.get(primary) if isinstance(columns, dict) and isinstance(primary, str) else None
    return entry if isinstance(entry, dict) else {}


def _describes_primary(parquet: Any, geo: dict[str, Any]) -> bool:
    """Whether the ``geo`` key has an entry for its primary column, and the file has the column."""
    return geo.get("primary_column") in parquet.schema_arrow.names and bool(_primary_entry(geo))


def _states_unknown_crs(geo: dict[str, Any]) -> bool:
    """A null ``crs`` means an unknown CRS in GeoParquet; an absent one means OGC:CRS84."""
    return _primary_entry(geo).get("crs", "") is None


def _unknown_crs(key: str, subject: str) -> DataDefect:
    return DataDefect(
        DAT_CONSISTENCY,
        Severity.INFO,
        f"{subject} geo metadata sets crs to null, so its CRS is unknown and rashid does not "
        "compare its bounds or CRS with the metadata",
        key,
        fix_hint="write the CRS of the coordinates as PROJJSON in the geo metadata, or leave "
        "crs out if they are longitude and latitude in OGC:CRS84",
    )


def _covering_paths(geo: dict[str, Any]) -> list[list[str]] | None:
    """The covering's four corner paths, or None unless each is a list of names."""
    covering = _primary_entry(geo).get("covering")
    bbox = covering.get("bbox") if isinstance(covering, dict) else None
    if not isinstance(bbox, dict):
        return None
    paths: list[Any] = [bbox.get(corner) for corner in _CORNERS]
    if not all(
        isinstance(path, list) and all(isinstance(name, str) for name in path) for path in paths
    ):
        return None
    return paths


def bbox_struct(
    parquet: Any, geo: dict[str, Any], *, policy: Literal["rows", "statistics"] = "rows"
) -> tuple[str, list[str]] | None:
    """Resolve covering paths for either row structs or footer statistics.

    ``rows`` needs four leaves in one shallow struct; ``statistics`` gives dotted names, empty root.
    """
    paths = _covering_paths(geo)
    if paths is None:
        return None
    if policy == "statistics":
        return "", [".".join(path) for path in paths]
    if not all(len(path) == _ROW_PATH_DEPTH for path in paths):
        return None
    roots = {path[0] for path in paths}
    if len(roots) == 1 and (root := roots.pop()) in parquet.schema_arrow.names:
        return root, [path[1] for path in paths]
    return None


def bbox_column_values(table: Any, bbox: tuple[str, list[str]]) -> list[Any]:
    """Per-row [xmin, ymin, xmax, ymax], or None for a row that carries none."""
    root, fields = bbox
    values: list[Any] = []
    for row in table.column(root).to_pylist():
        corners = [row.get(field) for field in fields] if isinstance(row, dict) else []
        numeric = [float(corner) for corner in corners if isinstance(corner, (int, float))]
        values.append(numeric if len(numeric) == len(_CORNERS) else None)
    return values


# --- tabular collections ----------------------------------------------------


def check_tabular(
    node: Node, key: str, asset: dict[str, Any], files: AssetFiles
) -> list[DataDefect]:
    """The Tabular Data SHOULDs for a plain-Parquet collection-level data asset.

    ``table:columns`` is always expected; ``extent.temporal`` only when the file has a time column.
    """
    if node.kind != "collection" or "data" not in roles_of(asset):
        return []
    try:
        parquet = files.parquet()
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return []
    if geo_metadata(parquet) is not None or _native_geometry(parquet) is not None:
        return []  # GeoParquet: the geospatial storage rules own it
    defects: list[DataDefect] = []
    if not has_table_columns(node, asset):
        defects.append(
            DataDefect(
                DAT_TABULAR,
                Severity.WARNING,
                f"tabular asset '{key}': the collection does not document its columns "
                "with the table extension (table:columns)",
                key,
            )
        )
    if _has_temporal_column(parquet) and not _has_temporal_extent(node):
        defects.append(
            DataDefect(
                DAT_TABULAR,
                Severity.WARNING,
                f"tabular asset '{key}' carries a temporal column but the collection "
                "does not populate extent.temporal",
                key,
            )
        )
    return defects


def check_vector_columns(
    node: Node, key: str, asset: dict[str, Any], files: AssetFiles
) -> list[DataDefect]:
    """The table-extension SHOULDs for a GeoParquet data asset (PORTO-FMT-046, PORTO-FMT-047).

    The collection, and an item with a GeoParquet data asset, SHOULD carry ``table:columns``.
    """
    if "data" not in roles_of(asset):
        return []
    try:
        parquet = files.parquet()
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return []
    geo = geo_metadata(parquet)
    if isinstance(geo, _MalformedGeo) or (geo is None and _native_geometry(parquet) is None):
        return []  # plain Parquet: the Tabular Data SHOULDs own it
    if has_table_columns(node, asset):
        return []
    where = (
        "the item does not document its columns in properties"
        if node.kind == "item"
        else "the collection does not document its columns"
    )
    return [
        DataDefect(
            DAT_VECTOR_COLUMNS,
            Severity.WARNING,
            f"vector asset '{key}': {where} with the table extension (table:columns)",
            key,
        )
    ]


def partitioned_vector_columns(node: Node, parquet: Any) -> list[DataDefect] | None:
    """PTL-DAT-017 for a partitioned vector collection with no ``table:columns`` (PORTO-FMT-046).

    None when the ``geo`` metadata of this partition file cannot say whether the data is vector.
    """
    geo = geo_metadata(parquet)
    if isinstance(geo, _MalformedGeo):
        return None
    if geo is None and _native_geometry(parquet) is None:
        return []  # plain Parquet: the Tabular Data SHOULDs own it
    if has_data_asset(node) or isinstance(node.data.get("table:columns"), list):
        return []
    return [
        DataDefect(
            DAT_VECTOR_COLUMNS,
            Severity.WARNING,
            "partitioned vector collection: the collection does not document its columns"
            " with the table extension (table:columns)",
            "",
            json_pointer=json_pointer("partition:glob"),
        )
    ]


def _has_temporal_column(parquet: Any) -> bool:
    return any(pa.types.is_temporal(field.type) for field in parquet.schema_arrow)


def _has_temporal_extent(node: Node) -> bool:
    extent = node.data.get("extent")
    temporal = extent.get("temporal") if isinstance(extent, dict) else None
    intervals = temporal.get("interval") if isinstance(temporal, dict) else None
    if not isinstance(intervals, list):
        return False
    return any(
        isinstance(interval, list) and any(bound is not None for bound in interval)
        for interval in intervals
    )


# Row-group boxes, and the index of the row group each one belongs to.
_Box = tuple[float, float, float, float]
_Boxes = tuple[list[_Box], list[int]]


def _rowgroup_stat_defects(
    key: str,
    parquet: Any,
    geo: dict[str, Any],
    *,
    recommend_covering: bool = True,
    subject: str | None = None,
) -> tuple[_Boxes | None, list[DataDefect]]:
    """Per-row-group [minx, miny, maxx, maxy] boxes with row-group indexes, plus statistics defects.

    Covering or native stats satisfy the MUST (PORTO-FMT-007); native alone warns on 2.x (PORTO-FMT-008).
    """
    subject = subject or f"asset '{key}'"
    covering = _covering_bboxes(parquet, geo)
    boxes = covering or _native_bboxes(parquet, geo)
    if boxes is None:
        return None, [
            DataDefect(
                DAT_ROWGROUP_STATS,
                Severity.ERROR,
                f"{subject} provides no per-row-group spatial statistics "
                "(no bbox covering column with min/max stats, nor native GeospatialStatistics)",
                key,
            )
        ]
    bare = [
        name
        for name in _native_geo_columns(parquet)
        if name != geo.get("primary_column")
        and not _covering_bboxes(parquet, {**geo, "primary_column": name})
        and _native_bboxes(parquet, {"primary_column": name}) is None
    ]
    if bare:
        # pyarrow writes no statistics for GEOGRAPHY, and the covering alone can meet PORTO-FMT-007.
        severity = Severity.ERROR if covering is None else Severity.WARNING
        return boxes, [
            DataDefect(
                DAT_ROWGROUP_STATS,
                severity,
                f"{subject} has native geospatial column(s) {', '.join(bare)} without "
                "a covering or GeospatialStatistics in every row group",
                key,
            )
        ]
    if covering is not None or not recommend_covering:
        return boxes, []
    return boxes, [
        DataDefect(
            DAT_ROWGROUP_STATS,
            Severity.WARNING,
            f"{subject} relies on native GeospatialStatistics without a bbox "
            "covering column; a covering column remains recommended for "
            "page-level pruning",
            key,
        )
    ]


def _native_bboxes(parquet: Any, geo: dict[str, Any]) -> _Boxes | None:
    """Per-row-group boxes, with row-group indexes, from native ``GeospatialStatistics``.

    A chunk of null and empty geometries is skipped as prunable; returns None when a chunk lacks statistics.
    """
    primary = geo.get("primary_column")
    if not isinstance(primary, str):
        return None
    meta = parquet.metadata
    index = _column_index(meta)
    j = index.get(primary)
    if j is None:
        return None
    boxes: list[tuple[float, float, float, float]] = []
    kept: list[int] = []
    for i in range(meta.num_row_groups):
        stats = getattr(meta.row_group(i).column(j), "geo_statistics", None)
        if stats is None:
            return None
        corners = (stats.xmin, stats.ymin, stats.xmax, stats.ymax)
        if None in corners:
            if not _holds_no_geometry(parquet, i, primary):
                return None
            continue
        boxes.append(tuple(float(c) for c in corners))  # type: ignore[arg-type]
        kept.append(i)
    return boxes, kept


def _holds_no_geometry(parquet: Any, group: int, column: Any) -> bool:
    """Whether every geometry of ``column`` in row group ``group`` is null or empty.

    The footer does not say so, so this reads the chunk; only for a row group with no box.
    """
    try:
        chunk = _column_of(parquet.read_row_group(group, columns=[column]), column)
        values, _ = distinct_values(chunk)
        if _is_text(values):
            return False
        if not _is_binary(values.type):
            return all(np.isnan(numbers).all() for numbers in _coordinates(values))
        geometries = from_wkb(values.to_numpy(zero_copy_only=False), on_invalid="raise")
    except Exception:  # an unreadable chunk does not prove the statistics
        return False
    return bool(np.all(shapely.is_missing(geometries) | shapely.is_empty(geometries)))


def _column_of(table: Any, path: str) -> Any:
    """The column at ``path``, which joins the names of the structs around a nested one."""
    while path not in table.column_names and any(pa.types.is_struct(f.type) for f in table.schema):
        table = table.flatten()
    return table.column(path)


def _is_text(values: Any) -> bool:
    """Whether a binary value has no WKB byte-order mark; shapely also decodes hexadecimal text."""
    return _is_binary(values.type) and any(
        value is not None and value[:1] not in {b"\x00", b"\x01"} for value in values.to_pylist()
    )


def _is_binary(kind: Any) -> bool:
    return any(
        check(kind)
        for check in (pa.types.is_binary, pa.types.is_large_binary, pa.types.is_binary_view)
    )


def _coordinates(array: Any) -> Iterator[Any]:
    """The coordinates of a native GeoArrow array, as arrays of floats with NaN for null.

    A position is a struct of x and y, or a fixed-size list of two to four numbers.
    """
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    if pa.types.is_struct(array.type) and {"x", "y"} <= {field.name for field in array.type}:
        leaves = array.flatten()
    elif pa.types.is_fixed_size_list(array.type) and array.type.list_size in {2, 3, 4}:
        leaves = [array.flatten()]
    elif pa.types.is_list(array.type) or pa.types.is_large_list(array.type):
        if pa.types.is_null(array.type.value_type):
            raise TypeError(f"{array.type} holds no coordinates")
        yield from _coordinates(array.flatten())
        return
    else:
        leaves = [array]
        if not pa.types.is_null(array.type):
            raise TypeError(f"{array.type} holds no coordinates")
    for leaf in leaves:
        if not (pa.types.is_floating(leaf.type) or pa.types.is_null(leaf.type)):
            raise TypeError(f"{leaf.type} is no coordinate")
        yield leaf.to_numpy(zero_copy_only=False).astype(float)


def distinct_values(column: Any) -> tuple[Any, Any]:
    """The values of a column, and for each row the position of its value, or -1 for no value.

    The rows of a dictionary can share one large geometry, so it stays one value.
    """
    array = column.combine_chunks()
    if isinstance(array, pa.ChunkedArray):
        array = pa.concat_arrays(array.chunks)
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    if not pa.types.is_dictionary(array.type):
        return array, np.arange(len(array))
    codes = array.indices.cast(pa.int64()).fill_null(-1).to_numpy(zero_copy_only=False)
    used, index = np.unique(codes, return_inverse=True)
    if used.size and used[0] < 0:
        used, index = used[1:], index - 1
    return array.dictionary.take(pa.array(used)), index


def _covering_leaf_indices(parquet: Any, geo: dict[str, Any]) -> dict[str, int] | None:
    """Resolve all four covering leaves only when they are number columns in the Parquet schema."""
    covering = bbox_struct(parquet, geo, policy="statistics")
    if covering is None:
        return None
    index = _column_index(parquet.metadata)
    paths = covering[1]
    named = _covering_paths(geo) or []
    if not all(path in index for path in paths) or not all(
        _is_nested_leaf(parquet.schema_arrow, path) for path in named
    ):
        return None
    schema = parquet.metadata.schema
    footer = [schema.column(j).path for j in range(len(schema))]
    if any(footer.count(path) != 1 for path in paths):
        return (
            None  # a column can have the dotted name of a leaf, and the footer tells no difference
        )
    if not all(_holds_numbers(schema.column(index[path])) for path in paths):
        return None
    return dict(zip(_CORNERS, (index[path] for path in paths), strict=True))


def _is_nested_leaf(schema: Any, path: list[str]) -> bool:
    """Whether each name of ``path`` is a field of the one before; the joined names can lie."""
    for depth, name in enumerate(path):
        if (depth and not pa.types.is_struct(schema)) or schema.get_field_index(name) < 0:
            return False
        schema = schema.field(name).type
    return not pa.types.is_nested(schema)


def _holds_numbers(column: Any) -> bool:
    """Whether a schema column holds plain numbers, not text, flags, dates, or times."""
    logical = column.logical_type.type
    return logical == "DECIMAL" or (
        logical in {"NONE", "INT"} and column.physical_type in {"INT32", "INT64", "FLOAT", "DOUBLE"}
    )


def _covering_bboxes(parquet: Any, geo: dict[str, Any]) -> _Boxes | None:
    """Per-row-group boxes, with row-group indexes, from the 1.1 ``bbox`` covering's stats.

    A row group with no geometry is left out, as the indexes show. None if the covering is unusable.
    """
    leaves = _covering_leaf_indices(parquet, geo)
    if leaves is None:
        return None
    meta = parquet.metadata
    groups = [meta.row_group(i) for i in range(meta.num_row_groups)]
    if any(group.column(leaf).statistics is None for group in groups for leaf in leaves.values()):
        return None
    primary = geo.get("primary_column")
    boxes: list[_Box] = []
    kept: list[int] = []
    for i, group in enumerate(groups):
        minx = group.column(leaves["xmin"]).statistics.min
        miny = group.column(leaves["ymin"]).statistics.min
        maxx = group.column(leaves["xmax"]).statistics.max
        maxy = group.column(leaves["ymax"]).statistics.max
        if None in (minx, miny, maxx, maxy) or _is_reversed(minx, maxx):
            if not _holds_no_geometry(parquet, i, primary):
                return None  # a real geometry without a box
            continue
        boxes.append((float(minx), float(miny), float(maxx), float(maxy)))
        kept.append(i)
    return boxes, kept


def _column_index(meta: Any) -> dict[str, int]:
    if meta.num_row_groups == 0:
        return {}
    group = meta.row_group(0)
    return {group.column(j).path_in_schema: j for j in range(group.num_columns)}


def _rowgroup_compressed_sizes(meta: Any) -> list[float]:
    """Each row group's compressed bytes, the footer check's byte weights.

    Summed from the footer's column chunks, so remote and local validators read the same value.
    """
    sizes: list[float] = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        sizes.append(
            float(sum(group.column(j).total_compressed_size for j in range(group.num_columns)))
        )
    return sizes


@dataclass(frozen=True)
class _RowGroupLayout:
    """The footer facts the ordering verdict reads: boxes, rows, bytes.

    All cover boxed row groups only, which ``kept`` numbers; ``shape`` is (rows, row groups).
    """

    bboxes: list[tuple[float, float, float, float]]
    kept: list[int]
    row_counts: list[int]
    sizes: list[float]
    shape: tuple[int, int]


def _ordering_defects(
    key: str,
    parquet: Any,
    geo: dict[str, Any],
    layout: _RowGroupLayout,
    *,
    subject: str,
) -> list[DataDefect]:
    """Spatial ordering (PORTO-FMT-006), measured by incubating spatial-order.md, so it only warns.

    Eight or more row groups: the footer check decides unless undefined. Else the row check does.
    """
    rows, groups = layout.shape
    weights = [float(n) for n in layout.row_counts]
    score = _pruning_score(layout.bboxes, weights, layout.sizes)
    verdict = _footer_verdict(score)
    if verdict == "pass":
        return []
    if verdict == "fail":
        score = replace(score, largest=tuple(layout.kept[i] for i in score.largest))
        summary = _pruning_summary(score, "row group", judged=True)
        return [
            DataDefect(
                DAT_ORDERING,
                Severity.WARNING,
                f"{subject} rows are not spatially ordered across its "
                f"{_plural(groups, 'row group')}: {summary}",
                key,
                fix_hint=_ORDERING_HINT,
            )
        ]
    defects: list[DataDefect] = []
    if 1 < groups < _MIN_ORDERING_ROW_GROUPS and rows >= _MIN_ORDERING_ROWS:
        # One box is the extent itself and has no layout to describe; under the
        # row floor the row check's own INFO says why there is no verdict.
        summary = _pruning_summary(score, "row group", judged=False)
        defects.append(
            DataDefect(
                DAT_ORDERING,
                Severity.INFO,
                f"{subject} has {_plural(groups, 'row group')}, under the "
                f"{_MIN_ORDERING_ROW_GROUPS} the footer check needs, so its rows are "
                f"judged instead and its layout is only reported: {summary}",
                key,
            )
        )
    defects.extend(_row_ordering_defects(key, parquet, geo, (rows, groups), subject=subject))
    return defects


def _row_ordering_defects(
    key: str,
    parquet: Any,
    geo: dict[str, Any],
    shape: tuple[int, int],
    *,
    subject: str | None = None,
) -> list[DataDefect]:
    """The row check of spatial-order.md, for under eight row groups or no row-group statistics.

    Ten file-order chunks take the row-group metric. A reason it cannot run is an INFO, not silence.
    """
    rows, groups = shape
    subject = subject or f"asset '{key}'"
    if rows < _MIN_ORDERING_ROWS:
        return [_unevaluated(key, subject, rows, groups, _floors_not_reached())]
    row_boxes = _row_bboxes(parquet, geo)
    # Apply the floor to rows that carry a box: rows without geometry have no position.
    if row_boxes is None:
        why = " whose row boxes cannot be read from a covering or a WKB geometry"
        return [_unevaluated(key, subject, rows, groups, why)]
    boxed = sum(1 for b in row_boxes if b is not None)
    chunks, weights = _chunked_bboxes(row_boxes)
    score = _pruning_score(chunks, weights, weights)
    verdict = _row_verdict(score, boxed)
    if verdict == "too-few-rows":
        verb = "carries" if boxed == 1 else "carry"
        why = f" of which {boxed} {verb} a bounding box{_floors_not_reached()}"
        return [_unevaluated(key, subject, rows, groups, why)]
    if verdict == "none":
        return [_unevaluated(key, subject, rows, groups, _undefined_efficiency())]
    if verdict == "pass":
        return []
    # n is the number of chunks that carry a box (the row check of spatial-order.md), so the
    # reference shrinks with them rather than staying at ten cells.
    split = f"split into {_ORDERING_CHUNKS} chunks in file order"
    if len(chunks) < _ORDERING_CHUNKS:
        split += f", {len(chunks)} of which carry a box"
    summary = _pruning_summary(score, "chunk", judged=True)
    return [
        DataDefect(
            DAT_ORDERING,
            Severity.WARNING,
            f"{subject} rows are not spatially ordered: {rows} rows in "
            f"{_plural(groups, 'row group')}, {split}, {summary}",
            key,
            fix_hint=_ORDERING_HINT,
        )
    ]


def _footer_verdict(score: _PruningScore) -> str:
    """The footer verdict as the spatial-order vectors name it (spatial-order.md, Footer check).

    ``pass`` or ``fail`` from eight boxes with a defined efficiency, otherwise ``row-check``."""
    if score.count < _MIN_ORDERING_ROW_GROUPS or score.below_bar is None:
        return "row-check"
    return "fail" if score.below_bar else "pass"


def _row_verdict(score: _PruningScore, boxed_rows: int) -> str:
    """The row verdict as the spatial-order vectors name it (spatial-order.md, row floor).

    ``too-few-rows`` under 200 boxed rows, ``none`` for undefined efficiency, else pass or fail."""
    if boxed_rows < _MIN_ORDERING_ROWS:
        return "too-few-rows"
    if score.below_bar is None:
        return "none"
    return "fail" if score.below_bar else "pass"


def _floors_not_reached() -> str:
    return (
        f", too few rows to judge: the row check needs {_MIN_ORDERING_ROWS} rows "
        "with a bounding box"
    )


def _undefined_efficiency() -> str:
    return ", whose chunk boxes leave the pruning efficiency undefined"


def _unevaluated(key: str, subject: str, rows: int, groups: int, why: str) -> DataDefect:
    """The row check could not run, and says why rather than staying silent."""
    return DataDefect(
        DAT_ORDERING,
        Severity.INFO,
        f"{subject} holds {rows} rows in {_plural(groups, 'row group')}{why}, so spatial "
        "ordering could not be evaluated",
        key,
    )


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _chunked_bboxes(
    row_boxes: list[tuple[float, float, float, float] | None],
) -> tuple[list[tuple[float, float, float, float]], list[float]]:
    """Box each of the ten file-order chunks, as row groups would have been.

    Chunk ``k`` is rows ``floor(kN/10) <= i < floor((k+1)N/10)``, as the spec pins; empty ones drop.
    """
    total = len(row_boxes)
    chunks: list[tuple[float, float, float, float]] = []
    weights: list[float] = []
    for k in range(_ORDERING_CHUNKS):
        boxed = [
            b
            for b in row_boxes[k * total // _ORDERING_CHUNKS : (k + 1) * total // _ORDERING_CHUNKS]
            if b is not None
        ]
        if boxed:
            chunks.append(bbox_union(boxed))
            weights.append(float(len(boxed)))
    return chunks, weights


def _row_bboxes(
    parquet: Any, geo: dict[str, Any]
) -> list[tuple[float, float, float, float] | None] | None:
    """Per-row [minx, miny, maxx, maxy] in file order, the row boxes of spatial-order.md.

    From the bbox covering, else the primary geometry; a row with no position stays as ``None``.
    """
    if _declares_covering(geo):
        boxes = _covering_row_bboxes(parquet, geo)
    else:
        boxes = _geometry_row_bboxes(parquet, geo)
    if boxes is None or all(b is None for b in boxes):
        return None
    return boxes


def _declares_covering(geo: dict[str, Any]) -> bool:
    columns = geo.get("columns")
    entry = columns.get(geo.get("primary_column")) if isinstance(columns, dict) else None
    covering = entry.get("covering") if isinstance(entry, dict) else None
    return isinstance(covering, dict) and isinstance(covering.get("bbox"), dict)


def _covering_row_bboxes(
    parquet: Any, geo: dict[str, Any]
) -> list[tuple[float, float, float, float] | None] | None:
    """Row boxes from the covering's four float64 leaves, not the geometry.

    None when the leaves sit deeper than one struct level, or cannot be read."""
    paths = _covering_paths(geo)
    if paths is None or not all(len(path) == _ROW_PATH_DEPTH for path in paths):
        return None
    if len({p[0] for p in paths}) != 1 or _covering_leaf_indices(parquet, geo) is None:
        return None
    try:
        flat = parquet.read(columns=[paths[0][0]]).flatten()
        corners = [flat.column(f"{p[0]}.{p[1]}").to_pylist() for p in paths]
        return [_row_box(values) for values in zip(*corners, strict=True)]
    except Exception:
        return None


def _row_box(corners: tuple[Any, ...]) -> tuple[float, float, float, float] | None:
    """The covering box of a row, or None for a null or empty geometry, which has no position."""
    if any(value is None for value in corners):
        return None
    minx, miny, maxx, maxy = map(float, corners)
    if _is_reversed(minx, maxx) or any(map(math.isnan, (minx, miny, maxx, maxy))):
        return None
    return minx, miny, maxx, maxy


def _is_reversed(low: float, high: float) -> bool:
    """Whether a box runs from infinity to minus infinity, as some writers box an empty geometry."""
    return (low, high) == (math.inf, -math.inf)


def _geometry_row_bboxes(
    parquet: Any, geo: dict[str, Any]
) -> list[tuple[float, float, float, float] | None] | None:
    """Row boxes from the primary geometry column's WKB, for a file with no covering.

    Coordinate min/max, approximate for ``GEOGRAPHY`` as the spec accepts; no antimeridian handling.
    """
    primary = geo.get("primary_column")
    if not isinstance(primary, str):
        return None
    try:
        column = _column_of(parquet.read(columns=[primary]), primary)
        values, index = distinct_values(column)
        if not _is_binary(values.type):
            return None  # another encoding, such as native GeoArrow
        geometries = from_wkb(values.to_numpy(zero_copy_only=False), on_invalid="ignore")
    except Exception:
        return None
    # The last row is for the index -1, a null.
    bounds = np.vstack([shapely.bounds(geometries), np.full(4, np.nan)])[index]
    missing = np.any(np.isnan(bounds), axis=1)
    boxes: list[tuple[float, float, float, float] | None] = []
    for row, absent in zip(bounds.tolist(), missing, strict=True):
        if absent:
            boxes.append(None)  # null, empty or undecodable geometry: no position
            continue
        boxes.append((row[0], row[1], row[2], row[3]))
    return boxes


def _ideal_grid_boxes(
    extent: tuple[float, float, float, float], count: int
) -> list[tuple[float, float, float, float]]:
    """The best layout this box count allows: a near-square tiling of the extent.

    ``ceil(sqrt(count))`` columns, laid row by row, the last row stretched so every cell is covered.
    """
    if count <= 0:
        return []
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    height = (extent[3] - extent[1]) / rows
    boxes: list[tuple[float, float, float, float]] = []
    for row in range(rows):
        in_row = cols if row < rows - 1 else count - cols * (rows - 1)
        width = (extent[2] - extent[0]) / in_row
        boxes.extend(
            (
                extent[0] + col * width,
                extent[1] + row * height,
                extent[0] + (col + 1) * width,
                extent[1] + (row + 1) * height,
            )
            for col in range(in_row)
        )
    return boxes


def _axis_overlap_share(a0: float, a1: float, g0: float, g1: float, half: float) -> float:
    """Chance a centre drawn uniformly on ``[a0, a1]`` lands in ``[g0, g1]`` grown by ``half``.

    A zero-width span puts all its probability on ``a0`` (formats.md, single-coordinate rule).
    """
    g0, g1 = g0 - half, g1 + half
    if a1 <= a0:
        return 1.0 if g0 <= a0 <= g1 else 0.0
    return min(1.0, max(0.0, (min(a1, g1) - max(a0, g0)) / (a1 - a0)))


def _weighted_skip_rate(
    boxes: list[tuple[float, float, float, float]],
    rows: list[float],
    sizes: list[float],
    fraction: float = _QUERY_FRACTION,
) -> float:
    """Expected share of the file's bytes a query window skips (formats.md:38).

    The window centres in box ``i`` with probability ``rows_i / N`` and spans ``fraction`` of it.
    """
    if not boxes:
        return 0.0
    total_rows = float(sum(rows))
    total_size = float(sum(sizes))
    read = 0.0
    for j, target in enumerate(boxes):
        hit = 0.0
        for i, source in enumerate(boxes):
            half_w = fraction * (source[2] - source[0]) / 2.0
            half_h = fraction * (source[3] - source[1]) / 2.0
            fx = _axis_overlap_share(source[0], source[2], target[0], target[2], half_w)
            fy = _axis_overlap_share(source[1], source[3], target[1], target[3], half_h)
            hit += rows[i] / total_rows * fx * fy
        read += sizes[j] / total_size * hit
    return max(0.0, 1.0 - read)


@dataclass(frozen=True)
class _PruningScore:
    """How well a layout of boxes prunes, against the best its count allows.

    ``area_sum`` is reported since efficiency saturates at high counts; ``largest`` names outliers.
    """

    count: int
    achieved: float
    achievable: float
    area_sum: float | None
    read_profile: tuple[float, ...] = ()
    largest: tuple[int, ...] = ()

    @property
    def efficiency(self) -> float | None:
        """``achieved / achievable``, clipped at 1.0; ``None`` where no layout could skip anything.

        The tolerance absorbs a ulp, so one row group is undefined here as it is in gpio.
        """
        if self.achievable <= _NO_SKIP:
            return None
        return min(1.0, self.achieved / self.achievable)

    @property
    def below_bar(self) -> bool | None:
        """The verdict, or ``None`` where there is none.

        An undefined efficiency is neither pass nor fail; the spatial-order vectors pin ``null``.
        """
        efficiency = self.efficiency
        if efficiency is None:
            return None
        return efficiency < _MIN_SKIP_EFFICIENCY


def _pruning_score(
    bboxes: list[tuple[float, float, float, float]],
    rows: list[float] | None = None,
    sizes: list[float] | None = None,
) -> _PruningScore:
    """Score a layout of boxes by the share of its bytes a query window skips.

    The extent is the union of the boxes; without byte counts, bytes weigh as rows (``s_i = r_i``).
    """
    rows = rows if rows is not None else [1.0] * len(bboxes)
    sizes = sizes if sizes is not None else list(rows)
    extent = bbox_union(bboxes)
    achieved = _weighted_skip_rate(bboxes, rows, sizes)
    reference = _ideal_grid_boxes(extent, len(bboxes))
    achievable = _weighted_skip_rate(reference, [1.0] * len(reference), [1.0] * len(reference))
    extent_area = _bbox_area(extent)
    area_sum = sum(_bbox_area(b) for b in bboxes) / extent_area if extent_area > 0 else None
    profile = tuple(
        1.0 - _weighted_skip_rate(bboxes, rows, sizes, fraction) for fraction in _REPORT_FRACTIONS
    )
    ranked = sorted(range(len(bboxes)), key=lambda i: _bbox_area(bboxes[i]), reverse=True)
    return _PruningScore(len(bboxes), achieved, achievable, area_sum, profile, tuple(ranked[:3]))


def _pruning_summary(
    score: _PruningScore, unit: str, *, judged: bool, bar: float = _MIN_SKIP_EFFICIENCY
) -> str:
    """The measured quantity for a message, leading with the absolute cost.

    spatial-order.md order: read share, achievable rate, efficiency, window profile, area sum.
    """
    efficiency = "undefined" if score.efficiency is None else f"{score.efficiency:.2f}"
    verdict = f", under the {bar:.2f} bar" if judged else ""
    text = (
        f"a typical query window, sized {_QUERY_FRACTION:.0%} of the {unit} it lands in, "
        f"reads {1.0 - score.achieved:.0%} of the bytes against "
        f"{1.0 - score.achievable:.0%} for an ideal tiling "
        f"(efficiency {efficiency}{verdict})"
    )
    if len(score.read_profile) == len(_REPORT_FRACTIONS):
        small, _, large = score.read_profile
        text += f"; windows at 1% and 25% read {small:.0%} and {large:.0%}"
    if score.area_sum is not None:
        text += f"; the boxes sum to {score.area_sum:.2f} of the extent"
    if judged and score.below_bar and score.largest:
        named = ", ".join(str(i) for i in score.largest)
        text += f"; the largest boxes are {unit}s {named}, counted from 0"
    return text


def _bbox_area(b: tuple[float, float, float, float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _bbox_overlaps(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


# A stated bbox this many degrees wide covers the world.
_WORLD = 359.0


def _geo_crs(geo: dict[str, Any]) -> CRS:
    """The CRS of the primary column; an absent one is longitude and latitude."""
    # Not _primary_entry: malformed metadata must raise, because it states no default CRS.
    crs = geo.get("columns", {}).get(geo.get("primary_column"), {}).get("crs")
    found = CRS.from_epsg(4326) if crs is None else CRS.from_user_input(crs)
    if not all(axis.unit_conversion_factor > 0 for axis in found.axis_info):
        raise ValueError("the unit of an axis of the CRS has no positive size")
    return found


def _rows_hide_extent(
    parquet: Any, leaves: dict[str, int], group: int, *, circle: bool, stated: list[float] | None
) -> bool:
    """Can the sides of the covering be other than its statistics say, in row group ``group``?

    A row that crosses the antimeridian has xmin > xmax.
    """
    chunks = parquet.metadata.row_group(group)
    sides = {side: chunks.column(leaf).statistics for side, leaf in leaves.items()}
    if any(stats is None or not stats.has_min_max for stats in sides.values()):
        return False  # the box of this group comes from native statistics
    xmin, xmax = sides["xmin"], sides["xmax"]
    if not circle or xmin.min > xmax.max:
        return False  # where all the rows cross, the box of the group shows it
    if math.isinf(xmin.max) or math.isinf(xmax.min):
        # The box of an empty geometry hides the next extreme, which a crossing row can have.
        return stated is None or not 0 <= stated[2] - stated[0] < _WORLD
    return bool(xmin.max > xmax.max or xmax.min < xmin.min)


def _extent_boxes(parquet: Any, geo: dict[str, Any], crs: CRS, found: _Boxes | None) -> list[_Box]:
    """The ``found`` boxes if together they hold every geometry, else none of them."""
    leaves = _covering_leaf_indices(parquet, geo)
    stated = _stated_bbox(geo)
    degrees = crs.is_geographic and in_degrees(crs)
    boxes: list[_Box] = []
    for box, group in zip(*(found or ((), ())), strict=True):
        if box[0] == math.inf and box[2] == -math.inf:
            continue  # only empty geometries, as some writers state them
        if not all(map(math.isfinite, box)):
            return []
        if leaves is not None and _rows_hide_extent(
            parquet, leaves, group, circle=crs.is_geographic, stated=stated
        ):
            return []
        if box[1] > box[3] or (box[0] > box[2] and not degrees):
            return []  # only a longitude in degrees has an antimeridian to cross
        boxes.append(box)
    return boxes


def _stated_bbox(geo: dict[str, Any]) -> list[float] | None:
    """The bbox of the primary column without z, None when it is absent or malformed."""
    bbox = _primary_entry(geo).get("bbox")
    if not isinstance(bbox, list) or len(bbox) not in (BBOX_2D, BBOX_3D):
        return None
    return as_bbox(bbox)


def _stated_extent_defects(
    key: str, parquet: Any, geo: dict[str, Any], found: _Boxes | None, *, subject: str
) -> list[DataDefect]:
    """The ``geo`` bbox is the extent of the row groups, in a CRS that the file states."""
    if _states_unknown_crs(geo):
        return [_unknown_crs(key, subject)]
    try:
        crs, stated = _geo_crs(geo), _stated_bbox(geo)
    except Exception:  # PTL-DAT-005 reports a CRS or a bbox that cannot be read
        return []
    boxes = _extent_boxes(parquet, geo, crs, found)
    if stated is None or not boxes or extent_agrees(stated, boxes, crs):
        return []
    derived = _extent_of(boxes, crs)
    if crs.is_geographic and any(west > east for west, _, east, _ in boxes):
        derived = wrapped_bbox(derived)
    return [
        DataDefect(
            DAT_GEO_BBOX,
            Severity.WARNING,
            f"{subject} geo metadata gives the bbox {format_bbox(stated)}, but the statistics of "
            f"its row groups give {format_bbox(derived)}",
            key,
            expected=derived,
            actual=stated if all(map(math.isfinite, stated)) else None,
            fix_hint="compute the bbox from the geometries in this file and write it to the geo "
            "metadata; a tool that splits or merges files can keep the bbox of the source",
        )
    ]


def _extent_of(boxes: list[_Box], crs: CRS) -> list[float]:
    crosses = crs.is_geographic and any(west > east for west, _, east, _ in boxes)
    return shortest_arc_union(boxes) if crosses else list(bbox_union(boxes))


def _has_entry(parquet: Any, geo: dict[str, Any]) -> bool:
    """Whether the key describes the primary column; without an entry it states no CRS."""
    primary, columns = geo.get("primary_column"), geo.get("columns", {})
    if primary not in parquet.schema_arrow.names:
        return False
    return not isinstance(columns, dict) or primary in columns


def geo_from_parquet(files: AssetFiles) -> Geo | None:
    parquet = files.parquet()
    geo = geo_metadata(parquet)
    if geo is None and _native_geometry(parquet) is None:
        return None
    if isinstance(geo, _MalformedGeo):
        # The GeoParquet checks report the malformed spatial metadata.
        return Geo(bbox=None, epsg=None, crs=None)
    if geo is None or not _describes_primary(parquet, geo):
        # The spec's third accepted form: footprint and CRS from the native column, if any.
        primary = _native_primary(parquet, geo or {})
        if primary or geo is None or not _has_entry(parquet, geo):
            native = _geo_from_native_parquet(parquet, files.row_boxes, primary)
            return native or Geo(bbox=None, epsg=None, crs=None)
    if _states_unknown_crs(geo):
        return Geo(bbox=None, epsg=None, crs=None)
    crs = _geo_crs(geo)
    bbox = _stated_bbox(geo)
    found = files.row_boxes
    if found is NOT_READ:
        found = _covering_bboxes(parquet, geo) or _native_bboxes(parquet, geo)
    boxes = _extent_boxes(parquet, geo, crs, found)
    if boxes and (bbox is None or not extent_agrees(bbox, boxes, crs)):
        bbox = _extent_of(boxes, crs)  # PTL-DAT-026 reports the stated one
    return Geo(bbox=bbox, epsg=crs.to_epsg(), crs=crs, parts=lambda: boxes)


def _geo_from_native_parquet(
    parquet: Any, found: Any = NOT_READ, primary: str | None = None
) -> Geo | None:
    """Footprint and CRS of a native-geo file without a ``geo`` key.

    Bbox from the row-group ``GeospatialStatistics``; an unresolved CRS skips the footprint check.
    """
    primary = primary or _native_geometry(parquet)
    if primary is None:
        return None
    if found is NOT_READ:
        found = _native_bboxes(parquet, {"primary_column": primary})
    if not found or not found[0]:
        return None
    boxes = found[0]
    crs = _resolve_native_crs(parquet, primary)
    if crs is None:
        return None
    return Geo(bbox=_extent_of(boxes, crs), epsg=crs.to_epsg(), crs=crs, parts=lambda: boxes)


def _resolve_native_crs(parquet: Any, primary: str | None) -> CRS | None:
    """The column's CRS as pyproj understands it, None when unresolvable."""
    if primary is None:
        return None
    value = _native_crs(parquet, primary)
    if value is None or not value.strip():
        return CRS.from_epsg(4326)  # absent is OGC:CRS84 by definition
    value = value.strip()
    if value.startswith("projjson:"):
        kv = getattr(parquet.metadata, "metadata", None) or {}
        raw = kv.get(value[len("projjson:") :].encode())
        if raw is None:
            return None
        value = raw.decode() if isinstance(raw, bytes) else str(raw)
    try:
        return CRS.from_user_input(value)
    except Exception:
        return None
