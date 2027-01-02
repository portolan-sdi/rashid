"""STAC document fields, asset roles, and hrefs."""

from __future__ import annotations

import os.path
import re
from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any, Literal, TypeGuard
from urllib.parse import quote

from rashid_core._href import (
    href_host,
    is_absolute_href,
    is_iri_reference,
    local_path,
    object_location,
    shown_url,
    shown_value,
    split_href,
    wire_url,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import json_pointer

# Rels that make the tree navigable; every one has type requirements and
# must be relative and resolvable.
STRUCTURAL_RELS = ("root", "parent", "child", "item", "collection")


def indexed_links_of(node: Node) -> Iterator[tuple[int, dict[str, Any]]]:
    """The node's valid link objects with their original array positions."""
    raw = node.data.get("links")
    for index, link in enumerate(raw if isinstance(raw, list) else []):
        if isinstance(link, dict):
            yield index, link


def links_of(node: Node) -> list[dict[str, Any]]:
    """The node's links array, tolerating a missing or malformed field."""
    return [link for _index, link in indexed_links_of(node)]


_MARKDOWN = "text/markdown"


def case_variant(graph: CatalogGraph, path: PurePosixPath) -> str | None:
    """A file beside ``path`` whose name differs from it in letter case only (PORTO-CORE-005)."""
    wanted = path.name.casefold()
    listing = graph.dir_listing.get(path.parent, set())
    return min((n for n in listing if n != path.name and n.casefold() == wanted), default=None)


def missing_file_hint(path: PurePosixPath, variant: str | None) -> str:
    """How to supply a file that rashid did not find: rename its case variant, or create it."""
    if variant is not None:
        return f"rename '{path.with_name(variant)}' to '{path}'"
    return f"create {path}, or make sure that rashid can read it"


@dataclass(frozen=True)
class SidecarLinkGap:
    """One reason a link to a sidecar Markdown file does not conform, as finding fields.

    ``json_pointer`` names the ``links`` array when no link has the relation, else the bad field.
    """

    message: str
    json_pointer: str
    fix_hint: str
    expected: str | None = None
    actual: object = None


def _sidecar_gaps(
    graph: CatalogGraph, node: Node, index: int, link: dict[str, Any], target: str
) -> list[SidecarLinkGap]:
    """Everything wrong with one candidate link, empty when it conforms."""
    rel = link.get("rel")
    gaps: list[SidecarLinkGap] = []
    if link.get("type") != _MARKDOWN:
        gaps.append(
            SidecarLinkGap(
                f"rel:{rel!r} link has type {link.get('type')!r}, expected 'text/markdown'",
                json_pointer("links", index, "type"),
                f"set the rel:{rel!r} link type to 'text/markdown'",
                _MARKDOWN,
                link.get("type"),
            )
        )
    href = link.get("href")
    if not isinstance(href, str) or not href or is_absolute_href(href):
        gaps.append(
            SidecarLinkGap(
                f"rel:{rel!r} link href must be a relative path, got {shown_value(href)!r}",
                json_pointer("links", index, "href"),
                f'set the href to "./{target}"',
                f"./{target}",
                shown_value(href),
            )
        )
        return gaps
    expected = node.path.parent / target
    problem, hint = None, ""
    if graph.local_path(node, href) != expected:
        problem = f"does not resolve to the sibling {target}"
        hint = f'set the href to "./{target}" and make sure that file exists next to this object'
    elif not graph.file_exists(expected) and expected not in graph.unread:
        problem = f"names {expected}, which rashid did not find"
        hint = missing_file_hint(expected, case_variant(graph, expected))
    if problem is not None:
        gaps.append(
            SidecarLinkGap(
                f"rel:{rel!r} link href {shown_url(href)!r} {problem}",
                json_pointer("links", index, "href"),
                hint,
                f"./{target}",
                shown_url(href),
            )
        )
    return gaps


def _points_at_sibling(node: Node, graph: CatalogGraph, link: dict[str, Any], target: str) -> bool:
    """True when the link's href names the sibling ``target``, broken or not."""
    href = link.get("href")
    if not isinstance(href, str) or not href or is_absolute_href(href):
        return False
    return graph.local_path(node, href) == node.path.parent / target


def sidecar_link_gaps(
    graph: CatalogGraph, node: Node, *, rel: str, target: str
) -> tuple[SidecarLinkGap, ...]:
    """Why the node's ``rel`` link to sibling ``target`` does not conform (PTL-FIL-002, PTL-FIL-003).

    One relative ``text/markdown`` link to the existing sibling passes; else the closest is blamed.
    """
    matches = [(index, link) for index, link in indexed_links_of(node) if link.get("rel") == rel]
    if not matches:
        return (
            SidecarLinkGap(
                f"missing rel:{rel!r} link to {target}",
                json_pointer("links"),
                f'add {{"rel": "{rel}", "href": "./{target}", "type": "text/markdown"}}',
            ),
        )
    candidates: list[tuple[tuple[bool, bool, int], list[SidecarLinkGap]]] = []
    for index, link in matches:
        gaps = _sidecar_gaps(graph, node, index, link, target)
        if not gaps:
            return ()
        rank = (
            not _points_at_sibling(node, graph, link, target),
            link.get("type") != _MARKDOWN,
            index,
        )
        candidates.append((rank, gaps))
    return tuple(min(candidates, key=lambda candidate: candidate[0])[1])


def roles_of(asset: dict[str, Any]) -> list[str]:
    """The asset's roles, tolerating a missing or malformed field."""
    raw = asset.get("roles")
    if not isinstance(raw, list):
        return []
    return [role for role in raw if isinstance(role, str)]


def is_source_asset(asset: dict[str, Any]) -> bool:
    """Only the source role exempts upstream bytes from format requirements."""
    return "source" in roles_of(asset)


def assets_of(node: Node) -> list[tuple[str, str, dict[str, Any]]]:
    """(pointer_prefix, asset_key, asset) triples in declaration order."""
    assets = node.data.get("assets")
    if not isinstance(assets, dict):
        return []
    return [
        (json_pointer("assets", key), key, asset)
        for key, asset in assets.items()
        if isinstance(asset, dict)
    ]


def _is_https_url(href: object) -> bool:
    """A well-formed https URL with a host and a valid port."""
    if not isinstance(href, str) or not is_iri_reference(href):
        return False
    parsed = split_href(href)
    if parsed is None or parsed.scheme.lower() != "https" or not parsed.hostname:
        return False
    try:
        _ = parsed.port
    except ValueError:
        return False
    return True


def _https_alternates(asset: dict[str, Any]) -> Iterator[str]:
    """Every https URL in the asset's ``alternate`` field, in declaration order."""
    alternates = asset.get("alternate")
    for alt in alternates.values() if isinstance(alternates, dict) else ():
        if isinstance(alt, dict) and _is_https_url(alt.get("href")):
            yield str(alt["href"])


def https_alternate(asset: dict[str, Any]) -> str | None:
    """The first https URL in the asset's ``alternate`` field (PORTO-CORE-087)."""
    return next(_https_alternates(asset), None)


def read_target(asset: dict[str, Any]) -> str | None:
    """The href a client reads the asset through, or None.

    A relative or https href as declared; another scheme's https alternate (PORTO-CORE-087).
    """
    href = asset.get("href")
    if not isinstance(href, str) or not href:
        return None
    parsed = split_href(href)
    if parsed is not None and parsed.scheme.lower() in ("", "https"):
        return href
    return https_alternate(asset)


# RFC 3339, section 5.6. Its note lets a space stand for the T.
_DATE_TIME = re.compile(
    r"(?P<minute>[0-9]{4}-[0-9]{2}-[0-9]{2}[Tt ](?:[01][0-9]|2[0-3]):[0-9]{2}):(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]+))?(?P<offset>[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def parse_rfc3339(value: object) -> datetime | None:
    """Parse an RFC 3339 date-time; None when invalid or offset-less.

    A leap second gives the last microsecond before it ends, because a datetime has no second 60.
    """
    match = _DATE_TIME.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        return None
    second, fraction = match["second"], (match["fraction"] or "")[:6].ljust(6, "0")
    leaps = second == "60"
    if leaps:
        second, fraction = "59", "999999"
    offset = match["offset"] if match["offset"] not in "Zz" else "+00:00"
    try:
        parsed = datetime.fromisoformat(f"{match['minute'].upper()}:{second}.{fraction}{offset}")
        return None if leaps and not _ends_a_month(parsed) else parsed
    except (ValueError, OverflowError):
        return None


def _ends_a_month(moment: datetime) -> bool:
    """Whether a time is in the last minute of a month in UTC, where leap seconds occur."""
    utc = moment.astimezone(UTC)
    last_day = monthrange(utc.year, utc.month)[1]
    return (utc.day, utc.hour, utc.minute) == (last_day, 23, 59)


def asset_refers_to_self(node: Node, href: str, graph: CatalogGraph | None = None) -> bool:
    """Compare an asset href with the containing object's known locations."""
    if not href or split_href(href) is None:
        return False
    if os.path.normcase(os.path.normpath(href)) == os.path.normcase(str(node.abs_path)):
        return True
    # Path.as_uri() imports the network stack on Python 3.14.
    path = node.abs_path.as_posix()
    local = "file://" + ("" if path.startswith("/") else "/") + quote(path, safe="/:")
    if not is_absolute_href(href):
        if graph is not None and graph.base_url is not None:
            location = wire_url(graph.base_url, str(graph.href_path(node)))
            return object_location(href, base=location) == object_location(location)
        # File identity follows the reader's decoded, suffix-free local href.
        return local_path(quote(str(node.path.parent), safe="/"), href) == str(node.path)
    locations = [local]
    locations.extend(
        link["href"]
        for link in links_of(node)
        if link.get("rel") == "self"
        and isinstance(link.get("href"), str)
        and is_absolute_href(link["href"])
    )
    if graph is not None:
        locations.extend(wire_url(base, str(graph.href_path(node))) for base in graph.known_bases())
    return any(
        (known := object_location(location)) is not None
        and object_location(href, base=location) == known
        for location in locations
    )


def _serving_host(href: str) -> str:
    """The host key without user information; a scheme-relative href is read as https."""
    return href_host(f"https:{href}" if href.startswith("//") else href).rpartition("@")[2]


def is_on_another_host(asset: dict[str, Any], graph: CatalogGraph) -> bool:
    """Whether no host that serves the asset is known to be the catalog's.

    An href that names no host, such as a relative one, is the publisher's own file.
    """
    hrefs = (asset.get("href"), *_https_alternates(asset))
    hosts = {_serving_host(href) for href in hrefs if isinstance(href, str)}
    if not hosts or "" in hosts:
        return False
    return hosts.isdisjoint(_serving_host(base) for base in graph.known_bases())


# Column names that identify geometry. ``shape`` is the Esri default and
# ``wkb_*`` (for example ``wkb_geometry``) the GDAL/OGR default.
_GEOMETRY_COLUMN_NAMES = frozenset({"geometry", "geom", "geography", "geog", "shape"})
_GEOMETRY_COLUMN_PREFIX = "wkb_"

# Column types that store raw bytes. GeoParquet writes WKB geometry to a
# Parquet binary column, and publishers often declare that physical type.
_BYTE_COLUMN_TYPES = frozenset({"byte_array", "bytes", "blob", "wkb"})

# Text, number, boolean, and date or time types, as Arrow, SQL engines, and dataframes spell them.
# None can hold geometry, so a name such as ``geography`` on one is only a label.
_TEXT_TYPES = (
    "string utf8 large_string large_str large_utf8 string_view utf8_view str text varchar char character"
    " nvarchar nchar bpchar varchar2 tinytext mediumtext longtext uuid"
    " esrifieldtypestring esrifieldtypeguid esrifieldtypeglobalid"
)
_INTEGER_TYPES = (
    "int integer tinyint smallint mediumint bigint hugeint long short"
    " utinyint usmallint uinteger ubigint uhugeint"
    " int8 int16 int32 int64 uint8 uint16 uint32 uint64 int2 int4 integer64"
    " i1 i2 i4 i8 u1 u2 u4 u8"
    " esrifieldtypeinteger esrifieldtypesmallinteger esrifieldtypebiginteger esrifieldtypeoid"
)
_REAL_TYPES = (
    "float double real half_float halffloat float16 float32 float64 float4 float8 f2 f4 f8"
    " esrifieldtypedouble esrifieldtypesingle"
)
# A decimal with no fraction is an integer, and Parquet uses int96 only for timestamps.
_DECIMAL_TYPES = "number numeric decimal decimal32 decimal64 decimal128 decimal256 bignumeric"
_NUMBER_TYPES = f"{_INTEGER_TYPES} {_REAL_TYPES} {_DECIMAL_TYPES} int96"
_TIME_TYPES = (
    "date date32 date64 time timetz time32 time64 timestamp timestamptz datetime datetime64"
    " timestamp_s timestamp_ms timestamp_ns esrifieldtypedate"
    " duration interval month_day_nano_interval timedelta64"
)
_SCALAR_COLUMN_TYPES = frozenset(
    {
        *_TEXT_TYPES.split(),
        *_NUMBER_TYPES.split(),
        *_TIME_TYPES.split(),
        "boolean",
        "bool",
        "enum",
        "character varying",
        "char varying",
        "double precision",
        "time with time zone",
        "time without time zone",
        "timestamp with time zone",
        "timestamp without time zone",
    }
)
# A length, the unit of a time, or a pandas backend: ``timestamp[us, tz=UTC]``, ``string[pyarrow]``.
# Other brackets stay: ``double[2]`` and ``date[]`` are arrays, and an array is not a scalar.
_TYPE_PARAMETERS = re.compile(
    r"\([^()]*\)|\[(?:python|pyarrow\w*)\]"
    r"|\b(date|time|datetime|timestamp|duration|timedelta)(32|64)? ?\[(?! ?\d* ?\])[^\[\]]*\]"
)
_DICTIONARY_PREFIX = "dictionary<values="
_COLUMN_FAMILIES = {
    "text": {*_TEXT_TYPES.split(), "character varying", "char varying"},
    "integer": {*_INTEGER_TYPES.split(), *_DECIMAL_TYPES.split()},
    "real": {*_REAL_TYPES.split(), *_DECIMAL_TYPES.split(), "double precision"},
    "boolean": {"boolean", "bool"},
    "time": {
        *_TIME_TYPES.split(),
        "int96",
        "time with time zone",
        "time without time zone",
        "timestamp with time zone",
        "timestamp without time zone",
    },
}
# The labels of an enum are free text, at any depth: ``struct(kind enum('geometry', 'other'))``.
_QUOTED_LABEL = re.compile(r"""("[^"]*")|'[^']*'""")


def _column_field(column: dict[str, Any], key: str) -> str:
    return str(column.get(key, "")).strip().casefold()


def _is_scalar_type(ctype: str) -> bool:
    """Whether the whole type is one scalar: ``string`` is, ``linestring`` and ``double[]`` are not.

    An Arrow dictionary is its value type: ``dictionary<values=string, indices=int32, ordered=0>``.
    """
    return _plain_type(ctype) in _SCALAR_COLUMN_TYPES


def _plain_type(ctype: str) -> str:
    """The bare name of a type: no length, unit, time zone, sign, or dictionary."""
    ctype = " ".join(ctype.split())
    if ctype.startswith(_DICTIONARY_PREFIX):
        ctype = ctype.removeprefix(_DICTIONARY_PREFIX).rpartition("indices=")[0].rstrip(", ")
    return " ".join(_TYPE_PARAMETERS.sub(r"\1\2", ctype).split()).removesuffix(" unsigned")


def column_families(ctype: str) -> frozenset[str]:
    """What a declared type can hold: text, integer, real, boolean, time; empty if unknown."""
    plain = _plain_type(ctype.casefold())
    return frozenset(family for family, names in _COLUMN_FAMILIES.items() if plain in names)


def names_a_geometry_column(columns: list[dict[str, Any]]) -> bool:
    """Whether a column is positively a geometry column, by its type or its name.

    A name counts unless the declared type is a scalar, which cannot hold geometry.
    """
    for column in columns:
        ctype = _QUOTED_LABEL.sub(r"\1", _column_field(column, "type"))
        if "geometry" in ctype or "geography" in ctype:
            return True
        name = _column_field(column, "name")
        named = name in _GEOMETRY_COLUMN_NAMES or name.startswith(_GEOMETRY_COLUMN_PREFIX)
        if named and not _is_scalar_type(ctype):
            return True
    return False


def binary_columns(columns: list[dict[str, Any]]) -> list[str]:
    """Names of the columns whose declared type stores bytes, so may hold WKB."""
    found: list[str] = []
    for column in columns:
        ctype = _column_field(column, "type").split("(", 1)[0].strip()
        if "binary" in ctype or ctype in _BYTE_COLUMN_TYPES:
            found.append(str(column.get("name", "")))
    return found


def column_geometry(columns: list[dict[str, Any]]) -> bool | None:
    """What a declared column list says about geometry: True, False if excluded, else None.

    None when only a binary column could hold WKB, which only the file's ``geo`` metadata settles.
    """
    if names_a_geometry_column(columns):
        return True
    return None if binary_columns(columns) else False


def declared_columns(
    node: Node, asset: dict[str, Any] | None = None, collection: Node | None = None
) -> list[dict[str, Any]] | None:
    """The ``table:columns`` entries of every declaration, or None when none declares a list."""
    declared: list[dict[str, Any]] = []
    found = False
    for holder in table_declarations(node, asset, collection):
        columns = holder.get("table:columns")
        if isinstance(columns, list):
            found = True
            declared += [column for column in columns if isinstance(column, dict)]
    return declared if found else None


def declares_geometry(
    node: Node, asset: dict[str, Any] | None = None, collection: Node | None = None
) -> bool | None:
    """Read table geometry evidence from the node, its properties, and its assets (not ``source``).

    Positive evidence beats a negative column list; None means the metadata cannot decide.
    """
    for holder in table_declarations(node, asset, collection):
        primary = holder.get("table:primary_geometry")
        if isinstance(primary, str) and primary:
            return True
    columns = declared_columns(node, asset, collection)
    return None if columns is None else column_geometry(columns)


def table_declarations(
    node: Node, asset: dict[str, Any] | None = None, collection: Node | None = None
) -> Iterator[dict[str, Any]]:
    """Table metadata holders: the asset and its object, or all non-source assets when none given.

    Geometry treats an empty column list as negative evidence; column docs need a nonempty one.
    """
    holders: list[dict[str, Any]] = [node.data]
    properties = node.data.get("properties")
    if isinstance(properties, dict):
        holders.append(properties)
    if asset is None:
        holders += [
            value for _pointer, _key, value in assets_of(node) if not is_source_asset(value)
        ]
    else:
        holders.append(asset)
    if collection is not None and collection is not node:
        holders.append(collection.data)
    yield from holders


def has_table_columns(node: Node, asset: dict[str, Any]) -> bool:
    """A nonempty column declaration at object, properties, or asset level."""
    return any(
        isinstance(columns := holder.get("table:columns"), list) and bool(columns)
        for holder in table_declarations(node, asset)
    )


MIRROR_ROLE = "collection-mirror"
MIRROR_FILENAME = "items.parquet"

# The column names a stac-geoparquet row always has. ``assets`` is the
# decisive one. An ordinary spatial table has no column of STAC asset objects.
STAC_ITEM_COLUMNS = frozenset({"id", "geometry", "assets"})
# Column names that belong to a STAC table and to nothing else.
STAC_ONLY_COLUMNS = frozenset({"stac_version", "collection", "links"})
# The two names that no ordinary table has a reason to carry. One of them is
# the weakest column evidence that a table holds STAC rows.
STAC_ITEM_MARKER_COLUMNS = frozenset({"assets", "stac_version"})

ColumnScope = Literal["asset", "object"]


def column_names(columns: list[dict[str, Any]]) -> set[str]:
    """The declared column names, lowercased and trimmed."""
    return {_column_field(column, "name") for column in columns}


def is_stac_item_schema(columns: list[dict[str, Any]]) -> bool:
    """Whether a column list is the stac-geoparquet item schema.

    It names all of :data:`STAC_ITEM_COLUMNS` and one of :data:`STAC_ONLY_COLUMNS`.
    """
    names = column_names(columns)
    return names >= STAC_ITEM_COLUMNS and bool(STAC_ONLY_COLUMNS & names)


def marks_stac_items(columns: list[dict[str, Any]]) -> bool:
    """Whether a column list carries ``assets`` or ``stac_version``.

    Weaker than :func:`is_stac_item_schema`, so useful only beside another signal.
    """
    return bool(STAC_ITEM_MARKER_COLUMNS & column_names(columns))


def stac_item_columns(node: Node, asset: dict[str, Any]) -> tuple[ColumnScope, bool] | None:
    """``(scope, full item schema?)`` for the asset's column list, or None without STAC rows.

    An asset-local list wins: an object-level list covers every Parquet asset and names no file.
    """
    own = asset.get("table:columns")
    if isinstance(own, list) and own:
        entries = [column for column in own if isinstance(column, dict)]
        return _item_column_verdict(entries, "asset")
    inherited = declared_columns(node, asset)
    return None if not inherited else _item_column_verdict(inherited, "object")


def _item_column_verdict(
    columns: list[dict[str, Any]], scope: ColumnScope
) -> tuple[ColumnScope, bool] | None:
    if is_stac_item_schema(columns):
        return (scope, True)
    return (scope, False) if marks_stac_items(columns) else None


def mirror_assets(node: Node) -> list[tuple[str, str, dict[str, object]]]:
    """The node's item-mirror assets, found by role or by filename, never by key.

    A wrong role still means a mirror, so PTL-MIR-002 reports it; stac-geoparquet names no key.
    """
    return [entry for entry in assets_of(node) if is_mirror_asset(entry[2])]


def is_mirror_asset(asset: dict[str, object]) -> bool:
    """Whether one asset is an item mirror rather than collection data.

    The data pass routes a mirror through ``PORTO-FMT-042`` on top of ``PORTO-FMT-043``.
    """
    href = asset.get("href")
    return MIRROR_ROLE in roles_of(asset) or (
        isinstance(href, str) and href.rsplit("/", 1)[-1] == MIRROR_FILENAME
    )


# Version-tolerant prefix of the partition extension's schema URI, matching
# how the web-map-links declaration is checked in the viz rules.
PARTITION_EXTENSION_PREFIX = "https://schemas.portolan-sdi.org/incubating/partition/"


def is_partitioned(node: Node) -> bool:
    return any(key.startswith("partition:") for key in node.data) or bool(declared_extensions(node))


def declared_extensions(node: Node) -> list[tuple[int, str]]:
    """``(index, uri)`` of each partition extension URI in ``stac_extensions``."""
    extensions = node.data.get("stac_extensions")
    if not isinstance(extensions, list):
        return []
    return [
        (index, uri)
        for index, uri in enumerate(extensions)
        if isinstance(uri, str) and uri.startswith(PARTITION_EXTENSION_PREFIX)
    ]


def providers_of(node: Node) -> list[dict[str, Any]]:
    raw = node.data.get("providers")
    if not isinstance(raw, list):
        return []
    return [p for p in raw if isinstance(p, dict)]


def bboxes_of(node: Node) -> list[tuple[str, Any]]:
    """All bbox arrays on a node, with a JSON pointer for each."""
    found: list[tuple[str, Any]] = []
    if node.kind == "item":
        if "bbox" in node.data:
            found.append((json_pointer("bbox"), node.data["bbox"]))
        return found
    extent = node.data.get("extent")
    if isinstance(extent, dict):
        spatial = extent.get("spatial")
        if isinstance(spatial, dict):
            boxes = spatial.get("bbox")
            if isinstance(boxes, list):
                for index, box in enumerate(boxes):
                    found.append((json_pointer("extent", "spatial", "bbox", index), box))
    return found


def has_datetime(fields: dict[str, Any]) -> bool:
    """Whether ``fields`` include a datetime or both ends of an interval."""
    return fields.get("datetime") is not None or (
        fields.get("start_datetime") is not None and fields.get("end_datetime") is not None
    )


CLASSES_FIELD = "classification:classes"
# An exporter starts a minimum at DBL_MAX and a maximum at -DBL_MAX. It writes them, or values
# close to them, when it reads no data. No real coordinate or pixel value is this large.
SENTINEL_MAGNITUDE = 1.7e308

BAND_FIELDS = ("bands", "raster:bands")
ABSENT = object()


@dataclass(frozen=True)
class ClassList:
    """One ``classification:classes`` array and the band facts that bind it.

    ``nodata`` inherits the asset's (STAC 1.1) or is ``ABSENT``; band locators are None off-band.
    """

    pointer: str
    classes: Any
    nodata: Any
    band_field: str | None = None
    band_index: int | None = None
    # On a source asset, which PORTO-FMT-045 exempts from Portolan's own
    # class requirements; the extension's class object still applies.
    source: bool = False

    def entries(self) -> Iterator[tuple[str, dict[str, Any]]]:
        """(pointer, class object) for each class that is an object."""
        if not isinstance(self.classes, list):
            return
        for index, entry in enumerate(self.classes):
            if isinstance(entry, dict):
                yield json_pointer(index, prefix=self.pointer), entry


def asset_class_lists(pointer: str, asset: dict[str, Any]) -> list[ClassList]:
    """Every class list on one asset: its own, and each band's.

    A legacy ``raster:bands`` list is skipped where it mirrors ``bands`` or a one-band asset.
    """
    nodata = asset.get("nodata", ABSENT)
    found: list[ClassList] = []
    if CLASSES_FIELD in asset:
        found.append(
            ClassList(json_pointer(CLASSES_FIELD, prefix=pointer), asset[CLASSES_FIELD], nodata)
        )
    for field in BAND_FIELDS:
        bands = asset.get(field)
        if not isinstance(bands, list):
            continue
        for index, band in enumerate(bands):
            if not isinstance(band, dict) or CLASSES_FIELD not in band:
                continue
            if field == "raster:bands" and _mirrors(asset, index, band):
                continue
            found.append(
                ClassList(
                    json_pointer(field, index, CLASSES_FIELD, prefix=pointer),
                    band[CLASSES_FIELD],
                    band.get("nodata", nodata),
                    field,
                    index,
                )
            )
    return found


def home(asset: dict[str, Any], index: int) -> dict[str, Any] | None:
    """The ``bands`` entry, or the single-band asset, with classes for legacy band ``index``."""
    if _has_classes(asset, index):
        band: dict[str, Any] = asset["bands"][index]
        return band
    if index == 0 and band_count(asset) == 1 and CLASSES_FIELD in asset:
        return asset
    return None


def _mirrors(asset: dict[str, Any], index: int, legacy: dict[str, Any]) -> bool:
    """Whether a legacy ``raster:bands`` entry repeats the class list and nodata of its home."""
    current_home = home(asset, index)
    if current_home is None or current_home.get(CLASSES_FIELD) != legacy[CLASSES_FIELD]:
        return False
    inherited = asset.get("nodata", ABSENT)
    return bool(current_home.get("nodata", inherited) == legacy.get("nodata", inherited))


def is_integer(value: Any) -> TypeGuard[int]:
    """A JSON integer as draft-07 reads it: 1 or 1.0, but neither true nor 1.5."""
    # JSON true is a Python int; the schema's integer type excludes it.
    if isinstance(value, float):
        return value.is_integer()
    return isinstance(value, int) and not isinstance(value, bool)


def _has_classes(asset: dict[str, Any], index: int | None) -> bool:
    """Whether the asset (index None) or its band ``index`` in ``bands`` has classes."""
    if index is None:
        return CLASSES_FIELD in asset
    bands = asset.get("bands")
    if not isinstance(bands, list) or index >= len(bands):
        return False
    band = bands[index]
    return isinstance(band, dict) and CLASSES_FIELD in band


def band_count(asset: dict[str, Any]) -> int:
    """How many bands the asset declares; one when it lists none."""
    for field in BAND_FIELDS:
        bands = asset.get(field)
        if isinstance(bands, list):
            return len(bands)
    return 1
