"""The declared columns (``table:columns``) compared with the columns of the Parquet files."""

from __future__ import annotations

import contextlib
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any
from urllib.parse import unquote

import pyarrow as pa

from rashid_core._stac import (
    assets_of,
    column_families,
    is_mirror_asset,
    is_source_asset,
    roles_of,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.geoparquet import _native_geo_columns, geo_metadata
from rashid_core.data.storage import expected_format
from rashid_core.ids import DAT_COLUMN_CLASH, DAT_COLUMN_SCHEMA
from rashid_core.model import Severity, json_pointer

# Columns one finding names before it counts the rest.
_SHOWN = 5

_HINT = "make the metadata agree with the schema of the file"

# The physical types that a publisher can declare in place of a logical one, such as a date.
_PHYSICAL_FAMILIES = {
    "BOOLEAN": "boolean",
    "INT32": "integer",
    "INT64": "integer",
    "FLOAT": "real",
    "DOUBLE": "real",
}


@dataclass(frozen=True)
class _File:
    """The columns of one Parquet file, as its footer gives them."""

    key: str  # of the asset, empty for a partition file
    types: dict[str, str]  # column name to Arrow type
    families: dict[str, frozenset[str]]
    nested: frozenset[str]
    coverings: frozenset[str]
    geometry: frozenset[str] | None  # the primary geometry columns, None if unreadable


def _read(parquet: Any, key: str = "") -> _File:
    geo = geo_metadata(parquet)
    primary = geo.get("primary_column") if isinstance(geo, dict) else None
    physical = {column.path: column.physical_type for column in parquet.schema}
    types = {field.name: _plain_type(field.type) for field in parquet.schema_arrow}
    if geo is None:
        geometry: frozenset[str] | None = frozenset(_native_geo_columns(parquet))
    else:
        geometry = frozenset({primary} & types.keys()) if isinstance(primary, str) else None
    return _File(
        key=key,
        types={name: str(dtype) for name, dtype in types.items()},
        families={name: _families(dtype, physical.get(name)) for name, dtype in types.items()},
        nested=frozenset(name for name, dtype in types.items() if pa.types.is_nested(dtype)),
        coverings=_coverings(geo) if isinstance(geo, dict) else frozenset(),
        geometry=geometry,
    )


def _coverings(geo: dict[str, Any]) -> frozenset[str]:
    """The bbox covering column of each geometry column."""
    columns = geo.get("columns")
    found: set[str] = set()
    for entry in columns.values() if isinstance(columns, dict) else ():
        covering = entry.get("covering") if isinstance(entry, dict) else None
        bbox = covering.get("bbox") if isinstance(covering, dict) else None
        paths = bbox.values() if isinstance(bbox, dict) else ()
        roots = [path[0] for path in paths if isinstance(path, list) and path]
        found.update(root for root in roots if isinstance(root, str))
    return frozenset(found)


def _plain_type(dtype: Any) -> Any:
    """The type of the values of a dictionary, else ``dtype``."""
    return dtype.value_type if pa.types.is_dictionary(dtype) else dtype


def _families(dtype: Any, physical: str | None) -> frozenset[str]:
    """What the column holds, by logical and by physical type; empty when it is not a scalar."""
    found = column_families(str(dtype))
    if pa.types.is_decimal(dtype):
        found = frozenset({"real", "integer"} if dtype.scale <= 0 else {"real"})
    if found and physical in _PHYSICAL_FAMILIES:
        found |= {_PHYSICAL_FAMILIES[physical]}
    return found


@dataclass(frozen=True)
class _Declaration:
    """An object with ``table:columns`` or ``table:primary_geometry``, and where it sits."""

    holder: dict[str, Any]
    subject: str
    key: str
    pointer: str

    @cached_property
    def columns(self) -> dict[str, str]:
        """Each declared name and its type; empty without a list."""
        declared = self.holder.get("table:columns")
        return {
            column["name"]: str(column.get("type", ""))
            for column in (declared if isinstance(declared, list) else [])
            if isinstance(column, dict) and isinstance(column.get("name"), str)
        }

    def declares(self, name: str, file: _File) -> bool:
        """Is ``name`` in the list, or does the list give a field of it, such as ``name.x``?"""
        nested = name in file.nested
        return name in self.columns or (
            nested and any(column.startswith(f"{name}.") for column in self.columns)
        )

    def warn(self, message: str, field: str = "table:columns", *, hint: str = _HINT) -> DataDefect:
        return DataDefect(
            DAT_COLUMN_SCHEMA,
            Severity.WARNING,
            f"{self.subject}: {message}",
            self.key,
            json_pointer=json_pointer(field, prefix=self.pointer),
            fix_hint=hint,
        )


def _shared_declaration(node: Node) -> _Declaration:
    """The fields of the collection, or of the item properties, for assets that have none."""
    if node.kind == "collection":
        return _Declaration(node.data, "the collection", "", "")
    holder = node.data.get("properties")
    holder = holder if isinstance(holder, dict) else {}
    return _Declaration(holder, "the item", "", json_pointer("properties"))


def _has_columns(holder: dict[str, Any]) -> bool:
    return isinstance(holder.get("table:columns"), list)


def _holds_the_data(asset: dict[str, Any]) -> bool:
    """A data asset that is no mirror and no source original, which can have other columns."""
    return "data" in roles_of(asset) and not is_mirror_asset(asset) and not is_source_asset(asset)


class DeclaredColumns:
    """Collects the Parquet data files of one object, then compares them with its declarations."""

    def __init__(self, node: Node, graph: CatalogGraph | None = None) -> None:
        self.node = node
        self.graph = graph
        self._files: dict[str, _File] = {}

    def add(self, key: str, asset: dict[str, Any], files: AssetFiles) -> None:
        """Record the columns of a data asset; a mirror has the fixed columns of its items."""
        if not _holds_the_data(asset):
            return
        with contextlib.suppress(Exception):  # unreadable Parquet: other checks report it
            self._files[key] = _read(files.parquet(), key)

    def defects(self) -> list[DataDefect]:
        shared = _shared_declaration(self.node)
        in_path = self._path_keys()
        # A lost container above can declare a partition key, which is a column only in the path.
        certain = self.node.kind == "collection" or not (
            self.graph and self.graph.has_lost_collection(self.node)
        )
        found: list[DataDefect] = []
        columns: list[_File] = []  # the files that the shared list describes
        geometry: list[_File] = []  # the files that the shared primary geometry describes
        for pointer, key, asset in assets_of(self.node):
            file = self._files.get(key)
            if file is None:
                continue
            own = _Declaration(asset, f"asset '{key}'", key, pointer)
            if _has_columns(asset):
                if certain:
                    found += _absent(own, [file], in_path=in_path)
                    # A column that the shared list documents needs no second entry.
                    found += _left_out(own, [file], in_path=in_path, documented=shared)
                found += _wrong_types(own, [file])
            else:
                columns.append(file)
            if "table:primary_geometry" in asset:
                found += _wrong_geometry(own, [file])
            else:
                geometry.append(file)
        complete = self._all_read() and not self._describes_more()
        if columns and _has_columns(shared.holder):
            if certain:
                found += _left_out(shared, columns, in_path=in_path)
            if complete and certain:
                found += _absent(shared, list(self._files.values()), in_path=in_path)
            if complete:
                found += _wrong_types(shared, columns)
        return found + (_wrong_geometry(shared, geometry) if complete else [])

    def clashes(self) -> list[DataDefect]:
        """The columns that hold text in one table and numbers in another, or differ as much."""
        tables: dict[str, dict[str, str]] = {}
        for pointer, key, asset in assets_of(self.node):
            if (file := self._files.get(key)) is not None:
                tables[key] = file.types
            elif _holds_the_data(asset) and expected_format(str(asset.get("type"))) == "parquet":
                tables[key] = _Declaration(asset, "", key, pointer).columns  # the file is not read
        holders: dict[str, dict[str, list[str]]] = {}
        for key, types in tables.items():
            for name, ctype in types.items():
                if _kinds(ctype):
                    holders.setdefault(name, {}).setdefault(ctype, []).append(key)
        return [
            _clash(name, types, self.node.kind)
            for name, types in holders.items()
            if len(frozenset().union(*map(_kinds, types))) > 1
        ]

    def _path_keys(self) -> set[str]:
        """The partition keys that a file can leave to its path: an item can be one partition."""
        hrefs = [str(asset.get("href", "")) for _pointer, _key, asset in assets_of(self.node)]
        above = self.graph.enclosing_collection_of(self.node) if self.graph else None
        found = _partition_keys(self.node) | (_partition_keys(above) if above else set())
        return found.union(*(_hive_keys(path) for path in (str(self.node.path), *hrefs)))

    def _all_read(self) -> bool:
        """Was every data file on the object read?"""
        described = {key for _pointer, key, asset in assets_of(self.node) if _holds_the_data(asset)}
        return described == self._files.keys()

    def _describes_more(self) -> bool:
        """Can the shared list also describe the files of items or of a partition set?"""
        if self.node.kind != "collection":
            return False
        links = self.node.data.get("links")
        if "partition:glob" in self.node.data:
            return True
        # Items that a crawl did not read can hang below a catalog.
        if self.graph and (self.graph.items_of(self.node) or self.graph.is_incomplete(self.node)):
            return True
        return any(
            isinstance(link, dict) and link.get("rel") in ("item", "items")
            for link in (links if isinstance(links, list) else [])
        )


def partition_columns(node: Node, parquet: Any, name: str) -> list[DataDefect]:
    """A partition set with no data asset: the collection list against its first readable file.

    All partition files share one schema. A partition key can exist only in the path.
    """
    shared = _shared_declaration(node)
    if any(_holds_the_data(asset) for _pointer, _key, asset in assets_of(node)):
        return []
    file = _read(parquet)
    found = _wrong_geometry(shared, [file])
    if _has_columns(node.data):
        in_path = _hive_keys(name) | _partition_keys(node)
        found += _absent(shared, [file], in_path=in_path)
        found += _left_out(shared, [file], in_path=in_path) + _wrong_types(shared, [file])
    return found


def _kinds(ctype: str) -> frozenset[str]:
    """The families of a type, with all numbers in one: a cast between those is seldom needed."""
    return frozenset(
        "number" if family in {"integer", "real"} else family for family in column_families(ctype)
    )


def _clash(name: str, types: dict[str, list[str]], where: str) -> DataDefect:
    """One info for a column name, with the assets of each type."""
    shown = []
    for ctype, keys in types.items():
        more = f", and {len(keys) - _SHOWN} more" if len(keys) > _SHOWN else ""
        shown.append(f"{ctype} in {', '.join(map(repr, keys[:_SHOWN]))}{more}")
    return DataDefect(
        DAT_COLUMN_CLASH,
        Severity.INFO,
        f"column '{name}' has different types in the tables of this {where}: {'; '.join(shown)}."
        " A join or a union on it may need a cast",
        "",
        json_pointer=json_pointer("assets"),
    )


def _partition_keys(node: Node) -> set[str]:
    keys = node.data.get("partition:keys")
    return {
        str(key.get("name") if isinstance(key, dict) else key)
        for key in (keys if isinstance(keys, list) else [])
    }


def _hive_keys(path: str) -> set[str]:
    """The keys of the ``key=value`` folders; a URL can encode the equals sign."""
    folders = map(unquote, path.split("/")[:-1])
    return {folder.split("=", 1)[0] for folder in folders if "=" in folder}


def _absent(
    declared: _Declaration, files: list[_File], *, in_path: Iterable[str] = ()
) -> list[DataDefect]:
    """The declared columns that no file has."""
    present = {name for file in files for name in file.types} | set(in_path)
    nested = {name for file in files for name in file.nested}
    gone = [
        name
        for name in declared.columns
        if name not in present and not any(name.startswith(f"{root}.") for root in nested)
    ]
    if not gone:
        return []
    where = "the file does not have" if len(files) == 1 else "no data file has"
    return [declared.warn(f"table:columns declares {_listed(gone, f'that {where}')}")]


def _left_out(
    declared: _Declaration,
    files: list[_File],
    *,
    documented: _Declaration | None = None,
    in_path: Iterable[str] = (),
) -> list[DataDefect]:
    """The file columns that the list does not have; a bbox covering is optional."""
    lists = [declared, documented] if documented else [declared]
    missing = {
        name: None
        for file in files
        for name in file.types
        if name not in file.coverings
        and name not in in_path
        and not any(entry.declares(name, file) for entry in lists)
    }
    if not missing:
        return []
    holders = {file.key for file in files if missing.keys() & file.types.keys()}
    hint = _HINT
    if len(files) > 1 and len(holders) == 1:
        hint = f"add these columns to the list, or add table:columns to asset '{holders.pop()}'"
    left_out = _listed(list(missing), "of the file")
    return [declared.warn(f"table:columns leaves out {left_out}", hint=hint)]


def _wrong_types(declared: _Declaration, files: list[_File]) -> list[DataDefect]:
    """The declared types of another kind than the file has."""
    wrong = [
        f"{name} ({ctype}, but {types[0]} in the file)"
        for name, ctype in declared.columns.items()
        if (types := _other_types(name, column_families(ctype), files))
    ]
    if not wrong:
        return []
    return [declared.warn(f"table:columns gives a wrong type for {_listed(wrong)}")]


def _wrong_geometry(declared: _Declaration, files: list[_File]) -> list[DataDefect]:
    """A ``table:primary_geometry`` that is the primary geometry column of no file."""
    primary = declared.holder.get("table:primary_geometry")
    if not isinstance(primary, str) or not primary or any(file.geometry is None for file in files):
        return []
    if not files or any(_can_be_primary(primary, file) for file in files):
        return []
    actual = sorted({name for file in files for name in file.geometry or ()})
    what = "the file has no geometry column of that name"
    if actual:
        what = f"the primary geometry column of the file is '{actual[0]}'"
    return [
        declared.warn(
            f"table:primary_geometry is '{primary}', but {what}", "table:primary_geometry"
        )
    ]


def _can_be_primary(name: str, file: _File) -> bool:
    """A plain Parquet file can hold WKB that only the metadata makes a geometry."""
    if file.geometry:
        return name in file.geometry
    return name in file.types and not file.families.get(name)


def _other_types(name: str, family: frozenset[str], files: list[_File]) -> list[str]:
    """The type of ``name`` in each file, if every file contradicts the declared family."""
    holders = [file for file in files if name in file.types]
    agrees = (not (actual := file.families.get(name)) or actual & family for file in holders)
    return [] if not family or any(agrees) else [file.types[name] for file in holders]


def _listed(names: list[str], which: str = "") -> str:
    more = f", and {len(names) - _SHOWN} more" if len(names) > _SHOWN else ""
    noun = "column" if len(names) == 1 else "columns"
    return f"{len(names)} {noun} {which}".rstrip() + f": {', '.join(names[:_SHOWN])}{more}"
