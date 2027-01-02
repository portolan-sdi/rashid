"""The stac-geoparquet column layout of an item mirror, read from the Parquet schema alone.

Layout: https://github.com/radiantearth/stac-geoparquet-spec/blob/main/stac-geoparquet-spec.md.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import pyarrow.types as pt

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats._footer import UnsafeFooterError
from rashid_core.ids import MIR_LAYOUT
from rashid_core.model import Severity

_BBOX_FIELDS = ("xmin", "ymin", "xmax", "ymax")
_SHOWN = 3
_SHOWN_LENGTH = 80


def check_mirror_layout(
    node: Node, key: str, files: AssetFiles, graph: CatalogGraph | None
) -> list[DataDefect]:
    """One warning that lists each column that the mirror lacks or stores as another type."""
    if node.kind != "collection":
        return []
    try:
        schema = files.parquet().schema_arrow
    except UnsafeFooterError:
        raise  # the file opens, so no other check reports it
    except Exception:  # unreadable Parquet: format/checksum checks own it
        return []
    items = graph.items_of(node) if graph is not None else []
    types = {field.name: _storage(field.type) for field in schema}
    faults = [
        f"it has no '{name}' column"
        for name in _COLUMN_FAULTS
        if name not in types and _expected(name, items)
    ]
    for name, fault_of in (_COLUMN_FAULTS | _DATETIME_FAULTS).items():
        if name not in types or (items and not _expected(name, items)):
            continue  # a writer gives a column without values any type
        if not pt.is_null(types[name]):
            fault = fault_of(types[name])
        else:  # a null column holds no more than an absent one
            fault = "has no values" if _expected(name, items) else None
        if fault is not None:
            faults.append(f"'{name}' {fault}")
    if not faults:
        return []
    message = f"mirror asset '{key}' does not have the stac-geoparquet column layout: " + "; ".join(
        faults
    )
    return [DataDefect(MIR_LAYOUT, Severity.WARNING, message, key)]


def _expected(name: str, items: list[Node]) -> bool:
    """Whether the mirror must fill the column; writers omit one that is empty in every item."""
    if not items:  # stac_extensions is the one field that a STAC item can leave out
        return name in _COLUMN_FAULTS and name != "stac_extensions"
    if name in _DATETIME_FAULTS:
        properties = (item.data.get("properties") for item in items)
        return any(isinstance(held, dict) and held.get(name) for held in properties)
    return any(item.data.get(name) for item in items)


def _storage(kind: Any) -> Any:
    """The type below an extension type or a dictionary."""
    while True:
        if hasattr(kind, "storage_type"):
            kind = kind.storage_type
        elif pt.is_dictionary(kind):
            kind = kind.value_type
        else:
            return kind


def _is_text(kind: Any) -> bool:
    return pt.is_string(kind) or pt.is_large_string(kind) or pt.is_string_view(kind)


def _is_list(kind: Any) -> bool:
    return (
        pt.is_list(kind)
        or pt.is_large_list(kind)
        or pt.is_fixed_size_list(kind)
        or pt.is_list_view(kind)
        or pt.is_large_list_view(kind)
    )


def _name(kind: Any) -> str:
    """The type without its fields, which can fill a page: ``struct``, ``list``, ``string``."""
    return str(kind).partition("<")[0]


def _field_types(kind: Any) -> dict[str, Any]:
    return {field.name: _storage(field.type) for field in kind}


def _is_number(kind: Any) -> bool:
    return pt.is_floating(kind) or pt.is_integer(kind)


def _holds_numbers(kind: Any, names: Iterable[str]) -> bool:
    fields = _field_types(kind)
    return all(name in fields and _is_number(fields[name]) for name in names)


def _without_text(kind: Any, *names: str) -> list[str]:
    """The names that are not text fields of the struct."""
    fields = _field_types(kind)
    return [name for name in names if name not in fields or not _is_text(fields[name])]


def _id_fault(kind: Any) -> str | None:
    return None if _is_text(kind) else f"has type {_name(kind)}, not a string"


def _extensions_fault(kind: Any) -> str | None:
    if _is_list(kind):
        element = _storage(kind.value_type)
        if _is_text(element) or pt.is_null(element):
            return None
        return f"is a list of {_name(element)}, not a list of strings"
    return f"has type {_name(kind)}, not a list of strings"


def _geometry_fault(kind: Any) -> str | None:
    if pt.is_binary(kind) or pt.is_large_binary(kind) or pt.is_binary_view(kind):
        return None
    return None if _is_geoarrow(kind) else f"has type {_name(kind)}, not WKB or GeoArrow geometry"


def _is_geoarrow(kind: Any) -> bool:
    """A point as numbers in a struct or a list, or lists of such points at any depth."""
    while _is_list(kind):
        kind = _storage(kind.value_type)
        if _is_number(kind):
            return True
    return pt.is_struct(kind) and _holds_numbers(kind, ("x", "y"))


def _bbox_fault(kind: Any) -> str | None:
    """Integers pass: stac-geoparquet writes them when every item bbox has whole numbers."""
    wanted = f"a struct of the numbers {', '.join(_BBOX_FIELDS)}"
    if not pt.is_struct(kind):
        return f"has type {_name(kind)}, not {wanted}"
    return None if _holds_numbers(kind, _BBOX_FIELDS) else f"is not {wanted}"


def _links_fault(kind: Any) -> str | None:
    if not _is_list(kind):
        return f"has type {_name(kind)}, not a list of link structs"
    element = _storage(kind.value_type)
    if pt.is_null(element):
        return None
    if not pt.is_struct(element):
        return f"is a list of {_name(element)}, not a list of link structs"
    missing = _without_text(element, "href", "rel")
    return f"has links without a string {' and '.join(missing)}" if missing else None


def _assets_fault(kind: Any) -> str | None:
    if not pt.is_struct(kind):
        return f"has type {_name(kind)}, not a struct with one struct for each asset"
    wrong = [
        name
        for name, asset in _field_types(kind).items()
        if not pt.is_null(asset) and (not pt.is_struct(asset) or _without_text(asset, "href"))
    ]
    if not wrong:
        return None
    shown = ", ".join([*map(_excerpt, wrong[:_SHOWN]), *(["…"] if len(wrong) > _SHOWN else [])])
    return f"has {len(wrong)} entries that are not asset structs with a string href: {shown}"


def _excerpt(name: str) -> str:
    """The start of a name from the file, on one line: it can hold any text of any length."""
    shown = "".join(char if char.isprintable() else " " for char in name[:_SHOWN_LENGTH])
    return shown if len(name) <= _SHOWN_LENGTH else f"{shown}…"


def _datetime_fault(kind: Any) -> str | None:
    return None if pt.is_timestamp(kind) else f"has type {_name(kind)}, not a timestamp"


_COLUMN_FAULTS: dict[str, Callable[[Any], str | None]] = {
    "stac_extensions": _extensions_fault,
    "id": _id_fault,
    "geometry": _geometry_fault,
    "bbox": _bbox_fault,
    "links": _links_fault,
    "assets": _assets_fault,
}
#: A mirror can lack these columns; PTL-DAT-016 reports an absent ``datetime``.
_DATETIME_FAULTS: dict[str, Callable[[Any], str | None]] = dict.fromkeys(
    ("datetime", "start_datetime", "end_datetime"), _datetime_fault
)
