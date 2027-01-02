"""Classification rules (STAC classification extension, categorical rasters; PORTO-FMT-050).

A legacy ``raster:bands`` list mirroring ``bands`` or the asset is skipped; PTL-DAT-021 reads the lists too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import lru_cache
from typing import Any

from rashid_core import _json, _package
from rashid_core._stac import (
    ABSENT,
    CLASSES_FIELD,
    ClassList,
    asset_class_lists,
    band_count,
    home,
    is_integer,
    is_source_asset,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

# Version-tolerant prefix of the extension's schema URI, as the partition rule
# matches its own. The hint names the current release.
_EXTENSION_PREFIX = "https://stac-extensions.github.io/classification/"
_EXTENSION_URI = f"{_EXTENSION_PREFIX}v2.0.0/schema.json"


_CLASS_SCHEMA = "extensions/stac-extensions.github.io/classification/v2.0.0/schema.json"


@lru_cache(maxsize=1)
def _list_schema() -> dict[str, Any]:
    """The vendored extension's schema for a ``classification:classes`` array."""
    schema = _json.loads(_package.schemas().joinpath(_CLASS_SCHEMA).read_bytes())
    definitions: dict[str, Any] = schema["definitions"]
    listed: dict[str, Any] = dict(definitions["fields"]["properties"][CLASSES_FIELD])
    listed["items"] = definitions["class_object"]
    return listed


# shortcut: reads only the keywords the v2.0.0 class list uses; extend it if a later schema
# adds others. The metadata pass does not load PTL-EXT-001's jsonschema validator.
_JSON_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def _type_error(value: Any, kind: str) -> bool:
    if kind == "integer":
        return not is_integer(value)
    # JSON true is a Python int; only the boolean type admits it.
    return not isinstance(value, _JSON_TYPES[kind]) or (
        isinstance(value, bool) and kind != "boolean"
    )


def _json_key(value: Any, levels: int = 50) -> Any:
    """A hashable key equal for equal JSON values: 1 equals 1.0, but not true.

    A value below the last level is equal to no other, because Python limits the recursion.
    """
    if levels == 0:
        return id(value)
    if isinstance(value, dict):
        return frozenset((key, _json_key(item, levels - 1)) for key, item in value.items())
    if isinstance(value, list):
        return tuple(_json_key(item, levels - 1) for item in value)
    return (type(value) is bool, value)


def class_object_errors(entry: Any) -> Iterator[tuple[str | None, str]]:
    """(field or None for the class, reason) for each way a class breaks the class object."""
    rule = _list_schema()["items"]
    if _type_error(entry, "object"):
        yield None, "is not an object"
        return
    for field in rule["required"]:
        if field not in entry:
            yield None, f"has no {field}"
    for field, limits in rule["properties"].items():
        if field not in entry:
            continue
        value = entry[field]
        if _type_error(value, limits["type"]):
            yield field, f"is not a JSON {limits['type']}"
        elif "pattern" in limits and not re.search(_json.ecma_pattern(limits["pattern"]), value):
            yield field, f"does not match {limits['pattern']}"
        elif "minimum" in limits and value < limits["minimum"]:
            yield field, f"is below the minimum of {limits['minimum']}"
        elif "maximum" in limits and value > limits["maximum"]:
            yield field, f"is above the maximum of {limits['maximum']}"


def _containers(node: Node) -> Iterator[tuple[str, dict[str, Any]]]:
    """(pointer, object) for every place a class list can sit on a node.

    These are the object's own fields, each asset, and each ``item_assets`` template.
    """
    if node.kind == "item" and isinstance(node.data.get("properties"), dict):
        yield "/properties", node.data["properties"]
    else:
        yield "", node.data
    for field in ("assets", "item_assets"):
        assets = node.data.get(field)
        if not isinstance(assets, dict):
            continue
        for key, asset in assets.items():
            if isinstance(asset, dict):
                yield json_pointer(field, key), asset


def class_lists(node: Node) -> list[ClassList]:
    """Every class list on a collection or item."""
    found: list[ClassList] = []
    for pointer, container in _containers(node):
        source = is_source_asset(container)
        found.extend(
            replace(listed, source=source) for listed in asset_class_lists(pointer, container)
        )
    return found


def _declares_extension(node: Node) -> bool:
    extensions = node.data.get("stac_extensions")
    if not isinstance(extensions, list):
        return False
    return any(isinstance(uri, str) and uri.startswith(_EXTENSION_PREFIX) for uri in extensions)


def _field_at(pointer: str, entry: dict[str, Any], field: str) -> str:
    """The pointer to a class field, or to the class when the field is absent."""
    return json_pointer(field, prefix=pointer) if field in entry else pointer


def _title_problem(entry: dict[str, Any]) -> bool:
    """Whether a class lacks the readable title PORTO-FMT-052 requires."""
    title = entry.get("title")
    return not isinstance(title, str) or not title.strip()


class ClassificationExtensionRule(Rule):
    """An object with class lists declares the classification extension (SHOULD).

    The profile's extension registry (``stac/README.md``) lists it for classified rasters.
    """

    id = "PTL-CLS-001"
    default_severity = Severity.WARNING
    description = "an object with classification:classes declares the classification extension"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        lists = class_lists(node)
        if not lists or _declares_extension(node):
            return
        yield self.finding(
            node,
            f"{lists[0].pointer} uses classification:classes without declaring the"
            " classification extension schema in stac_extensions",
            json_pointer=json_pointer("stac_extensions") if "stac_extensions" in node.data else "",
            fix_hint=f"add '{_EXTENSION_URI}' to stac_extensions",
        )


class ClassListRule(Rule):
    """Every class has a title, and a list in core ``bands`` follows the class object.

    The title is PORTO-FMT-052; the extension schema never reaches ``bands``, so it is checked here.
    """

    id = "PTL-CLS-002"
    default_severity = Severity.ERROR
    description = (
        "each classification:classes entry has a title, and a list in core bands"
        " follows the classification extension's class object"
    )
    kinds = ("collection", "item")
    spec_ids = ("PORTO-FMT-052",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for found in class_lists(node):
            if found.band_field == "bands":
                yield from self._check_class_object(node, found)
            # PORTO-FMT-045 exempts a source asset from Portolan's own title.
            for pointer, entry in [] if found.source else found.entries():
                if _title_problem(entry):
                    yield self.finding(
                        node,
                        f"class {pointer} has no title",
                        json_pointer=_field_at(pointer, entry, "title"),
                        fix_hint="set title to the class's human-readable label,"
                        " e.g. 'Permanent water'",
                    )

    def _check_class_object(self, node: Node, found: ClassList) -> Iterator[Finding]:
        if _type_error(found.classes, "array") or len(found.classes) < _list_schema()["minItems"]:
            yield self.finding(
                node,
                f"{found.pointer} is not a non-empty array of class objects",
                json_pointer=found.pointer,
                fix_hint="list one object per class, each with a value and a name",
            )
            return
        seen: set[Any] = set()
        for index, entry in enumerate(found.classes):
            pointer = json_pointer(index, prefix=found.pointer)
            # The schema's uniqueItems compares whole classes as JSON values.
            text = _json_key(entry)
            if text in seen:
                yield self.finding(
                    node,
                    f"class {pointer} repeats an earlier class",
                    json_pointer=pointer,
                    fix_hint="remove the repeated class",
                )
                continue
            seen.add(text)
            for field, reason in class_object_errors(entry):
                if field == "title" and not found.source:
                    continue  # the title check below reports it
                yield self.finding(
                    node,
                    f"class {pointer}{'' if field is None else ' ' + field} {reason}",
                    json_pointer=pointer if field is None else json_pointer(field, prefix=pointer),
                    fix_hint="correct the class as the classification extension's class"
                    " object defines it",
                    actual=entry if field is None else entry[field],
                )


def _same_number(nodata: Any, value: int) -> bool:
    # A nodata of "nan", "inf" or "-inf" names no integer, so no class value
    # can carry it.
    if isinstance(nodata, bool) or not isinstance(nodata, int | float):
        return False
    return nodata == value


_CLASSIFIED_RASTERS = (
    "https://github.com/portolan-sdi/portolan-spec/blob/main/specs/portolan/formats.md"
    "#classified-rasters"
)


def _nodata_hint(advice: str, value: float) -> str:
    """``advice``, then the shape the spec requires: nodata beside the list, and on its class."""
    return (
        f"{advice}. Expected shape when the nodata is {value}, which a band can also inherit:"
        f' {{"nodata": {value}, "{CLASSES_FIELD}":'
        f' [{{"value": {value}, "name": "no-data", "title": "No data", "nodata": true}}]}}.'
        f" See {_CLASSIFIED_RASTERS}"
    )


def _mismatch_hint(nodata: Any, value: int) -> str:
    """The repair for a nodata class whose value differs; only an integer nodata can have a class."""
    drop = "drop the class's nodata flag"
    if nodata is None:
        return _nodata_hint(f'set "nodata": {value} in place of null, or {drop}', value)
    if not is_integer(nodata):
        return (
            f"{drop}: a class value is an integer, so no class has this nodata."
            f" See {_CLASSIFIED_RASTERS}"
        )
    return _nodata_hint(f"make the nodata class's value equal the band's nodata, or {drop}", nodata)


class NodataClassRule(Rule):
    """A class is marked ``nodata`` if and only if its value is the band's nodata.

    A list that PTL-CLS-005 calls misplaced is skipped: the nodata beside it is the wrong one.
    """

    id = "PTL-CLS-003"
    default_severity = Severity.ERROR
    description = "a class is marked nodata if and only if its value is its band's nodata"
    kinds = ("collection", "item")
    spec_ids = ("PORTO-FMT-057",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for found, misplaced in _placements(node):
            if misplaced is not None:
                continue
            for pointer, entry in found.entries():
                value = entry.get("value")
                if not is_integer(value):
                    continue
                if entry.get("nodata") is not True:
                    if _same_number(found.nodata, value):
                        yield self.finding(
                            node,
                            f"class {pointer} has value {value}, its band's nodata, but is not"
                            " marked nodata",
                            json_pointer=_field_at(pointer, entry, "nodata"),
                            fix_hint=_nodata_hint("set nodata to true on the class", value),
                            expected=True,
                        )
                    continue
                if found.nodata is ABSENT:
                    holder = found.pointer.rpartition("/")[0]
                    yield self.finding(
                        node,
                        f"class {pointer} is marked nodata, but {holder} declares no nodata value",
                        json_pointer=json_pointer("nodata", prefix=pointer),
                        fix_hint=_nodata_hint(
                            f'set "nodata": {value} on {holder}, or drop the class\'s nodata flag',
                            value,
                        ),
                        expected=value,
                    )
                elif not _same_number(found.nodata, value):
                    yield self.finding(
                        node,
                        f"class {pointer} is marked nodata with value {value}, but its band's"
                        f" nodata is {found.nodata!r}",
                        json_pointer=json_pointer("value", prefix=pointer),
                        fix_hint=_mismatch_hint(found.nodata, value),
                        expected=found.nodata,
                        actual=value,
                    )


def _misplaced(asset: dict[str, Any], found: ClassList) -> str | None:
    """Where a class list on an asset belongs, or None when it is already there.

    A legacy ``raster:bands`` list passes when the asset or ``bands`` place has classes too.
    """
    multi = band_count(asset) > 1
    if multi and found.band_index is None:
        return "the band it describes in bands"
    if found.band_field == ("bands" if multi else None):
        return None
    if found.band_field == "raster:bands" and home(asset, found.band_index or 0) is not None:
        return None
    return f"bands/{found.band_index}" if multi else "the asset"


_DATA_ASSET = "the data asset"


def _placement_hint(advice: str, found: ClassList) -> str:
    """``advice``, then the expected shape, with a nodata class only when the list marks one."""
    values = (e.get("value") for _, e in found.entries() if e.get("nodata") is True)
    marked = next((value for value in values if is_integer(value)), None)
    if marked is not None:
        return _nodata_hint(advice, marked)
    return (
        f'{advice}. Expected shape: {{"{CLASSES_FIELD}":'
        ' [{"value": 1, "name": "water", "title": "Water"}]}.'
        f" See {_CLASSIFIED_RASTERS}"
    )


def _placements(node: Node) -> Iterator[tuple[ClassList, str | None]]:
    """Each class list, and where it belongs when it is misplaced (PORTO-FMT-050).

    PORTO-FMT-045: format rules skip upstream source files.
    """
    for pointer, container in _containers(node):
        is_asset = container is not node.data and container is not node.data.get("properties")
        if is_asset and is_source_asset(container):
            continue
        for found in asset_class_lists(pointer, container):
            yield found, _misplaced(container, found) if is_asset else _DATA_ASSET


class BandPlacementRule(Rule):
    """A class list sits on a single-band data asset, or on its band in ``bands``.

    It is read against its holder's ``nodata`` and ``data_type``; on the object it fits no file.
    """

    id = "PTL-CLS-005"
    default_severity = Severity.ERROR
    description = (
        "a classification:classes list sits on a single-band data asset, or on its band"
        " in the STAC 1.1 bands array of a multi-band one"
    )
    kinds = ("collection", "item")
    spec_ids = ("PORTO-FMT-050",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for found, target in _placements(node):
            if target is None:
                continue
            band = ", or onto its bands entry if it has more bands" if target == _DATA_ASSET else ""
            advice = f"move the list onto {target}{band}, next to its nodata"
            yield self.finding(
                node,
                f"{found.pointer} is not on {target}",
                json_pointer=found.pointer,
                fix_hint=_placement_hint(advice, found),
            )


def _same_place(template: ClassList, found: ClassList) -> bool:
    return template.band_field != "raster:bands" and template.band_index == found.band_index


class ItemAssetClassesRule(Rule):
    """A collection of scene items has its items' class lists in ``item_assets`` (PORTO-FMT-051).

    That lets a client build a legend without opening an item; misplaced lists are PTL-CLS-005's.
    """

    id = "PTL-CLS-006"
    default_severity = Severity.WARNING
    description = "a collection has its items' class lists in the same place in item_assets"
    kinds = ("collection",)
    spec_ids = ("PORTO-FMT-051",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        templates = node.data.get("item_assets")
        templates = templates if isinstance(templates, dict) else None
        reported: set[tuple[str, int | None]] = set()
        for item in graph.items_of(node):
            assets = item.data.get("assets")
            if not isinstance(assets, dict):
                continue
            for key, asset in assets.items():
                # PORTO-FMT-045: format rules skip upstream source files.
                if not isinstance(asset, dict) or is_source_asset(asset):
                    continue
                for found in asset_class_lists("", asset):
                    place = (key, found.band_index)
                    # A legacy list that passes placement has its home list beside it.
                    if (
                        found.band_field == "raster:bands"
                        or place in reported
                        or _misplaced(asset, found) is not None
                    ):
                        continue
                    if not self._in_template(key, found, templates):
                        reported.add(place)
                        yield self._missing(node, item, key, found, templates)

    @staticmethod
    def _in_template(key: str, found: ClassList, templates: dict[str, Any] | None) -> bool:
        template = templates.get(key) if templates is not None else None
        if not isinstance(template, dict):
            return False
        return any(_same_place(listed, found) for listed in asset_class_lists("", template))

    def _missing(
        self,
        node: Node,
        item: Node,
        key: str,
        found: ClassList,
        templates: dict[str, Any] | None,
    ) -> Finding:
        place = f"asset '{key}'"
        target = ""
        if found.band_index is not None:
            place = f"band {found.band_index} of {place}"
            target = f"bands/{found.band_index}/"
        if templates is not None and isinstance(templates.get(key), dict):
            pointer = json_pointer("item_assets", key)
        elif templates is not None:
            pointer = json_pointer("item_assets")
        else:
            pointer = ""
        return self.finding(
            node,
            f"items such as {item.path.as_posix()} have classes on {place},"
            f" but item_assets/{key} does not",
            json_pointer=pointer,
            fix_hint=f"copy the class list into item_assets/{key}/{target}{CLASSES_FIELD}",
        )
