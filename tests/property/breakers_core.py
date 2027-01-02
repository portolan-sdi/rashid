"""Breakers for every check outside the data and live passes, each of a valid tree.

They damage the objects that :func:`aimed_at` names, or those at the first root collection.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, NamedTuple

from rashid_core import ValidationOptions
from rashid_core._jsonschema import SchemaError
from rashid_core._profile import bundled_profile_versions, profile_uri
from tests.conftest import (
    PORTOLAN_URI,
    CollectionBuilder,
    default_asset,
    default_providers,
    mirror_providers,
    mutate_json,
    thumbnail_asset,
)
from tests.property.permitted import (
    LANGUAGE_DIR,
    language_tree,
    partition_fields,
    pmtiles_asset_and_link,
)
from tests.property.registry import (
    Site,
    Target,
    Where,
    at,
    at_last_link,
    breaks,
    last_link,
    root_catalog,
    whole_catalog,
)
from tests.unit.test_remote import DirFetcher

Data = dict[str, Any]

_COG = "image/tiff; application=geotiff; profile=cloud-optimized"
_PMTILES = "application/vnd.pmtiles"
_STYLE = "application/vnd.mapbox.style+json"
_CLASSIFICATION_URI = "https://stac-extensions.github.io/classification/v2.0.0/schema.json"
_PROJECTION_URI = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
_PARTITION_URI = "https://schemas.portolan-sdi.org/incubating/partition/v1.0.0/schema.json"
#: A name no generated id can take: generated ids have no uppercase letter.
_EXTRA = "Zz"


# --- locating and adding objects --------------------------------------------


class Spot(NamedTuple):
    """One object of each group to damage, as paths from the catalog root."""

    collection: Path
    item: Path
    catalog: Path
    #: A catalog or a collection, which both need the guides, a title, and the profile.
    container: Path
    #: An object with a parent, which the root of each language tree lacks.
    nested: Path
    #: A catalog, a collection, or an item.
    anything: Path
    #: A collection or an item, and the key of one asset in it.
    holder: Path
    asset: str
    #: A document and the index of a child link in it, then the same for a child or an item link.
    child: tuple[Path, int]
    below: tuple[Path, int]


#: The pointer token of each asset key that :func:`add_assets` leaves in a collection or an item.
_TOKENS = {"data": "data", "a/b~c": "a~1b~0c"}
_SPOT: ContextVar[Spot | None] = ContextVar("spot", default=None)


def spot(root: Path, number: int) -> Spot:
    """The ``number``-th object of each group in a valid tree, counting in a circle."""
    found: dict[str, list[Path]] = {"Catalog": [], "Collection": [], "Feature": []}
    links: dict[Path, list[Data]] = {}
    for path in sorted(root.rglob("*.json"), key=lambda path: (len(path.parts), path)):
        data = json.loads(path.read_text("utf-8"))
        inside = path.relative_to(root)
        found[data["type"]].append(inside)
        links[inside] = data["links"]
    catalogs, collections, items = found.values()

    def nth(paths: list[Path]) -> Path:
        return paths[number % len(paths)]

    def link(*rels: str) -> tuple[Path, int]:
        """Take the documents in turn first, so a document with few links counts as much."""
        places = {
            path: [index for index, entry in enumerate(entries) if entry["rel"] in rels]
            for path, entries in links.items()
        }
        documents = [path for path, indexes in places.items() if indexes]
        document, turn = nth(documents), number // len(documents)
        return document, places[document][turn % len(places[document])]

    holder = nth([*collections, *items])
    keys = sorted(json.loads((root / holder).read_text("utf-8"))["assets"].keys() & _TOKENS)
    return Spot(
        nth(collections),
        nth(items),
        nth(catalogs),
        nth([*collections, *catalogs]),
        nth([p for p, entries in links.items() if "parent" in {e["rel"] for e in entries}]),
        nth(list(links)),
        holder,
        keys[number % len(keys)],
        link("child"),
        link("child", "item"),
    )


@contextmanager
def aimed_at(target: Spot) -> Iterator[None]:
    """Let each breaker, and the sites it expects, use the objects of ``target``."""
    token = _SPOT.set(target)
    try:
        yield
    finally:
        _SPOT.reset(token)


def add_assets(root: Path) -> None:
    """Give each object with a data asset a second one, whose key a pointer must escape."""

    def mutate(data: Data) -> None:
        if "data" in data.get("assets", {}):
            data["assets"]["a/b~c"] = _asset(href="./more.parquet", title="More data")

    for path in root.rglob("*.json"):
        _edit(path, mutate)


def _first_collection(root: Path) -> Path:
    """The first root collection that holds an item; the strategy guarantees one."""
    for path in sorted(root.glob("*/collection.json")):
        if any(link["rel"] == "item" for link in _load(path)["links"]):
            return path
    raise AssertionError("the base strategy promised a root collection with an item")


def _collection(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.collection if aim else _first_collection(root)


def _items(root: Path) -> list[Path]:
    """Every item of the collection that holds :func:`_item`."""
    paths = sorted(_items_home(root).parent.rglob("*.json"))
    return [path for path in paths if _load(path)["type"] == "Feature"]


def _items_home(root: Path) -> Path:
    """The collection that holds :func:`_item`, maybe with an organizing catalog between them."""
    aim = _SPOT.get()
    if aim is None:
        return _first_collection(root)
    above = (root / up / "collection.json" for up in aim.item.parents)
    return next(path for path in above if path.is_file())


def _item(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.item if aim else _items(root)[0]


def _catalog(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.catalog if aim else root_catalog(root)


def _container(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.container if aim else _first_collection(root)


def _nonroot(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.nested if aim else _first_collection(root)


def _holder(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.holder if aim else _first_collection(root)


def _anything(root: Path) -> Path:
    aim = _SPOT.get()
    return root / aim.anything if aim else _first_collection(root)


def _own_field(data: Data) -> Data:
    """Where an object keeps its common metadata, which is ``properties`` in an item."""
    fields: Data = data["properties"] if data["type"] == "Feature" else data
    return fields


def _extensions(data: Data) -> list[str]:
    extensions: list[str] = data.setdefault("stac_extensions", [])
    return extensions


def _asset_key() -> str:
    aim = _SPOT.get()
    return aim.asset if aim else "data"


def _at_asset(member: str) -> Where:
    """One finding on a member of the asset that :func:`_edit_asset` changes."""

    def where(root: Path) -> list[Site]:
        return at(_holder, f"/assets/{_TOKENS[_asset_key()]}/{member}")(root)

    return where


def _child_link(root: Path) -> tuple[Path, int]:
    """A document with a child link, and the index of that link."""
    aim = _SPOT.get()
    document = root / aim.child[0] if aim else root_catalog(root)
    return document, aim.child[1] if aim else last_link(document, "child")


def _link_below(root: Path) -> tuple[Path, int]:
    """The same for a child or an item link."""
    aim = _SPOT.get()
    return (root / aim.below[0], aim.below[1]) if aim else _child_link(root)


def _at_link(link: Callable[[Path], tuple[Path, int]], member: str) -> Where:
    return lambda root: at(lambda tree: link(tree)[0], f"/links/{link(root)[1]}/{member}")(root)


def _above(root: Path) -> Path:
    """The catalog that :func:`_collection` is below."""
    return next(
        up / "catalog.json"
        for up in _collection(root).parent.parents
        if (up / "catalog.json").is_file()
    )


def _extra(root: Path) -> Path:
    """The file :func:`_add_collection` writes."""
    return _above(root).parent / _EXTRA / "collection.json"


def _nested(root: Path) -> Path:
    return _collection(root).parent / _EXTRA / "collection.json"


def _load(path: Path) -> Data:
    data: Data = json.loads(path.read_text("utf-8"))
    return data


def _edit(path: Path, mutate: Callable[[Data], object]) -> None:
    mutate_json(path, lambda data: (mutate(data), None)[1])


def _edit_collection(mutate: Callable[[Data], object]) -> Callable[[Path], None]:
    """A breaker that applies ``mutate`` to the collection :func:`_collection` names."""

    def breaker(root: Path) -> None:
        _edit(_collection(root), mutate)

    return breaker


def _asset(**fields: Any) -> Data:
    asset = default_asset()
    asset.update(fields)
    return asset


def _edit_container(mutate: Callable[[Data], object]) -> Callable[[Path], None]:
    """A breaker that applies ``mutate`` to the catalog or collection of :func:`_container`."""
    return lambda root: _edit(_container(root), mutate)


def _edit_holder(mutate: Callable[[Data], object]) -> Callable[[Path], None]:
    """A breaker that applies ``mutate`` to the collection or item of :func:`_holder`."""
    return lambda root: _edit(_holder(root), mutate)


def _edit_asset(mutate: Callable[[Data], object]) -> Callable[[Path], None]:
    """A breaker that applies ``mutate`` to one data asset of a collection or an item."""
    return lambda root: _edit(_holder(root), lambda data: mutate(data["assets"][_asset_key()]))


def _edit_link(found: tuple[Path, int], mutate: Callable[[Data], object]) -> None:
    """Edit one link of a document, so a finding on another one is wrong."""
    document, index = found
    _edit(document, lambda data: mutate(data["links"][index]))


def _drop_links(data: Data, rel: str) -> None:
    data["links"] = [link for link in data["links"] if link["rel"] != rel]


def _add_collection(
    root: Path, *, items: int = 0, item_fields: Data | None = None, **overrides: Any
) -> Path:
    """Write one more collection beside :func:`_collection` and link it; returns its file."""
    catalog = _above(root)
    inside = catalog.parent.relative_to(root).parts
    depth = len(inside) - (LANGUAGE_DIR in inside[:1])  # A translation has a root of its own.
    built = CollectionBuilder("extra-layer", depth, "Extra Layer", **overrides)
    for index in range(items):
        built.item(f"extra-{index}", **(item_fields or {}))
    directory = catalog.parent / _EXTRA
    built.write(directory)
    mutate_json(
        catalog,
        lambda data: data["links"].append(
            {
                "rel": "child",
                "href": f"./{_EXTRA}/collection.json",
                "type": "application/json",
                "title": "Extra Layer",
            }
        ),
    )
    return directory / "collection.json"


# --- runner -----------------------------------------------------------------


@breaks("PTL-GEN-000", at(root_catalog))
def _no_root(root: Path) -> None:
    (root / "catalog.json").unlink()


@breaks("PTL-GEN-001", at(_collection))
def _unparseable(root: Path) -> None:
    _collection(root).write_text("{not json", encoding="utf-8")


@breaks("PTL-GEN-002", at(whole_catalog))
def _read_by_url(root: Path) -> Target:
    """test_remote.py: a tree read by following links from a URL is partial."""
    fetcher = DirFetcher(root)
    return Target(
        f"{fetcher.base}catalog.json", ValidationOptions(fetcher=fetcher, live=False, data=False)
    )


# --- structural, extensions, schema -----------------------------------------


def _failing_validator(*_: object) -> list[SchemaError]:
    raise RuntimeError("validator unavailable")


@breaks("PTL-STR-000", at(whole_catalog))
def _structural_unavailable(_root: Path) -> ValidationOptions:
    """test_structural.py: a validator that raises is one warning."""
    return ValidationOptions(structural_validator=_failing_validator)


@breaks("PTL-STR-001", at(_collection, ""))
def _not_stac(root: Path) -> None:
    _edit(_collection(root), lambda data: data.pop("extent"))


@breaks("PTL-EXT-000", at(whole_catalog))
def _extension_schema_unreachable(root: Path) -> ValidationOptions:
    """An unregistered schema the pass may fetch, but only over https, so the
    fetch fails before it reaches the network."""
    uri = "http://example.org/unreachable/v1.0.0/schema.json"
    _edit(_collection(root), lambda data: data["stac_extensions"].append(uri))
    return ValidationOptions(schema_allow_network=True)


@breaks("PTL-EXT-001", at(_collection, "/assets/data/proj:code"))
def _extension_violated(root: Path) -> None:
    """test_extensions.py: Projection v2 requires proj:code to be a string."""

    def mutate(data: Data) -> None:
        data["stac_extensions"].append(_PROJECTION_URI)
        data["assets"]["data"]["proj:code"] = 4326

    _edit(_collection(root), mutate)


@breaks("PTL-EXT-002", at(whole_catalog))
def _extension_unregistered(root: Path) -> None:
    uri = "https://stac-extensions.github.io/eo/v1.1.0/schema.json"
    _edit(_collection(root), lambda data: data["stac_extensions"].append(uri))


@breaks("PTL-SCH-000", at(whole_catalog))
def _schema_unavailable(_root: Path) -> ValidationOptions:
    """test_schema.py: a validator that raises is one warning."""
    return ValidationOptions(schema=True, schema_validator=_failing_validator)


@breaks("PTL-SCH-001", at(_collection, ""))
def _profile_schema_violated(root: Path) -> ValidationOptions:
    _edit(_collection(root), lambda data: data.pop("providers"))
    return ValidationOptions(schema=True)


@breaks("PTL-SCH-002", at(whole_catalog))
def _schema_map_unused(_root: Path) -> ValidationOptions:
    """test_schema.py: a mapping for a URI no object declares is never applied."""
    unused = "https://schemas.portolan-sdi.org/portolan/v99.0.0/schema.json"
    return ValidationOptions(schema=True, schema_map={unused: {}})


# --- files ------------------------------------------------------------------


@breaks("PTL-FIL-001", at(_container))
def _no_agents_file(root: Path) -> None:
    (_container(root).parent / "AGENTS.md").unlink()


@breaks("PTL-FIL-002", at(_container, "/links"))
def _no_agents_link(root: Path) -> None:
    _edit(_container(root), lambda data: _drop_links(data, "agents"))


@breaks("PTL-FIL-003", at(_container, "/links"))
def _no_readme_link(root: Path) -> None:
    _edit(_container(root), lambda data: _drop_links(data, "describedby"))


@breaks("PTL-FIL-004", at(_container))
def _empty_readme(root: Path) -> None:
    (_container(root).parent / "README.md").write_text("", encoding="utf-8")


@breaks("PTL-FIL-005", at(_collection, None, None))
def _readme_without_sections(root: Path) -> None:
    (_collection(root).parent / "README.md").write_text("# Demo\n\nSome words.\n", encoding="utf-8")


@breaks("PTL-FIL-006", at(_container))
def _guide_link_to_an_absent_file(root: Path) -> None:
    with (_container(root).parent / "README.md").open("a", encoding="utf-8") as readme:
        readme.write("\nSee [the guide](./docs/gone.md).\n")


# --- titles -----------------------------------------------------------------


breaks("PTL-TTL-001", at(_container, "/title"))(
    _edit_container(lambda data: data.__setitem__("title", ""))
)
breaks("PTL-TTL-002", at(_container, "/title"))(
    _edit_container(lambda data: data.__setitem__("title", "road_lines"))
)


@breaks("PTL-TTL-004", _at_link(_child_link, "title"))
def _stale_child_title(root: Path) -> None:
    _edit_link(_child_link(root), lambda link: link.update(title=f"{link['title']} of last year"))


@breaks("PTL-TTL-003", _at_link(_link_below, "title"))
def _untitled_child_link(root: Path) -> None:
    _edit_link(_link_below(root), lambda link: link.pop("title"))


# --- links ------------------------------------------------------------------


@breaks("PTL-LNK-001", at(_nonroot, "/links"))
def _no_parent_link(root: Path) -> None:
    _edit(_nonroot(root), lambda data: _drop_links(data, "parent"))


@breaks("PTL-LNK-002", at(lambda root: _link_below(root)[0], "/links"))
def _unreachable(root: Path) -> None:
    document, index = _link_below(root)
    _edit(document, lambda data: data["links"].pop(index))


@breaks("PTL-LNK-003", _at_link(_link_below, "type"))
def _child_link_type(root: Path) -> None:
    _edit_link(_link_below(root), lambda link: link.update(type="text/plain"))


@breaks("PTL-LNK-006", at_last_link(_nonroot, "parent", "href"))
def _unresolved_parent(root: Path) -> None:
    def mutate(data: Data) -> None:
        for link in data["links"]:
            if link["rel"] == "parent":
                link["href"] = "../missing/catalog.json"

    _edit(_nonroot(root), mutate)


def _icon(**fields: Any) -> Callable[[Path], None]:
    link = {"rel": "icon", "href": "./icon.png", "type": "image/png", "title": "Logo", **fields}
    return lambda root: _edit(_anything(root), lambda data: data["links"].insert(0, dict(link)))


breaks("PTL-LNK-007", at(_anything, "/links/0/type"))(_icon(type="image/tiff"))
breaks("PTL-LNK-008", at(_anything, "/links/0"))(_icon(title=""))
breaks("PTL-LNK-009", at(_anything, "/links/0/href"))(_icon(href="https://example.org/icon.png"))


@breaks("PTL-LNK-010", at(root_catalog, "/links/0"))
def _child_into_translation(root: Path) -> None:
    """test_rules_links.py: linking the translation as a child."""
    if not (root / LANGUAGE_DIR).exists():
        language_tree(root)
    _edit(
        root / "catalog.json",
        lambda data: data["links"].insert(
            0,
            {
                "rel": "child",
                "href": f"./{LANGUAGE_DIR}/catalog.json",
                "type": "application/json",
                "title": "Romanian",
            },
        ),
    )


# --- extents ----------------------------------------------------------------


def _at_bbox(root: Path) -> list[Site]:
    is_item = _load(_holder(root))["type"] == "Feature"
    return at(_holder, "/bbox" if is_item else "/extent/spatial/bbox/0")(root)


@breaks("PTL-BBX-001", _at_bbox)
def _upside_down_bbox(root: Path) -> None:
    def mutate(data: Data) -> None:
        box = [4.0, 52.0, 6.0, 50.0]
        if data["type"] == "Feature":
            data["bbox"] = box
        else:
            data["extent"]["spatial"]["bbox"] = [box]

    _edit(_holder(root), mutate)


@breaks("PTL-TMP-001", at(_item, "/properties"))
def _no_datetime(root: Path) -> None:
    _edit(_item(root), lambda data: data["properties"].__setitem__("datetime", None))


@breaks("PTL-TMP-002", at(_item, "/properties/datetime"))
def _bad_datetime(root: Path) -> None:
    _edit(_item(root), lambda data: data["properties"].__setitem__("datetime", "yesterday"))


# --- providers, license, provenance -----------------------------------------


def _providers(*providers: Data) -> Callable[[Path], None]:
    return _edit_collection(lambda data: data.__setitem__("providers", list(providers)))


breaks("PTL-PRV-001", at(_collection, "/providers"))(
    _providers({"name": "A", "roles": ["host"], "url": "https://a.example"})
)
breaks("PTL-PRV-002", at(_collection, "/providers"))(
    _providers(
        {"name": "A", "roles": ["producer", "host"], "url": "https://a.example"},
        {"name": "B", "roles": ["host"], "url": "https://b.example"},
    )
)
breaks("PTL-PRV-003", at(_collection, "/providers"))(
    _providers({"name": "A", "roles": ["producer", "host"]})
)
breaks("PTL-PRV-004", at(_collection, "/providers/0/name"))(
    _providers(
        {"name": "A <https://a.example>", "roles": ["producer", "host"], "url": "https://a.example"}
    )
)

breaks("PTL-LIC-001", at(_collection, "/license"))(
    _edit_collection(lambda data: data.__setitem__("license", ""))
)
breaks("PTL-LIC-002", at(_collection, "/links"))(
    _edit_collection(lambda data: data.__setitem__("license", "other"))
)
breaks("PTL-LIC-003", at(_collection, "/license"))(
    _edit_collection(lambda data: data.__setitem__("license", "proprietary"))
)


def _mirror(via: bool, canonical: bool, updated: bool) -> Callable[[Path], None]:
    """A mirror collection, with each of its provenance fields on or off."""

    def mutate(data: Data) -> None:
        data["providers"] = mirror_providers()
        _drop_links(data, "via")
        _drop_links(data, "canonical")
        data.pop("updated", None)
        if via:
            data["links"].append(
                {"rel": "via", "href": "https://source.example.org", "type": "text/html"}
            )
        if canonical:
            data["links"].append(
                {"rel": "canonical", "href": "https://source.example.org/stac/catalog.json"}
            )
        if updated:
            data["updated"] = "2026-07-01T12:00:00Z"

    return _edit_collection(mutate)


breaks("PTL-PRO-001", at(_collection, "/links"))(_mirror(via=False, canonical=True, updated=True))
breaks("PTL-PRO-002", at(_collection, "/links"))(_mirror(via=True, canonical=False, updated=True))
breaks("PTL-PRO-003", at(_collection, "/updated"))(_mirror(via=True, canonical=True, updated=False))


@breaks("PTL-PRO-004", at(_collection, "/links"))
def _official_with_upstream(root: Path) -> None:
    def mutate(data: Data) -> None:
        data["providers"] = default_providers()
        _drop_links(data, "via")
        _drop_links(data, "canonical")
        data["links"].append({"rel": "via", "href": "https://example.org", "type": "text/html"})

    _edit(_collection(root), mutate)


# --- assets -----------------------------------------------------------------


def _data_asset(**fields: Any) -> Callable[[Path], None]:
    return _edit_asset(lambda asset: asset.update(fields))


breaks("PTL-AST-002", _at_asset("href"))(_data_asset(href="s3://bucket/data.parquet"))
breaks("PTL-AST-012", _at_asset("href"))(_data_asset(href="./data-*.parquet"))
breaks("PTL-AST-015", _at_asset("href"))(_data_asset(href="./gone.csv"))
breaks("PTL-AST-010", _at_asset("title"))(_data_asset(title=""))
breaks("PTL-AST-006", _at_asset("type"))(
    _data_asset(href="./data.tif", type="image/tiff; application=geotiff")
)
breaks("PTL-AST-014", at(_holder, "/assets/notes/type"))(
    _edit_holder(
        lambda data: data["assets"].update(
            {
                "notes": {
                    "href": "./notes.md",
                    "type": "application/json",
                    "roles": ["metadata"],
                    "title": "Notes",
                }
            }
        )
    )
)
breaks("PTL-AST-004", _at_asset("file:checksum"))(
    _data_asset(
        **{"file:checksum": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b8"}
    )
)
breaks("PTL-AST-001", _at_asset("roles"))(_edit_asset(lambda asset: asset.pop("roles")))
breaks("PTL-AST-003", _at_asset("file:size"))(_edit_asset(lambda asset: asset.pop("file:size")))


@breaks("PTL-AST-013", at(_collection, "/assets/again/file:size"))
def _two_sizes_for_one_file(root: Path) -> None:
    _edit_collection(
        lambda data: data["assets"].update(
            again={**data["assets"]["data"], "file:size": data["assets"]["data"]["file:size"] + 1}
        )
    )(root)


@breaks("PTL-AST-007", at(_extra, "/assets"))
def _collection_without_data(root: Path) -> None:
    """An itemless collection with no data asset; items would carry it instead."""
    _add_collection(root, assets={"thumbnail": thumbnail_asset()})


@breaks("PTL-AST-005", at(_catalog, "/assets"))
def _catalog_asset(root: Path) -> None:
    _edit(_catalog(root), lambda data: data.__setitem__("assets", {"x": default_asset()}))


@breaks("PTL-AST-008", at(_item, "/assets"))
def _item_without_data(root: Path) -> None:
    _edit(_item(root), lambda data: data.__setitem__("assets", {"t": thumbnail_asset()}))


breaks("PTL-AST-009", at(_holder, "/assets/map/roles"))(
    _edit_holder(
        lambda data: data["assets"].__setitem__(
            "map", _asset(href="./map.pmtiles", type=_PMTILES, roles=["data"])
        )
    )
)


# --- conformance ------------------------------------------------------------


breaks("PTL-CNF-001", at(_container, "/stac_extensions"))(
    _edit_container(lambda data: data.pop("stac_extensions"))
)
breaks("PTL-CNF-002", at(_collection, "/stac_extensions"))(
    _edit_collection(
        lambda data: data.__setitem__(
            "stac_extensions",
            [
                profile_uri(
                    next(v for v in bundled_profile_versions() if profile_uri(v) != PORTOLAN_URI)
                )
            ],
        )
    )
)


def _at_version(root: Path) -> list[Site]:
    is_item = _load(_anything(root))["type"] == "Feature"
    return at(_anything, "/properties/version" if is_item else "/version")(root)


@breaks("PTL-CNF-003", _at_version)
def _undeclared_version_field(root: Path) -> None:
    _edit(_anything(root), lambda data: _own_field(data).__setitem__("version", "2"))


@breaks("PTL-CNF-004", at(_anything, "/stac_extensions/0"))
def _stale_extension(root: Path) -> ValidationOptions:
    """test_rules_conformance.py: Raster v1.1.0 is behind the registry's v2.0.0.
    The extension pass would fetch the stale schema, so it is off."""
    stale = "https://stac-extensions.github.io/raster/v1.1.0/schema.json"
    _edit(_anything(root), lambda data: _extensions(data).insert(0, stale))
    return ValidationOptions(extensions=False)


@breaks("PTL-CNF-005", at(root_catalog, "/stac_extensions"))
def _newer_profile(root: Path) -> None:
    _edit(
        root / "catalog.json",
        lambda data: data.__setitem__("stac_extensions", [profile_uri("v99.0.0")]),
    )


@breaks("PTL-VER-001", at(_item, "/links/0/href"))
def _version_link_to_a_readme(root: Path) -> None:
    """test_rules_versions.py: a version link must name a STAC object."""
    _edit(
        _item(root),
        lambda data: data["links"].insert(0, {"rel": "successor-version", "href": "../README.md"}),
    )


# --- visualization ----------------------------------------------------------


breaks("PTL-VIZ-001", at(_collection, "/assets"))(
    _edit_collection(lambda data: data["assets"].pop("thumbnail"))
)
breaks("PTL-VIZ-002", at(_collection, "/assets"))(
    _edit_collection(lambda data: data["assets"].__setitem__("preview", _asset(roles=["visual"])))
)
breaks("PTL-VIZ-003", at(_collection, "/links"))(
    _edit_collection(
        lambda data: data["assets"].__setitem__(
            "tiles", _asset(href="./tiles.pmtiles", type=_PMTILES, roles=["visual"])
        )
    )
)


@breaks("PTL-VIZ-005", at(_collection, "/assets/default-style/type"))
def _style_typed_json(root: Path) -> None:
    def mutate(data: Data) -> None:
        pmtiles_asset_and_link(data)
        data["assets"]["default-style"]["type"] = "application/json"

    _edit(_collection(root), mutate)


@breaks("PTL-VIZ-006", at(_collection, "/assets"))
def _two_unmarked_styles(root: Path) -> None:
    def mutate(data: Data) -> None:
        for name in ("a", "b"):
            data["assets"][f"style-{name}"] = _asset(
                href=f"./styles/{name}.json", type=_STYLE, roles=["style"]
            )

    _edit(_collection(root), mutate)


breaks("PTL-VIZ-004", at(_collection, "/assets"))(
    _edit_collection(lambda data: data["assets"]["data"].update({"file:size": 553_395_618}))
)


@breaks("PTL-VIZ-007", at(_extra, "/assets"))
def _mosaic_without_overview(root: Path) -> None:
    """test_rules_viz.py: three COG items tiling the extent, and no overview."""
    path = _add_collection(root, items=3, assets={"thumbnail": thumbnail_asset()})
    for index, item in enumerate(sorted(path.parent.glob("*/*.json"))):
        west, south = 4.0 + index % 2, 50.0 + index // 2 % 2

        def mutate(data: Data, west: float = west, south: float = south) -> None:
            data["bbox"] = [west, south, west + 1.0, south + 1.0]
            data["assets"]["data"].update(href=f"./{data['id']}.tif", type=_COG)

        _edit(item, mutate)


breaks("PTL-VIZ-008", at(_collection, "/assets/overview"))(
    _edit_collection(
        lambda data: data["assets"].__setitem__(
            "overview", _asset(href="./overview.tif", type=_COG, roles=["visual", "overview"])
        )
    )
)


# --- partitions -------------------------------------------------------------


@breaks("PTL-PRT-001", at(_collection, "/stac_extensions", "/partition:keys", "/partition:glob"))
def _partition_scheme_alone(root: Path) -> ValidationOptions:
    _edit(_collection(root), lambda data: data.__setitem__("partition:scheme", "hive"))
    return ValidationOptions(data=False)


@breaks("PTL-PRT-002", at(_collection, "/partition:glob"))
def _relative_partition_glob(root: Path) -> ValidationOptions:
    def mutate(data: Data) -> None:
        data["stac_extensions"].append(_PARTITION_URI)
        data["partition:scheme"] = "directory"
        data["partition:keys"] = [{"name": "province", "type": "string"}]
        data["partition:glob"] = "./province=*/*.parquet"

    _edit(_collection(root), mutate)
    return ValidationOptions(data=False)


@breaks("PTL-PRT-003", at(_collection, "/partition:glob"))
def _shared_partition_glob(root: Path) -> ValidationOptions:
    for path in (_collection(root), _add_collection(root)):
        _edit(path, partition_fields)
        _edit(path, lambda data: data.__setitem__("partition:glob", "s3://b/roads/*.parquet"))
    return ValidationOptions(data=False)


# --- classification ---------------------------------------------------------


def _classified(**overrides: Any) -> Data:
    """test_rules_classification.py: a two-band COG, classes on the first band."""
    band = {
        "nodata": 0,
        "data_type": "uint8",
        "classification:classes": [
            {"value": 0, "name": "no-data", "title": "No data", "nodata": True},
            {"value": 1, "name": "flood", "title": "Flood"},
        ],
    }
    band.update(overrides)
    return _asset(href="./flood.tif", type=_COG, bands=[band, {"name": "confidence"}])


def _classify(asset: Data, extension: bool = True) -> Callable[[Path], None]:
    def mutate(data: Data) -> None:
        _extensions(data).extend([_CLASSIFICATION_URI] if extension else [])
        data["assets"]["data"] = asset

    return _edit_holder(mutate)


breaks("PTL-CLS-001", at(_holder, "/stac_extensions"))(_classify(_classified(), extension=False))
breaks("PTL-CLS-002", at(_holder, "/assets/data/bands/0/classification:classes/0"))(
    _classify(_classified(**{"classification:classes": [{"value": 1, "name": "flood"}]}))
)
breaks("PTL-CLS-003", at(_holder, "/assets/data/bands/0/classification:classes/0/value"))(
    _classify(_classified(nodata=255))
)


@breaks("PTL-CLS-005", at(_holder, "/assets/data/classification:classes"))
def _classes_on_a_multi_band_asset(root: Path) -> None:
    asset = _classified()
    asset["classification:classes"] = asset["bands"][0].pop("classification:classes")
    _classify(asset)(root)


@breaks("PTL-CLS-006", at(_items_home, ""))
def _item_classes_without_item_assets(root: Path) -> None:
    """test_rules_classification.py: classified items, no item_assets template."""

    def mutate(data: Data) -> None:
        data["stac_extensions"] = [*data.get("stac_extensions", []), _CLASSIFICATION_URI]
        data["assets"] = {"data": _classified()}

    for item in _items(root):
        _edit(item, mutate)
    _edit(_items_home(root), lambda data: data["stac_extensions"].append(_CLASSIFICATION_URI))


# --- collections ------------------------------------------------------------


@breaks("PTL-COL-001", at(_extra, "/assets"))
def _lone_item_holds_the_data(root: Path) -> None:
    """test_rules_collections.py: one item wraps the collection's only data file."""
    _add_collection(root, items=1, assets={"thumbnail": thumbnail_asset()})


@breaks("PTL-COL-004", at(_collection, "/assets"))
def _scenes_at_collection_level(root: Path) -> None:
    def mutate(data: Data) -> None:
        data["assets"]["data"].update(href="./scene-a.tif", type=_COG)
        data["assets"]["scene-b"] = _asset(href="./scene-b.tif", type=_COG)

    _edit(_collection(root), mutate)


@breaks("PTL-COL-005", at(_extra, "/links"))
def _scene_files_without_items(root: Path) -> None:
    """test_rules_collections.py: scene files on disk, no items for them."""
    directory = _add_collection(root).parent
    for name in ("pop-1975.tif", "pop-1990.tif"):
        (directory / name).write_bytes(b"II*\x00")


@breaks("PTL-COL-002", at(_nested))
def _nested_collection(root: Path) -> None:
    """test_finding_quality.py: a collection file below another collection."""
    outer = _collection(root).parent
    nested = outer / _EXTRA
    nested.mkdir()
    for name in ("collection.json", "AGENTS.md", "README.md"):
        shutil.copy(outer / name, nested / name)
    _edit(nested / "collection.json", lambda data: data.__setitem__("id", "nested"))


breaks("PTL-COL-003", at(_collection, "/id"))(
    _edit_collection(lambda data: data.__setitem__("id", "Bad Id"))
)


@breaks("PTL-CAT-001", at(_extra))
def _twenty_items(root: Path) -> None:
    _add_collection(root, items=20)


@breaks("PTL-MIR-001", at(_extra, "/assets"))
def _scenes_without_a_mirror(root: Path) -> None:
    """test_rules_item_mirror.py: two COG scene items and no items.parquet."""
    path = _add_collection(root, items=2)
    _edit(path, lambda data: data["assets"].pop("data"))
    for item in sorted(path.parent.glob("*/*.json")):
        _edit(
            item, lambda data: data["assets"]["data"].update(href=f"./{data['id']}.tif", type=_COG)
        )


breaks("PTL-MIR-002", at(_collection, "/assets/items/roles", "/assets/items/type"))(
    _edit_collection(
        lambda data: data["assets"].__setitem__(
            "items", _asset(href="./items.parquet", type="application/json", roles=["metadata"])
        )
    )
)


breaks("PTL-MIR-003", at(_collection, "/assets/quads/roles"))(
    _edit_collection(
        lambda data: data["assets"].__setitem__(
            "quads",
            _asset(
                href="./quads.parquet",
                roles=["data"],
                **{
                    "table:columns": [
                        {"name": "id", "type": "byte_array"},
                        {"name": "stac_version", "type": "byte_array"},
                        {"name": "geometry", "type": "binary"},
                        {"name": "assets", "type": "struct"},
                    ]
                },
            ),
        )
    )
)


# --- projection -------------------------------------------------------------


@breaks("PTL-DAT-028", at(_collection, "/bands/0/statistics"))
def _placeholder_statistics(root: Path) -> None:
    def write(data: Data) -> None:
        data["bands"] = [{"statistics": {"minimum": 1.7976931348623157e308}}]

    mutate_json(_collection(root), write)


@breaks("PTL-DAT-029", at(_collection, "/proj:epsg"))
def _epsg_under_projection_v2(root: Path) -> None:
    def write(data: Data) -> None:
        data["stac_extensions"].append(_PROJECTION_URI)
        data["proj:epsg"] = 4326

    mutate_json(_collection(root), write)
