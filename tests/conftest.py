"""Shared fixtures: a programmatic builder for valid Portolan catalogs.

Builder defaults are conformant; each test mutates one aspect and asserts the exact findings.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import pytest
from hypothesis import HealthCheck, is_hypothesis_test, settings

from rashid_core import _store, _trace
from rashid_core._profile import newest_profile_version, profile_uri
from rashid_core.report import Report

# The local HTTPS server that the obstore tests read from.
pytest_plugins = ["tests._https"]

# Hypothesis profiles for tests/property: a validation takes tens of ms, so no deadline;
# CI derandomizes so a red build reproduces from the same examples.
settings.register_profile("default", max_examples=20, deadline=None)
settings.register_profile("ci", parent=settings.get_profile("default"), derandomize=True)
# The nightly run looks for new examples. derandomize is explicit, because Hypothesis turns it on
# when it detects CI, and a failure prints the blob and seed that replay it.
_NIGHTLY_SCALE = 10
settings.register_profile(
    "nightly",
    parent=settings.get_profile("default"),
    max_examples=20 * _NIGHTLY_SCALE,
    derandomize=False,
    print_blob=True,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


def scale_own_examples(tests: Iterable[Any], scale: int) -> None:
    """Multiply the example count of each Hypothesis test that sets its own, which hides the profile's.

    Hypothesis has no public way to change a decorated test, so this writes its private attribute.
    """
    for test in tests:
        own = test._hypothesis_internal_use_settings
        if own is not settings.default:
            test._hypothesis_internal_use_settings = settings(
                own, max_examples=own.max_examples * scale
            )


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if settings.get_current_profile_name() == "nightly":
        tests = {getattr(item, "obj", None) for item in items}  # parametrized items share one
        scale_own_examples((t for t in tests if is_hypothesis_test(t)), _NIGHTLY_SCALE)


@pytest.fixture(autouse=True)
def _trace_isolation() -> Iterator[None]:
    """Each test starts with zero counters, no spans, and no installed log handlers.

    Counters are process-wide, so a count assertion would otherwise see earlier tests' work.
    """
    _trace.enable(None)
    _trace.reset()
    _trace._warned.clear()
    yield
    _trace.enable(None)
    _trace.configure_logging(None)
    _trace.reset()


PORTOLAN_URI = profile_uri(newest_profile_version())


_LOOPBACK = ("localhost", "127.0.0.1", "::1")
_DEAD_PROXY = "http://127.0.0.1:9"


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest) -> Iterator[None]:
    """Keep a test off the network unless it is marked ``network``.

    Python lookups raise; obstore and GDAL resolve in native code, so they get a dead proxy.
    """
    _store.reset()
    with pytest.MonkeyPatch.context() as patch:
        if request.node.get_closest_marker("network") is None:
            resolve = socket.getaddrinfo

            def loopback_only(host: Any, *args: Any, **kwargs: Any) -> Any:
                name = host.decode() if isinstance(host, bytes) else host
                if name is not None and name not in _LOOPBACK:
                    raise OSError(f"test reached the network: {name}; mark it network")
                return resolve(host, *args, **kwargs)

            patch.setattr(socket, "getaddrinfo", loopback_only)
            for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY"):
                patch.setenv(name, _DEAD_PROXY)
            for name in ("NO_PROXY", "no_proxy"):
                patch.setenv(name, ",".join(_LOOPBACK))
        yield
    _store.reset()


LANGUAGE_URI = "https://stac-extensions.github.io/language/v1.0.0/schema.json"
# multihash: varint(0x12 sha2-256) + varint(0x20) + sha256(b"")
VALID_MULTIHASH = "1220e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"

_AGENTS_MD = "# Agents\n\nAccess data via relative hrefs in collection.json.\n"
_README_MD = "# Demo\n\nDescription, license: CC-BY-4.0, provenance: produced in-house.\n"


def default_providers() -> list[dict[str, Any]]:
    return [
        {
            "name": "Demo Org",
            "roles": ["producer", "host"],
            "url": "https://example.org/contact",
        }
    ]


def mirror_providers() -> list[dict[str, Any]]:
    return [
        {"name": "Source Org", "roles": ["producer"], "url": "https://source.example.org"},
        {"name": "Mirror Org", "roles": ["host"], "url": "https://mirror.example.org"},
    ]


def table_columns(columns: list[dict[str, Any]]) -> dict[str, Any]:
    """A ``table:columns`` field to splat into a builder; a dict literal would type as its title."""
    return {"table:columns": columns}


def default_asset() -> dict[str, Any]:
    return {
        "href": "./data.parquet",
        "title": "Data",
        "description": "The collection's data file.",
        "type": "application/vnd.apache.parquet",
        "roles": ["data"],
        "file:size": 1234,
        "file:checksum": VALID_MULTIHASH,
    }


def thumbnail_asset() -> dict[str, Any]:
    return {
        "href": "./thumbnail.png",
        "title": "Thumbnail",
        "description": "A preview image of the data.",
        "type": "image/png",
        "roles": ["thumbnail"],
        "file:size": 2048,
        "file:checksum": VALID_MULTIHASH,
    }


def keep_data_out_of_git(root: Path) -> None:
    """Make ``root`` a git repository that ignores data files, as the catalog template does."""
    for name in ("objects", "refs"):
        (root / ".git" / name).mkdir(parents=True, exist_ok=True)
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    patterns = "*.parquet\n*.pmtiles\n*.tif\n*.tiff\n*.zarr/\n*.png\n*.xml\n"
    (root / ".gitignore").write_text(patterns, encoding="utf-8")


class ItemBuilder:
    def __init__(self, item_id: str, depth: int, collection_id: str, **overrides: Any):
        self.item_id = item_id
        self.depth = depth
        self.collection_id = collection_id
        self.overrides = overrides

    def build(self) -> dict[str, Any]:
        to_root = "../" * self.depth + "catalog.json"
        data: dict[str, Any] = {
            "type": "Feature",
            "stac_version": "1.1.0",
            "id": self.item_id,
            "collection": self.collection_id,
            "geometry": {"type": "Point", "coordinates": [5.0, 51.0]},
            "bbox": [4.0, 50.0, 6.0, 52.0],
            "properties": {"datetime": "2024-01-01T00:00:00Z"},
            "links": [
                {"rel": "root", "href": to_root, "type": "application/json"},
                {"rel": "parent", "href": "../collection.json", "type": "application/json"},
                {"rel": "collection", "href": "../collection.json", "type": "application/json"},
            ],
            "assets": {"data": default_asset()},
        }
        data.update(self.overrides)
        return data


class CollectionBuilder:
    def __init__(self, collection_id: str, depth: int, title: str, **overrides: Any):
        self.collection_id = collection_id
        self.depth = depth  # directories between this collection dir and the root
        self.title = title
        self.overrides = overrides
        self.items: list[ItemBuilder] = []

    def item(self, item_id: str, **overrides: Any) -> ItemBuilder:
        item = ItemBuilder(item_id, self.depth + 2, self.collection_id, **overrides)
        self.items.append(item)
        return item

    def build(self) -> dict[str, Any]:
        to_root = "../" * (self.depth + 1) + "catalog.json"
        links: list[dict[str, Any]] = [
            {"rel": "root", "href": to_root, "type": "application/json"},
            {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
            {"rel": "agents", "href": "./AGENTS.md", "type": "text/markdown"},
            {"rel": "describedby", "href": "./README.md", "type": "text/markdown"},
        ]
        links.extend(
            {
                "rel": "item",
                "href": f"./{item.item_id}/{item.item_id}.json",
                "type": "application/geo+json",
                "title": f"Item {item.item_id}",
            }
            for item in self.items
        )
        data: dict[str, Any] = {
            "type": "Collection",
            "stac_version": "1.1.0",
            "id": self.collection_id,
            "title": self.title,
            "description": f"A demo collection named {self.title}.",
            "license": "CC-BY-4.0",
            "stac_extensions": [PORTOLAN_URI],
            "extent": {
                "spatial": {"bbox": [[4.0, 50.0, 6.0, 52.0]]},
                "temporal": {"interval": [["2024-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]]},
            },
            "providers": default_providers(),
            "links": links,
            "assets": {"data": default_asset(), "thumbnail": thumbnail_asset()},
        }
        data.update(self.overrides)
        return data

    def write(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "collection.json").write_text(
            json.dumps(self.build(), indent=2), encoding="utf-8"
        )
        (directory / "AGENTS.md").write_text(_AGENTS_MD, encoding="utf-8")
        (directory / "README.md").write_text(_README_MD, encoding="utf-8")
        for item in self.items:
            item_dir = directory / item.item_id
            item_dir.mkdir(exist_ok=True)
            (item_dir / f"{item.item_id}.json").write_text(
                json.dumps(item.build(), indent=2), encoding="utf-8"
            )


class CatalogBuilder:
    """Builds a valid Portolan catalog tree; also used for sub-catalogs."""

    def __init__(
        self,
        root: Path,
        catalog_id: str = "root",
        title: str = "Demo Catalog",
        depth: int = 0,
        self_base: str | None = None,
        **overrides: Any,
    ):
        self.root = root
        self.in_git = depth == 0  # the builder writes no data files
        self.self_base = self_base  # the URL prefix that an absolute self link names
        self.catalog_id = catalog_id
        self.title = title
        self.depth = depth
        self.overrides = overrides
        self.collections: list[CollectionBuilder] = []
        self.subcatalogs: list[CatalogBuilder] = []

    def collection(
        self, collection_id: str, title: str | None = None, **overrides: Any
    ) -> CollectionBuilder:
        built = CollectionBuilder(
            collection_id, self.depth, title or f"Collection {collection_id}", **overrides
        )
        self.collections.append(built)
        return built

    def subcatalog(
        self, catalog_id: str, title: str | None = None, **overrides: Any
    ) -> CatalogBuilder:
        built = CatalogBuilder(
            self.root / catalog_id,
            catalog_id,
            title or f"Catalog {catalog_id}",
            depth=self.depth + 1,
            **overrides,
        )
        self.subcatalogs.append(built)
        return built

    def build(self) -> dict[str, Any]:
        to_root = "../" * self.depth + "catalog.json" if self.depth else "./catalog.json"
        links: list[dict[str, Any]] = [
            {"rel": "root", "href": to_root, "type": "application/json"},
            {"rel": "agents", "href": "./AGENTS.md", "type": "text/markdown"},
            {"rel": "describedby", "href": "./README.md", "type": "text/markdown"},
        ]
        if self.depth:
            links.insert(
                1, {"rel": "parent", "href": "../catalog.json", "type": "application/json"}
            )
        links.extend(
            {
                "rel": "child",
                "href": f"./{collection.collection_id}/collection.json",
                "type": "application/json",
                "title": collection.title,
            }
            for collection in self.collections
        )
        links.extend(
            {
                "rel": "child",
                "href": f"./{subcatalog.catalog_id}/catalog.json",
                "type": "application/json",
                "title": subcatalog.title,
            }
            for subcatalog in self.subcatalogs
        )
        if self.self_base is not None:
            href = f"{self.self_base.removesuffix('/')}/catalog.json"
            links.append({"rel": "self", "href": href, "type": "application/json"})
        data: dict[str, Any] = {
            "type": "Catalog",
            "stac_version": "1.1.0",
            "id": self.catalog_id,
            "title": self.title,
            "description": f"A demo catalog named {self.title}.",
            "stac_extensions": [PORTOLAN_URI],
            "links": links,
        }
        data.update(self.overrides)
        return data

    def write(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "catalog.json").write_text(
            json.dumps(self.build(), indent=2), encoding="utf-8"
        )
        if self.in_git:
            keep_data_out_of_git(self.root)
        (self.root / "AGENTS.md").write_text(_AGENTS_MD, encoding="utf-8")
        (self.root / "README.md").write_text(_README_MD, encoding="utf-8")
        for collection in self.collections:
            collection.write(self.root / collection.collection_id)
        for subcatalog in self.subcatalogs:
            subcatalog.write()
        return self.root


@pytest.fixture
def catalog(tmp_path: Path) -> CatalogBuilder:
    return CatalogBuilder(tmp_path / "catalog")


def write_language_trees(
    catalog: CatalogBuilder,
    tag: str = "ro",
    collection_id: str = "roads",
) -> Path:
    """Build a catalog with one alternate-language tree under ``ro/`` and return the root.

    core.md, Alternate-Language Trees: ``alternate`` links join the trees, never ``child`` links.
    """
    catalog.collection(collection_id)
    root = catalog.write()

    translation = CatalogBuilder(
        root / tag, catalog.catalog_id, f"{catalog.title} [{tag}]", **catalog.overrides
    )
    translation.collection(collection_id)
    translation.write()

    def link_source(data: dict[str, Any]) -> None:
        data["stac_extensions"] = [*data["stac_extensions"], LANGUAGE_URI]
        data["language"] = {"code": "en", "name": "English"}
        data["languages"] = [{"code": tag, "name": tag}]
        data["links"].append(
            {
                "rel": "alternate",
                "href": f"./{tag}/catalog.json",
                "type": "application/json",
                "hreflang": tag,
                "title": tag,
            }
        )

    def link_translation(data: dict[str, Any]) -> None:
        data["stac_extensions"] = [*data["stac_extensions"], LANGUAGE_URI]
        data["language"] = {"code": tag, "name": tag}
        data["languages"] = [{"code": "en", "name": "English"}]
        data["links"].append(
            {
                "rel": "alternate",
                "href": "../catalog.json",
                "type": "application/json",
                "hreflang": "en",
                "title": "English",
            }
        )

    mutate_json(root / "catalog.json", link_source)
    mutate_json(root / tag / "catalog.json", link_translation)
    return root


def write_organizing_catalog_layout(
    catalog: CatalogBuilder, collection_href: str = "../../collection.json"
) -> Path:
    """Build a catalog-under-collection tree (core.md, Core Structure) and return the root.

    ``collection_href`` is the item's rel:'collection' href verbatim, relative to the item file.
    """
    collection = catalog.collection("roads")
    item = collection.item("roads-2024")
    root = catalog.write()

    year_dir = root / "roads" / "2024"
    year_dir.mkdir(parents=True, exist_ok=True)
    (year_dir / "catalog.json").write_text(
        json.dumps(
            {
                "type": "Catalog",
                "stac_version": "1.1.0",
                "id": "roads-by-year",
                "title": "Roads by year",
                "description": "Organizes the roads collection's items by year.",
                "stac_extensions": [PORTOLAN_URI],
                "links": [
                    {"rel": "root", "href": "../../catalog.json", "type": "application/json"},
                    {"rel": "parent", "href": "../collection.json", "type": "application/json"},
                    {
                        "rel": "item",
                        "href": "./roads-2024/roads-2024.json",
                        "type": "application/geo+json",
                        "title": "Item roads-2024",
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Move the item one level down, under the organizing catalog.
    data = item.build()
    data["links"] = [
        {"rel": "root", "href": "../../../catalog.json", "type": "application/json"},
        {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
        {"rel": "collection", "href": collection_href, "type": "application/json"},
    ]
    item_dir = year_dir / "roads-2024"
    item_dir.mkdir(exist_ok=True)
    (item_dir / "roads-2024.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    (root / "roads" / "roads-2024" / "roads-2024.json").unlink()
    (root / "roads" / "roads-2024").rmdir()

    def repoint(d: dict[str, Any]) -> None:
        d["links"] = [link for link in d["links"] if link["rel"] != "item"]
        d["links"].append(
            {
                "rel": "child",
                "href": "./2024/catalog.json",
                "type": "application/json",
                "title": "Roads by year",
            }
        )

    mutate_json(root / "roads" / "collection.json", repoint)
    return root


def nest_items_under_organizing_catalog(
    root: Path, collection_dir: Path, catalog_id: str = "2024"
) -> Path:
    """Move a collection's items under an organizing catalog and return its directory.

    core.md, Core Structure: each item keeps its rel:'collection' link to the collection above.
    """
    depth = len(collection_dir.relative_to(root).parts)
    name = collection_dir.name
    organizing = collection_dir / catalog_id
    organizing.mkdir(parents=True, exist_ok=True)

    collection_json = collection_dir / "collection.json"
    links = json.loads(collection_json.read_text(encoding="utf-8"))["links"]
    item_links = [link for link in links if link.get("rel") == "item"]
    title = f"{name} by {catalog_id}"

    (organizing / "catalog.json").write_text(
        json.dumps(
            {
                "type": "Catalog",
                "stac_version": "1.1.0",
                "id": f"{name}-by-{catalog_id}",
                "title": title,
                "description": f"Organizes the {name} collection's items.",
                "stac_extensions": [PORTOLAN_URI],
                "links": [
                    {
                        "rel": "root",
                        "href": "../" * (depth + 1) + "catalog.json",
                        "type": "application/json",
                    },
                    {"rel": "parent", "href": "../collection.json", "type": "application/json"},
                    # An absolute href names the old place, so each link is written anew.
                    *(
                        {**link, "href": "./" + "/".join(link["href"].rsplit("/", 2)[-2:])}
                        for link in item_links
                    ),
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for link in item_links:
        item_id = unquote(link["href"].rsplit("/", 2)[-2])
        shutil.move(str(collection_dir / item_id), str(organizing / item_id))
        mutate_json(
            organizing / item_id / f"{item_id}.json",
            lambda d: d.__setitem__(
                "links",
                [
                    {
                        "rel": "root",
                        "href": "../" * (depth + 2) + "catalog.json",
                        "type": "application/json",
                    },
                    {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
                    {
                        "rel": "collection",
                        "href": "../../collection.json",
                        "type": "application/json",
                    },
                ],
            ),
        )

    def repoint(data: dict[str, Any]) -> None:
        data["links"] = [link for link in data["links"] if link.get("rel") != "item"]
        data["links"].append(
            {
                "rel": "child",
                "href": f"./{catalog_id}/catalog.json",
                "type": "application/json",
                "title": title,
            }
        )

    mutate_json(collection_json, repoint)
    return organizing


def add_catalog_beside_collection(root: Path, collection_dir: Path) -> Path:
    """Give a collection's directory a catalog.json too, linked from the same parent catalog."""
    links = json.loads((collection_dir / "collection.json").read_text(encoding="utf-8"))["links"]
    title = f"{collection_dir.name} catalog"
    beside = CatalogBuilder(
        collection_dir,
        f"{collection_dir.name}-catalog",
        title,
        depth=len(collection_dir.relative_to(root).parts),
        updated="2026-07-01T12:00:00Z",
    ).build()
    path = collection_dir / "catalog.json"
    path.write_text(json.dumps(beside), encoding="utf-8")
    parent = next(link["href"] for link in links if link["rel"] == "parent")
    mutate_json(
        collection_dir / parent,
        lambda data: data["links"].append(
            {
                "rel": "child",
                "href": f"./{quote(collection_dir.name)}/catalog.json",
                "type": "application/json",
                "title": title,
            }
        ),
    )
    return path


def mutate_json(path: Path, mutate: Callable[[dict[str, Any]], object]) -> None:
    """Load a JSON file, apply an in-place mutation, and write it back."""
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def rule_ids(report: Report) -> set[str]:
    return {finding.rule_id for finding in report.findings}


def resolve_pointer(document: Any, pointer: str) -> Any:
    """The value an RFC 6901 pointer names; raises KeyError or IndexError when none."""
    target = document
    for raw in pointer.split("/")[1:]:
        token = raw.replace("~1", "/").replace("~0", "~")
        target = target[int(token)] if isinstance(target, list) else target[token]
    return target


def findings_for(report: Report, rule_id: str) -> list[Any]:
    return [finding for finding in report.findings if finding.rule_id == rule_id]


# Substrings that mark a finding as "the host went away", not "the catalog is wrong".
_NETWORK_FLAKE_MARKERS = (
    "could not be read",
    "unresolvable",
    "connection",
    "timed out",
    "timeout",
    "name resolution",
    "ssl",
)


def skip_if_network_flaked(messages: Iterable[str]) -> None:
    """Skip the calling test when a networked check never reached its host.

    Unreadable bytes or an unresolvable schema describe the transport, not the catalog.
    """
    for message in messages:
        lowered = message.lower()
        if any(marker in lowered for marker in _NETWORK_FLAKE_MARKERS):
            pytest.skip(f"network flaked: {message}")
