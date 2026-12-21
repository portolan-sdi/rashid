"""Vendor byte-identical STAC core and registry extension schema closures; run after the fixtures.

Usage: ``uv run python scripts/vendor_stac_schemas.py [--check]`` (``--check`` exits 1 on drift).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlsplit

STAC_VERSION = "1.1.0"
_STAC_HOST = "https://schemas.stacspec.org/"
_STAC_BASE = f"{_STAC_HOST}v{STAC_VERSION}/"
# item.json refs geojson.org, and extension schemas ref proj.org (PROJJSON); every host
# here publishes immutable, versioned schemas, so all are vendorable.
_GEOJSON_BASE = "https://geojson.org/schema/"
_ROOTS = (
    f"{_STAC_BASE}catalog-spec/json-schema/catalog.json",
    f"{_STAC_BASE}collection-spec/json-schema/collection.json",
    f"{_STAC_BASE}item-spec/json-schema/item.json",
)

# Hosts a transitive $ref may reach. A registry root may sit elsewhere, since the spec
# approved it, but a transitive ref to an unknown host is a hard error.
_FIXED_HOSTS = ("schemas.stacspec.org", "geojson.org", "proj.org")

# Contacts v0.1.1 stays vendored so catalogs that pin it validate without a network fetch.
_COMPATIBILITY_ROOTS = ("https://stac-extensions.github.io/contacts/v0.1.1/schema.json",)

# scripts/vendor_spec_fixtures.py vendors the profile schema under _schemas/portolan/,
# so skip it here rather than vendor it twice.
_PROFILE_URI = re.compile(
    r"^https://schemas\.portolan-sdi\.org/portolan/v\d+\.\d+\.\d+/schema\.json$"
)

# proj.org rejects the bare urllib User-Agent with HTTP 403; every other host
# serves either way. Named so an operator reading their logs can find us.
_USER_AGENT = "rashid-schema-vendor (+https://www.portolan-sdi.org/)"

_SCHEMAS_DIR = Path(__file__).resolve().parent.parent / "src" / "rashid_core" / "_schemas"
_GEOJSON_VENDOR_DIR = _SCHEMAS_DIR / "geojson"
_EXTENSION_VENDOR_DIR = _SCHEMAS_DIR / "extensions"
_REGISTRY_FILE = _SCHEMAS_DIR / "extension-registry.json"

_STAC_PATH = re.compile(r"^/v(?P<version>[^/]+)/(?P<rest>.+)$")


def extension_roots() -> tuple[str, ...]:
    """The extension schema URIs to vendor, read from the synced registry.

    Every pinned entry is vendored unfiltered, so a new extension needs no code change here.
    """
    if not _REGISTRY_FILE.exists():
        raise SystemExit(f"missing {_REGISTRY_FILE}; run scripts/vendor_spec_fixtures.py first")
    registry = json.loads(_REGISTRY_FILE.read_text(encoding="utf-8"))
    extensions = registry.get("extensions")
    if not isinstance(extensions, dict) or not extensions:
        raise SystemExit(f"no extensions in {_REGISTRY_FILE}")
    return tuple(
        uri for uri in extensions.values() if isinstance(uri, str) and not _PROFILE_URI.match(uri)
    )


def _allowed_hosts(roots: tuple[str, ...]) -> frozenset[str]:
    """Hosts the crawl may fetch from: the fixed set plus every root's host."""
    return frozenset(_FIXED_HOSTS) | {urlsplit(url).netloc for url in roots}


def _refs(node: object) -> list[str]:
    out: list[str] = []

    def walk(o: object) -> None:
        if isinstance(o, dict):
            ref = o.get("$ref")
            if isinstance(ref, str):
                out.append(ref)
            for value in o.values():
                walk(value)
        elif isinstance(o, list):
            for value in o:
                walk(value)

    walk(node)
    return out


def _fetch(url: str) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        schema: dict[str, object] = json.loads(response.read().decode("utf-8"))
    return schema


def crawl() -> dict[str, dict[str, object]]:
    """Fetch the transitive $ref closure of every root, keyed by URL."""
    roots = _ROOTS + extension_roots() + _COMPATIBILITY_ROOTS
    allowed = _allowed_hosts(roots)
    fetched: dict[str, dict[str, object]] = {}
    queue: collections.deque[str] = collections.deque(roots)
    while queue:
        url = queue.popleft()
        if url in fetched:
            continue
        if urlsplit(url).netloc not in allowed:
            raise SystemExit(f"refusing ref outside the vendorable hosts: {url}")
        fetched[url] = schema = _fetch(url)
        for ref in _refs(schema):
            absolute = urljoin(url, ref.split("#", 1)[0])
            if absolute.startswith("https://") and absolute not in fetched:
                queue.append(absolute)
    return fetched


def _dest(url: str) -> Path:
    """Map a schema URL to its vendored path.

    Other hosts go under ``extensions/<host>/<path>``. Keep the layout: the loader rebuilds URLs from it.
    """
    if url.startswith(_GEOJSON_BASE):
        return _GEOJSON_VENDOR_DIR / url.removeprefix(_GEOJSON_BASE)
    split = urlsplit(url)
    if url.startswith(_STAC_HOST):
        match = _STAC_PATH.match(split.path)
        if match is None:
            raise SystemExit(f"unrecognised STAC schema URL: {url}")
        return _SCHEMAS_DIR / "stac" / match["version"] / match["rest"]
    return _EXTENSION_VENDOR_DIR / split.netloc / split.path.lstrip("/")


def write(fetched: dict[str, dict[str, object]]) -> None:
    for url, schema in fetched.items():
        dest = _dest(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


def check(fetched: dict[str, dict[str, object]]) -> int:
    status = 0
    for url, schema in fetched.items():
        dest = _dest(url)
        if not dest.exists():
            print(f"missing: {dest}")
            status = 1
            continue
        if json.loads(dest.read_text(encoding="utf-8")) != schema:
            print(f"drifted: {dest}")
            status = 1
    return status


def prune(fetched: dict[str, dict[str, object]]) -> list[Path]:
    """Vendored extension files outside the registry closure and the compatibility roots."""
    keep = {_dest(url) for url in fetched}
    if not _EXTENSION_VENDOR_DIR.exists():
        return []
    return sorted(p for p in _EXTENSION_VENDOR_DIR.rglob("*.json") if p not in keep)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the vendored closure against upstream; exit 1 on drift",
    )
    args = parser.parse_args()

    fetched = crawl()
    stale = prune(fetched)
    if args.check:
        status = check(fetched)
        for path in stale:
            print(f"stale: {path}")
            status = 1
        return status
    write(fetched)
    for path in stale:
        path.unlink()
        print(f"removed stale: {path}")
    print(f"Vendored {len(fetched)} schema files -> {_SCHEMAS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
