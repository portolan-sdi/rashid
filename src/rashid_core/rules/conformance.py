"""Conformance-declaration rules (spec: core.md, Conformance and Versioning)."""

from __future__ import annotations

from collections.abc import Iterable

from rashid_core._profile import (
    EXTENSION_URI_PATTERN,
    SCHEMA_URI_PATTERN,
    declared_schema_uris,
    newest_profile_version,
    profile_uri,
    profile_version,
    profile_version_key,
    registry,
)
from rashid_core._stac import PARTITION_EXTENSION_PREFIX
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule


class SchemaUriDeclaredRule(Rule):
    """Every catalog and collection declares exactly one Portolan schema URI."""

    id = "PTL-CNF-001"
    spec_ids = ("PORTO-CORE-006", "PORTO-CORE-007")
    default_severity = Severity.ERROR
    description = "catalogs and collections must declare the versioned Portolan schema URI"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        uris = declared_schema_uris(node)
        if not uris:
            yield self.finding(
                node,
                "stac_extensions declares no Portolan schema URI",
                json_pointer=json_pointer("stac_extensions"),
                fix_hint=f"add e.g. {profile_uri(newest_profile_version())}",
            )
        elif len(uris) > 1:
            yield self.finding(
                node,
                f"stac_extensions declares {len(uris)} Portolan schema URIs; exactly one expected",
                json_pointer=json_pointer("stac_extensions"),
                fix_hint="keep the one Portolan schema URI this object conforms to and remove"
                " the others from stac_extensions",
                expected=1,
                actual=len(uris),
            )


class SchemaUriConsistencyRule(Rule):
    """All objects declare the root catalog's schema URI.

    Declaring is a MUST; a mismatch with the root only warns, since mixed versions stay valid.
    """

    id = "PTL-CNF-002"
    spec_ids = ("PORTO-CORE-009", "PORTO-CORE-010")
    default_severity = Severity.WARNING
    description = "objects whose Portolan schema URI differs from the root's are flagged"
    kinds = ()  # graph-level: compares everything against the root

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        root = graph.root
        if root is None:
            return
        root_uris = declared_schema_uris(root)
        if len(root_uris) != 1:
            return  # PTL-CNF-001 reports the root's own problem
        root_uri = root_uris[0]
        for node in graph.iter("catalog", "collection"):
            if node is root:
                continue
            uris = declared_schema_uris(node)
            if len(uris) != 1:
                continue  # PTL-CNF-001 reports missing/ambiguous declarations
            if uris[0] != root_uri:
                yield Finding(
                    rule_id=self.id,
                    severity=self.default_severity,
                    message=(
                        f"declared schema URI {uris[0]} differs from the root catalog's {root_uri}"
                    ),
                    path=str(node.path),
                    object_id=node.id,
                    json_pointer=json_pointer("stac_extensions"),
                    fix_hint=(
                        f"replace the declared URI with the root catalog's {root_uri}, or"
                        " migrate the whole catalog to one schema version"
                    ),
                    expected=root_uri,
                    actual=uris[0],
                )


class AppliedProfileVersionRule(Rule):
    """Say which profile version's requirements rashid applies.

    rashid judges by the newest bundled profile; the schema pass uses the declared version.
    """

    id = "PTL-CNF-005"
    spec_ids = ("PORTO-CORE-089",)
    default_severity = Severity.INFO
    description = "rashid applies the newest bundled profile version's requirements"
    kinds = ()  # graph-level: the root's declaration only

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        root = graph.root
        uris = declared_schema_uris(root) if root is not None else []
        if root is None or len(uris) != 1:
            return  # PTL-CNF-001 reports a missing or ambiguous declaration
        declared = profile_version(uris[0])
        newest = newest_profile_version()
        if declared is None or profile_version_key(declared) == profile_version_key(newest):
            return
        older = profile_version_key(declared) < profile_version_key(newest)
        relation = "older than" if older else "newer than"
        fix_hint = (
            f"declare {profile_uri(newest)} after you check the catalog against it"
            if older
            else f"upgrade rashid to a release that bundles Portolan {declared}"
        )
        yield Finding(
            rule_id=self.id,
            severity=self.default_severity,
            message=(
                f"the catalog declares Portolan {declared}, which is {relation} {newest};"
                f" rashid applies the requirements of {newest}, the newest version it bundles"
            ),
            path=str(root.path),
            object_id=root.id,
            json_pointer=json_pointer("stac_extensions"),
            fix_hint=fix_hint,
            expected=newest,
            actual=declared,
        )


# The STAC version extension, the one place dataset versioning may live.
# Version-tolerant prefix, like the web-map-links and partition checks.
_VERSION_EXTENSION_PREFIX = "https://stac-extensions.github.io/version/"

# Fields the version extension defines on catalogs, collections, and items.
_VERSION_FIELDS = ("version", "deprecated", "experimental")
# Bound untrusted decimal conversion; oversized components retain the warning.
_MAX_VERSION_DIGITS = 18


class VersionExtensionRule(Rule):
    """Dataset versioning, where used, declares the STAC version extension (core.md).

    Using its fields without its schema in ``stac_extensions`` is the checkable violation.
    """

    id = "PTL-CNF-003"
    spec_ids = ("PORTO-CORE-007", "PORTO-CORE-008")
    default_severity = Severity.ERROR
    description = "dataset versioning must declare the STAC version extension"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        container = node.data.get("properties") if node.kind == "item" else node.data
        if not isinstance(container, dict):
            return
        used = [field for field in _VERSION_FIELDS if field in container]
        if not used or _declares_version_extension(node):
            return
        tokens = ("properties",) if node.kind == "item" else ()
        yield self.finding(
            node,
            f"dataset version field(s) {used} used without declaring the STAC"
            " version extension in stac_extensions",
            json_pointer=json_pointer(*tokens, used[0]),
            fix_hint=f"add '{_VERSION_EXTENSION_PREFIX}v1.2.0/schema.json' to stac_extensions",
        )


def _declares_version_extension(node: Node) -> bool:
    extensions = node.data.get("stac_extensions")
    if not isinstance(extensions, list):
        return False
    return any(
        isinstance(uri, str) and uri.startswith(_VERSION_EXTENSION_PREFIX) for uri in extensions
    )


class ExtensionVersionRule(Rule):
    """A registered extension meets the registry pin or a compatible newer version.

    Warns, since a catalog behind the registry is not broken; 0.x pins must match exactly.
    """

    id = "PTL-CNF-004"
    spec_ids = ()
    default_severity = Severity.WARNING
    description = "declared extensions meet the registry pin or a compatible newer version"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        declared = node.data.get("stac_extensions")
        if not isinstance(declared, list):
            return
        registered = registry()
        for index, uri in enumerate(declared):
            if not isinstance(uri, str) or SCHEMA_URI_PATTERN.match(uri):
                continue
            parsed = EXTENSION_URI_PATTERN.match(uri)
            if parsed is None:
                continue  # not a versioned schema URI; nothing to compare
            if node.kind == "collection" and uri.startswith(PARTITION_EXTENSION_PREFIX):
                continue  # PTL-PRT-001 owns the partition version on a collection
            entry = registered.get(parsed["base"])
            if entry is None:
                continue  # unregistered extension: out of the registry's scope
            name, pinned = entry
            if parsed["version"] == pinned:
                continue
            if _compatible_extension_version(parsed["version"], pinned):
                continue
            expected = f"{parsed['base']}/{pinned}/schema.json"
            yield self.finding(
                node,
                f"{name} extension declared at {parsed['version']}, but the Portolan"
                f" extension registry pins {pinned}",
                json_pointer=json_pointer("stac_extensions", index),
                fix_hint=f"replace '{uri}' with '{expected}' in stac_extensions",
                expected=expected,
                actual=uri,
            )


def _compatible_extension_version(declared: str, pinned: str) -> bool:
    parts = declared[1:].split(".")
    if any(len(part) > _MAX_VERSION_DIGITS for part in parts):
        return False
    version = tuple(int(part) for part in parts)
    floor = tuple(int(part) for part in pinned[1:].split("."))
    return (
        declared == f"v{'.'.join(map(str, version))}"
        and version[0] > 0
        and version[0] == floor[0]
        and version >= floor
    )
