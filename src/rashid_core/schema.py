"""Schema pass: validate every object against the published Portolan profile JSON Schema.

Opt-in (``--schema``) because it overlaps the hand rules; bundled schemas run offline.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from rashid_core import _json, _package, _profile
from rashid_core._jsonschema import (
    SchemaError,
    SchemaPass,
    Validator,
    fetch_schema,
    schema_nodes,
    schema_targets,
)
from rashid_core._profile import declared_schema_uris
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import SCH_INVALID, SCH_UNAVAILABLE, SCH_UNUSED_MAP
from rashid_core.model import Finding, Severity

# The newest bundled profile schema, used when the root declares no single URI.
DEFAULT_SCHEMA_URI = _profile.profile_uri(_profile.newest_profile_version())

_PASS = SchemaPass("schema", SCH_INVALID, SCH_UNAVAILABLE, initialization_errors=(Exception,))


def _schema_uri_for(graph: CatalogGraph) -> str:
    """The schema URI to validate against: the root's declared one, or the default.

    One ``oneOf`` schema covers every object; a bad root declaration is ``PTL-CNF-001``'s concern.
    """
    if graph.root is not None:
        uris = declared_schema_uris(graph.root)
        if len(uris) == 1:
            return uris[0]
    return DEFAULT_SCHEMA_URI


@lru_cache(maxsize=1)
def _bundled_schemas() -> dict[str, dict[str, Any]]:
    """Every profile schema shipped in the wheel, keyed by its ``$id`` sans ``#``.

    Versions come from ``_schemas/portolan/<vX.Y.Z>/``, so a re-vendor needs no code change.
    """
    schemas: dict[str, dict[str, Any]] = {}
    root = _package.schemas().joinpath("portolan")
    for version_dir in root.iterdir():
        schema_file = version_dir.joinpath("schema.json")
        if not schema_file.is_file():
            continue
        schema: dict[str, Any] = _json.loads(schema_file.read_bytes())
        schemas[str(schema["$id"]).rstrip("#")] = schema
    return schemas


def bundled_schema_versions() -> tuple[str, ...]:
    """The profile schema versions this build carries, e.g. ``("v0.1.0",)``."""
    return _profile.bundled_profile_versions()


def bundled_schema(schema_uri: str) -> dict[str, Any] | None:
    """The bundled profile schema whose ``$id`` matches ``schema_uri``, if carried."""
    return _bundled_schemas().get(schema_uri.rstrip("#"))


def validator_from_schema(schema: dict[str, Any], *, allow_network: bool = False) -> Validator:
    """Build the ``jsonschema``-backed Portolan profile validator from any schema dict.

    Draft-07 is what the published schema declares. ``allow_network`` lets it fetch a ``$ref``.
    """
    from jsonschema import Draft7Validator
    from referencing import Registry

    from rashid_core._jsonschema import compile_rust, screened, specifications_rust_registry

    return screened(
        Draft7Validator(schema) if allow_network else Draft7Validator(schema, registry=Registry()),
        compile_rust(schema, specifications_rust_registry(), draft7=True),
    )


def default_validator(
    schema_uri: str = DEFAULT_SCHEMA_URI, *, allow_network: bool = False
) -> Validator:
    """Build the profile validator for ``schema_uri``, offline first.

    An unbundled version is fetched only with ``allow_network``; otherwise ``LookupError``.
    """
    schema = bundled_schema(schema_uri)
    if schema is not None:
        return validator_from_schema(schema)
    if allow_network:
        return validator_from_schema(fetch_schema(schema_uri), allow_network=True)
    raise LookupError(
        f"no bundled schema for {schema_uri}; this build carries "
        f"{', '.join(bundled_schema_versions())} (pass allow_network=True to fetch)"
    )


def _unused_schema_mappings(
    graph: CatalogGraph,
    schema_map: Mapping[str, dict[str, Any]],
    used: set[str],
    selected: str,
) -> list[Finding]:
    """Report ignored caller configuration separately from schema availability."""
    declared = sorted({uri for node in schema_nodes(graph) for uri in declared_schema_uris(node)})
    return [
        Finding(
            rule_id=SCH_UNUSED_MAP,
            severity=Severity.WARNING,
            message=(
                f"unused profile schema mapping {uri!r}; selected schema URI {selected!r}; "
                f"declared profile URIs: {', '.join(declared) or '(none)'}"
            ),
            path=".",
            fix_hint="match --schema-map URI to the root catalog's profile URI, or remove the mapping",
        )
        for uri in sorted(schema_map.keys() - used)
    ]


def validate_schema(
    graph: CatalogGraph,
    validator: Validator | None = None,
    schema_uri: str | None = None,
    *,
    allow_network: bool = False,
    schema_map: Mapping[str, dict[str, Any]] | None = None,
) -> list[Finding]:
    """Validate every catalog, collection, and item against the profile schema (``PTL-SCH-001``).

    ``schema_map`` wins; an unused key warns ``PTL-SCH-002``; a systemic failure is ``PTL-SCH-000``.
    """
    uri = schema_uri if schema_uri is not None else _schema_uri_for(graph)
    used: set[str] = set()

    def factory() -> Validator:
        local_schema = (schema_map or {}).get(uri.rstrip("#"))
        if local_schema is not None:
            from referencing.exceptions import (
                InvalidAnchor,
                NoSuchAnchor,
                PointerToNowhere,
                Unresolvable,
            )

            mapped_validator = validator_from_schema(local_schema, allow_network=allow_network)

            def mapped(data: dict[str, Any]) -> list[SchemaError]:
                used.add(uri.rstrip("#"))
                try:
                    return mapped_validator(data)
                except Unresolvable as exc:
                    # The cause tells a document that is not there from a part that it lacks.
                    lacks = (PointerToNowhere, NoSuchAnchor, InvalidAnchor)
                    if allow_network or isinstance(exc.__cause__, lacks):
                        raise
                    reason = f"the schema has no {exc.ref}; only schema_allow_network fetches it"
                    raise LookupError(reason) from exc

            return mapped
        return default_validator(uri, allow_network=allow_network)

    findings = _PASS.run(
        validator,
        factory,
        schema_targets(graph, "Portolan profile schema"),
    ).findings
    if schema_map:
        findings.extend(_unused_schema_mappings(graph, schema_map, used, uri))
    return findings
