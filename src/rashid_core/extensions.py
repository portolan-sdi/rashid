"""Extension pass: validate each object against the schemas of the STAC extensions it declares.

Unpinned versions of registered extensions are fetched; unlisted ones are PTL-EXT-002 info.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from rashid_core._jsonschema import (
    ExtensionValidator,
    SchemaError,
    SchemaPass,
    SchemaTarget,
    compile_rust,
    extension_registry,
    extension_rust_registry,
    fetch_schema,
    schema_nodes,
    screened,
    vendored_extension_schemas,
)
from rashid_core._profile import (
    SCHEMA_URI_PATTERN,
    registered_at_other_version,
    registered_extension,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.ids import EXT_INVALID, EXT_UNAVAILABLE, EXT_UNVALIDATED
from rashid_core.model import Finding, Severity

_PASS = SchemaPass("extension", EXT_INVALID, EXT_UNAVAILABLE)


class SchemaUnavailable(Exception):
    """One declared schema could not be fetched or resolved.

    It affects only objects that declare that URI; any other validator error stops the pass.
    """


def _compile(schema: dict[str, Any]) -> Any:
    """Compile one extension schema as :func:`screened`, with the dialect its ``$schema`` names.

    A hardcoded draft is the bug in https://github.com/stac-utils/stac-check/issues/159.
    """
    from jsonschema.validators import validator_for

    return screened(
        validator_for(schema)(schema, registry=extension_registry()),
        compile_rust(schema, extension_rust_registry()),
    )


def default_validator(*, allow_network: bool = False) -> ExtensionValidator:
    """Build a validator over the vendored extension schemas, compiling each URI once.

    An unvendored URI is fetched if allowed or registered, else LookupError; failures are cached.
    """
    from referencing.exceptions import Unresolvable

    store = vendored_extension_schemas()
    compiled: dict[str, Any] = {}
    failed: dict[str, str] = {}

    def _validate(data: dict[str, Any], schema_uri: str) -> list[SchemaError]:
        if schema_uri in failed:
            raise SchemaUnavailable(failed[schema_uri])
        validator = compiled.get(schema_uri)
        if validator is None:
            schema = store.get(schema_uri)
            if schema is None:
                if not allow_network and registered_at_other_version(schema_uri) is None:
                    raise LookupError(f"no vendored schema for {schema_uri}")
                try:
                    schema = fetch_schema(schema_uri)
                except (OSError, ValueError) as exc:
                    failed[schema_uri] = str(exc)
                    raise SchemaUnavailable(str(exc)) from exc
            validator = compiled[schema_uri] = _compile(schema)
        try:
            errors: list[SchemaError] = validator(data)
        except Unresolvable as exc:
            failed[schema_uri] = f"unresolvable $ref: {exc}"
            raise SchemaUnavailable(failed[schema_uri]) from exc
        return errors

    return _validate


def declared_extensions(graph: CatalogGraph) -> set[str]:
    """The URI of each extension version that an object declares."""
    return {uri for node in schema_nodes(graph) for uri in _declared(node)}


def _declared(node: Node) -> list[str]:
    """The extension URIs an object declares, minus the Portolan profile URI.

    PTL-CNF-001, PTL-CNF-002, and --schema own the profile URI, so reporting it here doubles them.
    """
    declared = node.data.get("stac_extensions")
    if not isinstance(declared, list):
        return []
    return [uri for uri in declared if isinstance(uri, str) and not SCHEMA_URI_PATTERN.match(uri)]


def _is_fetched(uri: str) -> bool:
    """True for a registered extension at a version whose schema the package does not have."""
    return registered_at_other_version(uri) is not None and uri not in vendored_extension_schemas()


def unfetched_schemas(graph: CatalogGraph) -> tuple[str, ...]:
    """The schema URIs that an offline run leaves out, sorted."""
    return tuple(sorted(uri for uri in declared_extensions(graph) if _is_fetched(uri)))


def _targets(
    graph: CatalogGraph, allow_network: bool, offline: bool, unvalidated: dict[str, int]
) -> Iterator[SchemaTarget]:
    for node in schema_nodes(graph):
        for uri in _declared(node):
            if offline and _is_fetched(uri):
                continue  # The report lists it as not checked.
            entry = registered_extension(uri) or registered_at_other_version(uri)
            if entry is None and not allow_network:
                unvalidated[uri] = unvalidated.get(uri, 0) + 1
                continue
            label = f"{entry[0]} {entry[1]}" if entry is not None else uri
            yield SchemaTarget(node, f"{label} schema", uri)


def validate_extensions(
    graph: CatalogGraph,
    validator: ExtensionValidator | None = None,
    *,
    allow_network: bool = False,
    offline: bool = False,
) -> list[Finding]:
    """Validate every object against the extension schemas it declares (``PTL-EXT-001``).

    PTL-EXT-002 comes once per catalog and PTL-EXT-000 once per URI, so notices never bury errors.
    """
    unvalidated: dict[str, int] = {}
    unavailable: dict[str, tuple[str, str, int]] = {}

    def recover(target: SchemaTarget, exc: Exception) -> bool:
        uri = target.schema_uri
        if uri is None:
            raise AssertionError
        if isinstance(exc, LookupError):
            unvalidated[uri] = unvalidated.get(uri, 0) + 1
            return True
        if isinstance(exc, SchemaUnavailable):
            label = target.label
            _, _, count = unavailable.get(uri, (label, "", 0))
            unavailable[uri] = (label, str(exc), count + 1)
            return True
        return False

    result = _PASS.run(
        validator,
        lambda: default_validator(allow_network=allow_network),
        _targets(graph, allow_network, offline, unvalidated),
        recover=recover,
    )
    findings = result.findings
    if not result.completed:
        return findings

    findings.extend(
        Finding(
            rule_id=EXT_UNAVAILABLE,
            severity=Severity.WARNING,
            message=(
                f"the {label} could not be loaded ({reason}); "
                f"{count} object(s) declaring it were not validated against it"
            ),
            path=".",
            actual=uri,
        )
        for uri, (label, reason, count) in sorted(unavailable.items())
    )
    findings.extend(
        Finding(
            rule_id=EXT_UNVALIDATED,
            severity=Severity.INFO,
            message=(
                f"{uri} is not pinned by the Portolan extension registry; "
                f"{count} object(s) declaring it were not validated against it"
            ),
            path=".",
            fix_hint=(
                "propose the extension for the profile's registry"
                if offline
                else "pass --schema-allow-network to fetch and validate this schema, "
                "or propose the extension for the profile's registry"
            ),
            actual=uri,
        )
        for uri, count in sorted(unvalidated.items())
    )
    return findings
