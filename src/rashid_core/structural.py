"""Structural pass: validate each object against the vendored STAC 1.1.0 core schemas, offline.

The profile delegates this to a STAC validator (Validation, pass 1); failures degrade to a warning.
"""

from __future__ import annotations

from typing import Any

from rashid_core._jsonschema import (
    SchemaError,
    SchemaPass,
    Validator,
    schema_targets,
    stac_registry,
)
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import STR_INVALID, STR_UNAVAILABLE
from rashid_core.model import Finding, json_pointer

_PASS = SchemaPass("structural", STR_INVALID, STR_UNAVAILABLE)

# STAC discriminates objects by their `type`; each maps to one core root schema.
_ROOT_SCHEMAS: dict[str, str] = {
    "Catalog": "catalog-spec/json-schema/catalog.json",
    "Collection": "collection-spec/json-schema/collection.json",
    "Feature": "item-spec/json-schema/item.json",
}


def default_validator() -> Validator:
    """Build the structural validator over the vendored STAC 1.1.0 closure, importing lazily.

    Each object meets the core schema its ``type`` selects; a bad ``type`` is the structural error.
    """
    from jsonschema import Draft7Validator

    from rashid_core._jsonschema import (
        STAC_BASE,
        STAC_VERSION,
        compile_rust,
        screened,
        stac_rust_registry,
    )

    registry = stac_registry()
    rust_registry = stac_rust_registry()
    validators: dict[str, Validator] = {}
    for stac_type, path in _ROOT_SCHEMAS.items():
        root = {"$ref": f"{STAC_BASE}{path}"}
        validators[stac_type] = screened(
            Draft7Validator(root, registry=registry),
            compile_rust(root, rust_registry, draft7=True),
        )

    def _validate(data: dict[str, Any]) -> list[SchemaError]:
        stac_type = data.get("type")
        validator = validators.get(stac_type) if isinstance(stac_type, str) else None
        if validator is None:
            expected = ", ".join(sorted(_ROOT_SCHEMAS))
            return [
                SchemaError(
                    message=(
                        f"'type' must be one of {expected} for STAC {STAC_VERSION}, "
                        f"got {stac_type!r}"
                    ),
                    json_pointer=json_pointer("type"),
                )
            ]
        return validator(data)

    return _validate


def validate_structural(graph: CatalogGraph, validator: Validator | None = None) -> list[Finding]:
    """Validate every catalog, collection, and item against STAC 1.1.0 core (``PTL-STR-001``).

    A missing ``jsonschema`` or failing call yields one ``PTL-STR-000`` warning, not one per object.
    """
    return _PASS.run(
        validator, default_validator, schema_targets(graph, "STAC 1.1.0 structural")
    ).findings
