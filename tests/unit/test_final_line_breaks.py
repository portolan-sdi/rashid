"""A last line break is a character of an identifier, which Python's ``$`` does not see."""

from __future__ import annotations

from typing import Any

import pytest

from rashid_core import _json, validate
from rashid_core._jsonschema import (
    compile_python,
    compile_rust,
    screened,
    specifications_rust_registry,
)
from rashid_core._multihash import is_well_formed_multihash
from rashid_core._profile import (
    SCHEMA_URI_PATTERN,
    profile_version,
    registered_at_other_version,
    registered_extension,
)
from rashid_core.extensions import default_validator as extension_validator
from rashid_core.model import Finding
from rashid_core.rules.classification import class_object_errors
from rashid_core.structural import default_validator as structural_validator
from tests.conftest import (
    PORTOLAN_URI,
    VALID_MULTIHASH,
    CatalogBuilder,
    CollectionBuilder,
    ItemBuilder,
)

pytestmark = pytest.mark.unit

_RASTER = "https://stac-extensions.github.io/raster"
_CLASSIFICATION = "https://stac-extensions.github.io/classification/v2.0.0/schema.json"


@pytest.mark.parametrize(
    ("accepts", "text"),
    [
        (SCHEMA_URI_PATTERN.match, PORTOLAN_URI),
        (profile_version, PORTOLAN_URI),
        (registered_extension, f"{_RASTER}/v2.0.0/schema.json"),
        (registered_at_other_version, f"{_RASTER}/v1.1.0/schema.json"),
        (is_well_formed_multihash, VALID_MULTIHASH),
    ],
    ids=["profile", "profile-version", "extension", "other-version", "multihash"],
)
def test_an_identifier_with_a_last_line_break_is_another_text(accepts: Any, text: str) -> None:
    assert accepts(text)
    for broken in (f"{text}\n", f"\n{text}", f"{text}\r\n"):
        assert not accepts(broken)


def _findings(catalog: CatalogBuilder, rule_id: str) -> list[Finding]:
    return [f for f in validate(catalog.write()).findings if f.rule_id == rule_id]


@pytest.mark.parametrize("segment", ["roads\n", "roads\n/a"])
def test_a_collection_id_with_a_line_break_is_reported(
    catalog: CatalogBuilder, segment: str
) -> None:
    catalog.collection("roads", id=segment)
    assert [f.json_pointer for f in _findings(catalog, "PTL-COL-003")] == ["/id"]


def test_a_profile_uri_with_a_line_break_declares_nothing(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", stac_extensions=[f"{PORTOLAN_URI}\n"])
    assert [f.path for f in _findings(catalog, "PTL-CNF-001")] == ["roads/collection.json"]


@pytest.mark.parametrize(
    ("pattern", "translated"),
    [
        ("^a$", r"^a\Z"),
        (r"^a\$", r"^a\$"),
        (r"^a\\$", r"^a\\\Z"),
        ("[$]$", r"[$]\Z"),
        (r"[\]$]$", r"[\]$]\Z"),
        ("(a$|b)", r"(a\Z|b)"),
        ("(+00:00|Z)", "(+00:00|Z)"),
    ],
)
def test_only_an_anchor_is_translated(pattern: str, translated: str) -> None:
    assert _json.ecma_pattern(pattern) == translated


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        ({"properties": {"x": {"pattern": "^[0-9]{2}$"}}}, "12"),
        ({"properties": {"x": {"$ref": "#/definitions/two"}}}, "12"),
        ({"properties": {"x": {"anyOf": [{"type": "null"}, {"pattern": "^12$"}]}}}, "12"),
    ],
)
def test_both_engines_reject_a_last_line_break(schema: dict[str, Any], text: str) -> None:
    schema = {**schema, "definitions": {"two": {"pattern": "^[0-9]{2}$"}}}
    python = compile_python(schema, draft7=True)
    rust = compile_rust(schema, specifications_rust_registry(), draft7=True)
    assert rust is not None
    for value, valid in ((text, True), (f"{text}\n", False)):
        assert python.is_valid({"x": value}) is valid
        assert rust.is_valid({"x": value}) is valid
    (error,) = screened(python, rust)({"x": f"{text}\n"})
    assert error.json_pointer == "/x"
    assert "Z" not in error.message  # the message has the pattern as the schema spells it


@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"pattern": "^a$"}, "b"),
        ({"not": {"pattern": "^a$"}}, "a"),
        ({"patternProperties": {"^a$": {}}, "additionalProperties": False}, {"b": 1}),
    ],
)
def test_a_message_has_the_pattern_as_the_schema_spells_it(
    schema: dict[str, Any], value: object
) -> None:
    (error,) = screened(compile_python(schema, draft7=True), None)(value)  # type: ignore[arg-type]
    assert "'^a$'" in error.message


def test_a_pattern_key_rejects_a_last_line_break() -> None:
    schema = {"patternProperties": {"^a$": {}}, "additionalProperties": False}
    python = compile_python(schema, draft7=True)
    assert python.is_valid({"a": 1})
    assert not python.is_valid({"a\n": 1})


def test_the_packaged_schemas_reject_a_last_line_break() -> None:
    item = ItemBuilder("a", 2, "roads").build()
    assert structural_validator()(item) == []
    item["properties"]["datetime"] += "\n"
    assert [e.json_pointer for e in structural_validator()(item)] == ["/properties/datetime"]

    entry: dict[str, Any] = {"value": 1, "name": "flood", "color_hint": "FF0000"}
    collection = CollectionBuilder("roads", 0, "Roads", stac_extensions=[_CLASSIFICATION]).build()
    collection["assets"]["data"]["classification:classes"] = [entry]
    validator = extension_validator()
    assert validator(collection, _CLASSIFICATION) == []
    assert not list(class_object_errors(entry))
    entry["color_hint"] += "\n"
    assert validator(collection, _CLASSIFICATION)
    assert [field for field, _ in class_object_errors(entry)] == ["color_hint"]
