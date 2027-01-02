"""The hand rules must cover the profile schema: ``schema_invalid => rashid error``.

Cases run against the bundled schema and spec main's draft, so a missing hand rule fails early.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core.catalog import CatalogGraph
from rashid_core.schema import DEFAULT_SCHEMA_URI, bundled_schema, validator_from_schema
from tests.conftest import CatalogBuilder, mutate_json

pytestmark = pytest.mark.unit

_DRAFT = Path(__file__).resolve().parents[1] / "fixtures" / "draft-profile-schema.json"


def _profiles() -> dict[str, tuple[str, dict[str, Any]]]:
    """Profile name -> (the URI the tree declares, the schema that judges it)."""
    bundled = bundled_schema(DEFAULT_SCHEMA_URI)
    assert bundled is not None
    draft = json.loads(_DRAFT.read_bytes())
    return {
        "bundled": (DEFAULT_SCHEMA_URI, bundled),
        "draft": (str(draft["$id"]).rstrip("#"), draft),
    }


_PROFILES = _profiles()
#: Without the STAC schemas, so that the rules answer for each defect.
_METADATA_ONLY = ValidationOptions(structural=False, extensions=False, data=False)


def _write(catalog: CatalogBuilder, uri: str) -> Path:
    catalog.overrides["stac_extensions"] = [uri]
    catalog.collection("roads", stac_extensions=[uri])
    return catalog.write()


Mutation = Callable[[Path], None]


def _drop_collection_title(root: Path) -> None:
    mutate_json(root / "roads" / "collection.json", lambda d: d.pop("title"))


def _break_bbox(root: Path) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["extent"]["spatial"]["bbox"] = [[190.0, -95.0, 200.0, 95.0]]

    mutate_json(root / "roads" / "collection.json", mutate)


def _drop_providers(root: Path) -> None:
    mutate_json(root / "roads" / "collection.json", lambda d: d.pop("providers"))


def _proprietary_license(root: Path) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["license"] = "proprietary"

    mutate_json(root / "roads" / "collection.json", mutate)


def _quote_asset_size(root: Path) -> None:
    def mutate(d: dict[str, Any]) -> None:
        for asset in d["assets"].values():
            asset["file:size"] = str(asset["file:size"])

    mutate_json(root / "roads" / "collection.json", mutate)


def _drop_conformance_uri(root: Path) -> None:
    def mutate(d: dict[str, Any]) -> None:
        d["stac_extensions"] = [
            uri for uri in d.get("stac_extensions", []) if "portolan" not in uri
        ]

    mutate_json(root / "catalog.json", mutate)


_MUTATIONS: dict[str, Mutation] = {
    "collection-without-title": _drop_collection_title,
    "out-of-range-bbox": _break_bbox,
    "collection-without-providers": _drop_providers,
    "proprietary-license": _proprietary_license,
    "asset-with-a-quoted-size": _quote_asset_size,
    "root-without-conformance-uri": _drop_conformance_uri,
}


def _schema_error_count(root: Path, schema: dict[str, Any]) -> int:
    check = validator_from_schema(schema)
    graph = CatalogGraph.load(root)
    return sum(
        len(check(node.data))
        for node in graph.iter("catalog", "collection", "item")
        if node.parse_error is None
    )


@pytest.mark.parametrize("profile", sorted(_PROFILES))
@pytest.mark.parametrize("name", sorted(_MUTATIONS))
def test_schema_rejection_implies_metadata_error(
    catalog: CatalogBuilder, name: str, profile: str
) -> None:
    uri, schema = _PROFILES[profile]
    root = _write(catalog, uri)
    _MUTATIONS[name](root)

    assert _schema_error_count(root, schema) > 0, f"the {profile} schema accepts {name!r}"
    report = validate(root, options=_METADATA_ONLY)
    assert report.errors, (
        f"the profile schema rejects {name!r} but the metadata pass reports no error; "
        "a hand rule is missing (see issue #8)"
    )


@pytest.mark.parametrize("profile", sorted(_PROFILES))
@pytest.mark.parametrize("value", [None, "", -1, 1.5, True, [], {}], ids=repr)
@pytest.mark.parametrize("field", ["href", "type", "roles", "file:size", "file:checksum"])
def test_an_asset_field_that_the_schema_rejects_is_a_metadata_error(
    catalog: CatalogBuilder, field: str, value: object, profile: str
) -> None:
    uri, schema = _PROFILES[profile]
    root = _write(catalog, uri)
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["assets"]["data"].__setitem__(field, value),
    )
    errors = validate(root, options=_METADATA_ONLY).errors
    # An error about the field itself, because a bad role also leaves no data asset.
    reported = any(f.json_pointer == f"/assets/data/{field}" for f in errors)
    assert (_schema_error_count(root, schema) > 0, reported) == (True, True)


@pytest.mark.parametrize("profile", sorted(_PROFILES))
def test_conformant_tree_passes_both(catalog: CatalogBuilder, profile: str) -> None:
    """The corpus baseline: unmutated, both oracles agree the tree is clean."""
    uri, schema = _PROFILES[profile]
    root = _write(catalog, uri)
    assert _schema_error_count(root, schema) == 0
    assert validate(root).errors == []
