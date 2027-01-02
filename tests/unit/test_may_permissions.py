"""Permission tests: each builds one form a ``MAY`` permits and asserts an empty report.

The whole report is asserted, so no unrelated rule widens to swallow the permission.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core.model import Finding
from tests.conftest import CatalogBuilder, default_asset, mirror_providers, mutate_json
from tests.property import permitted

pytestmark = pytest.mark.unit

#: Each uncited validator ``MAY``, mapped to the test that proves rashid accepts the permitted form.
#: PTL-PRO-002 and PTL-VIZ-004 cite PORTO-CORE-055 and PORTO-CORE-066 at INFO, so they are absent.
PERMISSION_TESTS: dict[str, str] = {
    "PORTO-CORE-003": "test_catalogs_may_nest_into_sub_catalogs",
    "PORTO-CORE-021": "test_partitioned_collection_may_represent_partitions_as_items",
    "PORTO-CORE-031": "test_non_cloud_native_alternate_may_accompany_the_primary",
    "PORTO-CORE-049": "test_one_organization_may_hold_multiple_roles",
    "PORTO-CORE-050": "test_catalogs_may_declare_providers",
    "PORTO-CORE-052": "test_collection_may_add_the_contacts_extension",
    "PORTO-CORE-056": "test_via_and_canonical_may_point_at_different_targets",
    "PORTO-CORE-079": "test_a_catalog_may_publish_an_alternate_language_tree",
    "PORTO-FMT-013": "test_pmtiles_may_be_registered_as_an_asset_and_a_link",
    "PORTO-FMT-016": "test_large_files_may_be_partitioned",
    "PORTO-FMT-035": "test_converted_source_may_be_retained_alongside_the_parquet",
    "PORTO-ZARR-005": "test_a_zarr_store_may_declare_an_s3_href_beside_the_https_one",
}


def _findings(root: Path) -> list[Finding]:
    """Every finding but the note on absent files. These trees describe files they do not hold."""
    absent = "names no file in the catalog directory"
    return [f for f in validate(root).findings if absent not in f.message]


def _collection_json(root: Path, collection_id: str) -> Path:
    return root / collection_id / "collection.json"


def _roads(catalog: CatalogBuilder) -> Path:
    """One collection, ``roads``, written; returns the root."""
    catalog.collection("roads", title="Road Centerlines")
    return catalog.write()


# --- core.md ---------------------------------------------------------------


def test_catalogs_may_nest_into_sub_catalogs(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-003: catalogs that only organize MAY nest into sub-catalogs."""
    catalog.collection("roads", title="Road Centerlines")
    europe = catalog.subcatalog("europe", title="Europe")
    netherlands = europe.subcatalog("netherlands", title="Netherlands")
    netherlands.collection("buildings", title="Building Footprints")
    assert _findings(catalog.write()) == []


# Partitioned trees name a bucket glob, which the data pass would list.
_METADATA = ValidationOptions(data=False)


def test_partitioned_collection_may_represent_partitions_as_items(
    catalog: CatalogBuilder,
) -> None:
    """PORTO-CORE-021: partitions MAY be items, and equally MAY not be."""
    catalog.collection("roads", title="Road Centerlines").item("roads-noord-holland")
    root = catalog.write()
    mutate_json(_collection_json(root, "roads"), permitted.partition_fields)
    # The glob names a bucket the data pass would list; the permission is metadata.
    with_items = validate(root, options=_METADATA)
    assert with_items.findings == []

    # The same collection without the item: the permission runs both ways, so
    # neither shape may be reported.
    mutate_json(
        _collection_json(root, "roads"),
        lambda data: data.__setitem__(
            "links", [link for link in data["links"] if link.get("rel") != "item"]
        ),
    )
    (root / "roads" / "roads-noord-holland" / "roads-noord-holland.json").unlink()
    (root / "roads" / "roads-noord-holland").rmdir()
    without_items = validate(root, options=_METADATA)
    assert without_items.findings == []


def test_non_cloud_native_alternate_may_accompany_the_primary(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-031: a GeoJSON MAY sit alongside the required GeoParquet."""
    root = _roads(catalog)
    mutate_json(_collection_json(root, "roads"), permitted.geojson_alternate)
    assert _findings(root) == []


def test_one_organization_may_hold_multiple_roles(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-049: one provider MAY be both producer and host."""
    root = _roads(catalog)
    mutate_json(_collection_json(root, "roads"), permitted.one_provider_many_roles)
    assert _findings(root) == []


def test_catalogs_may_declare_providers(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-050: a catalog MAY declare providers of its own."""
    root = _roads(catalog)
    permitted.catalog_providers(root)
    assert _findings(root) == []


def test_collection_may_add_the_contacts_extension(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-052: contacts MAY be added on top of the provider url."""
    root = _roads(catalog)
    mutate_json(_collection_json(root, "roads"), permitted.contacts)
    assert _findings(root) == []


def test_via_and_canonical_may_point_at_different_targets(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-056: via MAY be a human page while canonical is a STAC root."""
    collection = catalog.collection("census", title="Census Tracts")
    collection.overrides["providers"] = mirror_providers()
    collection.overrides["updated"] = "2026-07-01T12:00:00Z"
    catalog.overrides["updated"] = "2026-07-01T12:00:00Z"
    root = catalog.write()
    mutate_json(_collection_json(root, "census"), permitted.mirror_links)
    assert _findings(root) == []


# --- formats.md ------------------------------------------------------------


def test_pmtiles_may_be_registered_as_an_asset_and_a_link(catalog: CatalogBuilder) -> None:
    """PORTO-FMT-013: the pmtiles link and a collection-level asset MAY coexist."""
    catalog.collection("roads", title="Road Centerlines").item("roads-2024")
    root = catalog.write()
    mutate_json(_collection_json(root, "roads"), permitted.pmtiles_asset_and_link)
    assert _findings(root) == []


def test_large_files_may_be_partitioned(catalog: CatalogBuilder) -> None:
    """PORTO-FMT-016: a large file MAY be partitioned."""
    root = _roads(catalog)
    mutate_json(_collection_json(root, "roads"), permitted.partition_fields)
    assert validate(root, options=_METADATA).findings == []


def test_converted_source_may_be_retained_alongside_the_parquet(catalog: CatalogBuilder) -> None:
    """PORTO-FMT-035: a converted CSV MAY be retained with the Parquet primary."""
    catalog.collection(
        "prices",
        title="Property Transaction Prices",
        assets={"data": default_asset()},
        **{"table:columns": [{"name": "year", "type": "int64", "description": "Sale year."}]},
    )
    root = catalog.write()
    mutate_json(_collection_json(root, "prices"), permitted.converted_source)
    assert _findings(root) == []


def test_a_catalog_may_publish_an_alternate_language_tree(catalog: CatalogBuilder) -> None:
    """PORTO-CORE-079: a catalog MAY carry its metadata in more than one language.

    A file walk sees the Language tree as a stray sub-catalog, with links and a duplicate ID owed.
    """
    root = _roads(catalog)
    permitted.language_tree(root)
    assert _findings(root) == []


# --- incubating/zarr.md ----------------------------------------------------


def test_a_zarr_store_may_declare_an_s3_href_beside_the_https_one(
    catalog: CatalogBuilder,
) -> None:
    """PORTO-ZARR-005: an ``s3://`` href MAY sit beside the ``https`` one, as an ``alternate``.

    ``PTL-AST-002`` bans non-https hrefs but reads only each asset's own ``href``, not alternates.
    """
    catalog.collection("temps", title="Daily Temperatures")
    root = catalog.write()
    permitted.zarr_s3_alternate(root)
    assert _findings(root) == []
