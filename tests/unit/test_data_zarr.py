"""The incubating Zarr profile checks, run through the real data pass over metadata-only stores.

``pyramid`` and ``flat`` in ``tests/fixtures/zarr-stores`` conform; others break what they name.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core._href import store_member_href
from rashid_core._media import COG_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data.reader import LocalOnlyReader, Locator
from rashid_core.data.zarr import check_zarr
from rashid_core.ids import (
    ZAR_ASSET,
    ZAR_AXIS_ORDER,
    ZAR_CHUNK_SIZE,
    ZAR_CODECS,
    ZAR_CONVENTIONS,
    ZAR_CRS,
    ZAR_DISPLAY_RANGE,
    ZAR_LAYOUT_FIELDS,
    ZAR_LEVEL_STEP,
    ZAR_NODATA,
    ZAR_NONSPATIAL_CHUNK,
    ZAR_PYRAMID,
    ZAR_READ_AMPLIFICATION,
    ZAR_ROW_MAJOR,
    ZAR_SHARD_SPAN,
    ZAR_STORE_VERSION,
    ZAR_TRANSFORM,
    ZAR_VARIABLES,
)
from rashid_core.model import Severity
from rashid_core.registry import CHECKS, is_incubating
from rashid_core.report import Report
from tests.conftest import CatalogBuilder, default_asset, thumbnail_asset

pytestmark = pytest.mark.unit

STORES = Path(__file__).resolve().parents[1] / "fixtures" / "zarr-stores"

ZARR_MEDIA_TYPE = "application/vnd.zarr; version=3"


#: A conforming asset for the ``flat`` and ``pyramid`` stores: one band named after the variable,
#: with the statistics and no-data value the display-range and no-data rules ask for.
def zarr_asset(**overrides: Any) -> dict[str, Any]:
    asset: dict[str, Any] = {
        "href": "./data.zarr",
        "type": ZARR_MEDIA_TYPE,
        "title": "Air temperature",
        "description": "Daily air temperature as a Zarr v3 store",
        "roles": ["data"],
        "bands": [
            {
                "name": "temp",
                "description": "Air temperature",
                "data_type": "float32",
                "nodata": -9999,
                "statistics": {"minimum": -50.0, "maximum": 50.0},
            }
        ],
    }
    asset.update(overrides)
    return asset


_PNG = b"\x89PNG\r\n\x1a\n"
_PNG_MULTIHASH = "1220" + hashlib.sha256(_PNG).hexdigest()
_THUMBNAIL = {**thumbnail_asset(), "file:size": len(_PNG), "file:checksum": _PNG_MULTIHASH}


def write_store(
    catalog: CatalogBuilder, store: str, *, asset: dict[str, Any] | None = None
) -> Path:
    """Write a catalog whose one collection publishes ``store`` as its data asset."""
    catalog.collection(
        "temps",
        title="Daily Temperatures",
        assets={"data": asset or zarr_asset(), "thumbnail": _THUMBNAIL},
    )
    root = catalog.write()
    (root / "temps" / "thumbnail.png").write_bytes(_PNG)
    shutil.copytree(STORES / store, root / "temps" / "data.zarr")
    return root


def zarr_report(root: Path) -> Report:
    """Validate ``root`` with only the passes the Zarr checks need."""
    return validate(
        root,
        options=ValidationOptions(rules=(), structural=False, extensions=False),
    )


def zarr_findings(root: Path) -> dict[str, str]:
    """Every Zarr finding, as check id -> message, for one catalog."""
    report = zarr_report(root)
    return {f.rule_id: f.message for f in report.findings if is_incubating(f.rule_id)}


# --- the conforming pair ---------------------------------------------------


@pytest.mark.parametrize("store", ["pyramid", "flat"])
def test_a_conforming_store_reports_nothing(catalog: CatalogBuilder, store: str) -> None:
    assert zarr_findings(write_store(catalog, store)) == {}


def test_a_conforming_catalog_passes_every_pass(catalog: CatalogBuilder) -> None:
    """The whole validator accepts the store, not just the Zarr checks.

    A store is a key prefix with no ``file:size`` or checksum, so only ``PTL-AST-003`` warns.
    """
    report = validate(write_store(catalog, "pyramid"))
    assert {f.rule_id for f in report.findings} == {"PTL-AST-003"}


def test_a_catalog_without_a_zarr_asset_reports_no_zarr_finding(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads").item("seg1")
    assert zarr_findings(catalog.write()) == {}


# --- store and asset -------------------------------------------------------


def test_a_zarr_v2_store_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "zarr-v2"))[ZAR_STORE_VERSION]
    assert "zarr_format 2" in message


def test_a_store_with_no_metadata_at_all_cannot_be_judged(catalog: CatalogBuilder) -> None:
    """A store rashid cannot open yields one INFO, and no grid or chunk verdict."""
    root = write_store(catalog, "flat")
    (root / "temps" / "data.zarr" / "zarr.json").unlink()
    report = zarr_report(root)
    findings = [f for f in report.findings if is_incubating(f.rule_id)]
    assert [(f.rule_id, f.severity) for f in findings] == [(ZAR_STORE_VERSION, Severity.INFO)]


def test_a_media_type_without_the_version_parameter_is_reported(
    catalog: CatalogBuilder,
) -> None:
    asset = zarr_asset(type="application/vnd.zarr")
    message = zarr_findings(write_store(catalog, "flat", asset=asset))[ZAR_ASSET]
    assert "version None" in message


@pytest.mark.parametrize(
    "media_type",
    [
        "application/vnd.zarr; version=3",
        "application/vnd.zarr;version=3",
        "application/vnd.zarr; version=3; profile=multiscales",
        "application/vnd.zarr; profile=multiscales; version=3",
        'application/vnd.zarr; version="3"',
    ],
)
def test_the_version_parameter_is_read_whatever_its_spelling(
    catalog: CatalogBuilder, media_type: str
) -> None:
    asset = zarr_asset(type=media_type)
    assert ZAR_ASSET not in zarr_findings(write_store(catalog, "flat", asset=asset))


def test_an_href_naming_an_array_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "array-root"))[ZAR_ASSET]
    assert "must name a group" in message


# --- conventions -----------------------------------------------------------


def test_undeclared_conventions_are_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "no-conventions"))[ZAR_CONVENTIONS]
    assert "spatial, proj" in message


def test_a_pyramid_without_the_multiscales_convention_is_reported(
    catalog: CatalogBuilder,
) -> None:
    """A store that needs a pyramid must declare the convention that defines one."""
    message = zarr_findings(write_store(catalog, "no-pyramid"))[ZAR_CONVENTIONS]
    assert "multiscales" in message


def test_a_malformed_convention_field_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "malformed-conventions"))[ZAR_CONVENTIONS]
    assert "spatial:transform is not six numbers" in message


# --- grid ------------------------------------------------------------------


def test_a_missing_spatial_transform_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "no-transform"))[ZAR_TRANSFORM]
    assert "no affine spatial:transform" in message


def test_spatial_axes_that_are_not_last_are_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "axis-order"))[ZAR_AXIS_ORDER]
    assert "['y', 'x', 'band']" in message


def test_a_transpose_codec_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "transposed"))[ZAR_ROW_MAJOR]
    assert "not stored row-major" in message


# --- coordinate reference system -------------------------------------------


def test_a_store_with_no_crs_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "no-crs"))[ZAR_CRS]
    assert "neither proj:code nor proj:projjson" in message


def test_projjson_without_a_code_is_information(catalog: CatalogBuilder) -> None:
    report = zarr_report(write_store(catalog, "projjson-only"))
    crs = [f for f in report.findings if f.rule_id == ZAR_CRS]
    assert [f.severity for f in crs] == [Severity.INFO]


def test_proj_on_the_parent_group_satisfies_the_store(catalog: CatalogBuilder) -> None:
    assert ZAR_CRS not in zarr_findings(write_store(catalog, "group-proj"))


def test_proj_two_groups_above_the_array_does_not_reach_it(catalog: CatalogBuilder) -> None:
    """The proj convention inherits to direct child arrays only."""
    assert ZAR_CRS in zarr_findings(write_store(catalog, "grandparent-proj"))


# --- overviews -------------------------------------------------------------


def test_a_wide_store_without_a_pyramid_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "no-pyramid"))[ZAR_PYRAMID]
    assert "16 chunks" in message
    assert "declares no multiscale pyramid" in message


def test_a_pyramid_whose_coarsest_level_is_too_wide_is_reported(
    catalog: CatalogBuilder,
) -> None:
    message = zarr_findings(write_store(catalog, "coarse-pyramid"))[ZAR_PYRAMID]
    assert "coarsest level needs 16 chunks" in message


def test_layout_entries_without_the_spatial_fields_are_reported(
    catalog: CatalogBuilder,
) -> None:
    message = zarr_findings(write_store(catalog, "layout-fields"))[ZAR_LAYOUT_FIELDS]
    assert "0, 1" in message


def test_levels_that_step_by_three_are_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "step-three"))[ZAR_LEVEL_STEP]
    assert "0->1" in message


# --- variables -------------------------------------------------------------


def test_two_variables_without_cube_variables_are_reported(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(bands=[{"name": "temp"}, {"name": "prec"}])
    message = zarr_findings(write_store(catalog, "two-variables", asset=asset))[ZAR_VARIABLES]
    assert "prec, temp" in message


def test_two_variables_with_cube_variables_are_accepted(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(
        bands=[{"name": "temp"}, {"name": "prec"}],
        **{
            "cube:variables": {
                "temp": {"dimensions": ["y", "x"], "type": "data"},
                "prec": {"dimensions": ["y", "x"], "type": "data"},
            }
        },
    )
    assert ZAR_VARIABLES not in zarr_findings(write_store(catalog, "two-variables", asset=asset))


# --- display range and no data ---------------------------------------------


def test_a_band_without_statistics_or_a_rescale_is_reported(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(bands=[{"name": "temp", "nodata": -9999}])
    message = zarr_findings(write_store(catalog, "flat", asset=asset))[ZAR_DISPLAY_RANGE]
    assert "no display range" in message


def test_a_renders_rescale_supplies_the_display_range(catalog: CatalogBuilder) -> None:
    """Any renders entry counts: the render extension cannot name one variable."""
    catalog.collection(
        "temps",
        title="Daily Temperatures",
        assets={
            "data": zarr_asset(bands=[{"name": "temp", "nodata": -9999}]),
            "thumbnail": thumbnail_asset(),
        },
        renders={"default": {"assets": ["data"], "rescale": [[-50, 50]]}},
    )
    root = catalog.write()
    shutil.copytree(STORES / "flat", root / "temps" / "data.zarr")
    assert ZAR_DISPLAY_RANGE not in zarr_findings(root)


def test_an_eight_bit_store_with_a_band_axis_of_four_is_exempt(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(bands=[{"name": "rgba", "data_type": "uint8", "nodata": 0}])
    assert ZAR_DISPLAY_RANGE not in zarr_findings(write_store(catalog, "rgba", asset=asset))


def test_a_band_without_nodata_is_reported(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(bands=[{"name": "temp", "statistics": {"minimum": 0, "maximum": 1}}])
    message = zarr_findings(write_store(catalog, "flat", asset=asset))[ZAR_NODATA]
    assert "no nodata" in message


def test_an_alpha_band_stands_in_for_nodata(catalog: CatalogBuilder) -> None:
    asset = zarr_asset(
        bands=[
            {"name": "temp", "statistics": {"minimum": 0, "maximum": 1}},
            {"name": "alpha", "data_type": "uint8"},
        ]
    )
    assert ZAR_NODATA not in zarr_findings(write_store(catalog, "flat", asset=asset))


# --- chunking --------------------------------------------------------------


def test_a_store_that_reads_sixteen_samples_per_sample_is_reported(
    catalog: CatalogBuilder,
) -> None:
    findings = zarr_findings(write_store(catalog, "time-chunked"))
    assert "16 samples" in findings[ZAR_READ_AMPLIFICATION]
    assert "['time']" in findings[ZAR_NONSPATIAL_CHUNK]


def test_a_non_spatial_chunk_within_the_ceiling_is_only_a_chunking_remark(
    catalog: CatalogBuilder,
) -> None:
    findings = zarr_findings(write_store(catalog, "time-chunked-four"))
    assert ZAR_READ_AMPLIFICATION not in findings
    assert ZAR_NONSPATIAL_CHUNK in findings


def test_chunks_below_the_floor_are_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "small-chunks"))[ZAR_CHUNK_SIZE]
    assert "'y': 64" in message


def test_a_shard_larger_than_a_chunk_is_permitted(catalog: CatalogBuilder) -> None:
    """PORTO-ZARR-024: only the inner chunk is judged against the sample range."""
    assert ZAR_CHUNK_SIZE not in zarr_findings(write_store(catalog, "big-shard"))


def test_a_shard_spanning_sixteen_timesteps_is_reported(catalog: CatalogBuilder) -> None:
    findings = zarr_findings(write_store(catalog, "wide-shard"))
    assert "16 samples" in findings[ZAR_SHARD_SPAN]
    assert ZAR_READ_AMPLIFICATION not in findings  # the inner chunk spans one timestep


def test_a_codec_without_a_javascript_implementation_is_reported(
    catalog: CatalogBuilder,
) -> None:
    message = zarr_findings(write_store(catalog, "unsupported-codec"))[ZAR_CODECS]
    assert "zfpy" in message


# --- the incubating cap -----------------------------------------------------


def test_no_zarr_check_declares_an_error() -> None:
    incubating = [info for info in CHECKS.values() if is_incubating(info.id)]
    assert incubating
    assert all(info.severity is not Severity.ERROR for info in incubating)


def test_a_broken_store_never_fails_the_catalog(catalog: CatalogBuilder) -> None:
    """Every requirement of the profile is incubating, so none can fail a run."""
    report = validate(write_store(catalog, "zarr-v2"))
    assert report.passed
    assert ZAR_STORE_VERSION in {f.rule_id for f in report.warnings}


def test_a_remote_store_is_left_unread_in_local_scope(catalog: CatalogBuilder) -> None:
    """``--data-scope local`` reads the catalog's own files and nothing else.

    Store reads use the pass's asset reader, so no request leaves and the store is unreachable.
    """
    asset = zarr_asset(href="https://data.example.org/temps.zarr")
    catalog.collection(
        "temps",
        title="Daily Temperatures",
        assets={"data": asset, "thumbnail": thumbnail_asset()},
    )
    report = validate(
        catalog.write(),
        options=ValidationOptions(
            rules=(),
            structural=False,
            extensions=False,
            data_reader_factory=LocalOnlyReader,
        ),
    )
    findings = [f for f in report.findings if is_incubating(f.rule_id)]
    assert [(f.rule_id, f.severity) for f in findings] == [(ZAR_STORE_VERSION, Severity.INFO)]
    assert "not reachable" in findings[0].message


# --- defects found in review ------------------------------------------------


def test_a_non_finite_layout_shape_does_not_abort_the_data_pass(
    catalog: CatalogBuilder,
) -> None:
    """A shape that overflows to infinity must not raise out of the pass.

    ``1e999`` parses as infinity and ``int(inf)`` raises; an escape abandons every later object.
    """
    report = zarr_report(write_store(catalog, "non-finite-shape"))
    assert [f.rule_id for f in report.findings if f.rule_id == "PTL-DAT-000"] == []


def test_a_broken_store_does_not_hide_a_later_object(catalog: CatalogBuilder) -> None:
    """An error after the broken store is still reported.

    Collections run in path order, so a store raising in ``a-temps`` must not silence ``z-temps``.
    """
    bad = zarr_asset(**{"file:size": 1})
    catalog.collection(
        "a-temps",
        title="Daily Temperatures A",
        assets={"data": bad, "thumbnail": thumbnail_asset()},
    )
    catalog.collection(
        "z-temps",
        title="Daily Temperatures Z",
        assets={"data": default_asset(), "thumbnail": thumbnail_asset()},
    )
    root = catalog.write()
    shutil.copytree(STORES / "non-finite-shape", root / "a-temps" / "data.zarr")
    (root / "z-temps" / "data.parquet").write_bytes(b"PAR1not-really-parquet")
    report = zarr_report(root)
    assert "PTL-DAT-002" in {f.rule_id for f in report.findings}


def test_an_array_without_dimension_names_is_still_renderable(
    catalog: CatalogBuilder,
) -> None:
    """``dimension_names`` is optional in Zarr v3, so its absence hides nothing.

    The store breaks the chunk-size and transform rules, which must fire with no named axis.
    """
    findings = zarr_findings(write_store(catalog, "unnamed-dimensions"))
    assert ZAR_CHUNK_SIZE in findings
    assert ZAR_TRANSFORM in findings


def test_two_dimensional_coordinate_arrays_are_not_data_variables(
    catalog: CatalogBuilder,
) -> None:
    """A curvilinear store names its coordinates as 2-D arrays over the same axes.

    An axis test alone reads ``lat`` and ``lon`` as data variables, giving three where there is one.
    """
    asset = zarr_asset(
        bands=[{"name": "z", "nodata": -9999, "statistics": {"minimum": 0, "maximum": 1}}]
    )
    findings = zarr_findings(write_store(catalog, "curvilinear", asset=asset))
    assert ZAR_VARIABLES not in findings
    assert ZAR_DISPLAY_RANGE not in findings
    assert ZAR_NODATA not in findings


def test_a_cube_variable_that_is_not_data_is_not_a_data_variable(
    catalog: CatalogBuilder,
) -> None:
    """``cube:variables`` types a coordinate variable as such; respect it."""
    asset = zarr_asset(
        bands=[{"name": "z", "nodata": -9999, "statistics": {"minimum": 0, "maximum": 1}}],
        **{
            "cube:variables": {
                "z": {"dimensions": ["y", "x"], "type": "data"},
                "lat": {"dimensions": ["y", "x"], "type": "auxiliary"},
                "lon": {"dimensions": ["y", "x"], "type": "auxiliary"},
            }
        },
    )
    assert ZAR_NODATA not in zarr_findings(write_store(catalog, "curvilinear", asset=asset))


def test_repeated_spatial_dimensions_are_malformed(catalog: CatalogBuilder) -> None:
    """One name cannot be both the Y and the X axis."""
    message = zarr_findings(write_store(catalog, "duplicate-dimensions"))[ZAR_CONVENTIONS]
    assert "spatial:dimensions" in message


def test_an_identity_transpose_codec_is_accepted(catalog: CatalogBuilder) -> None:
    assert ZAR_ROW_MAJOR not in zarr_findings(write_store(catalog, "identity-transpose"))


def test_a_transpose_inside_the_sharding_codec_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "sharded-transpose"))[ZAR_ROW_MAJOR]
    assert "[1, 0]" in message


def test_a_transform_type_that_is_not_affine_is_reported(catalog: CatalogBuilder) -> None:
    message = zarr_findings(write_store(catalog, "transform-type"))[ZAR_TRANSFORM]
    assert "'rpc'" in message


def test_a_layout_entry_without_an_asset_is_reported(catalog: CatalogBuilder) -> None:
    """A level that names no group is a layout defect, not a level to drop."""
    message = zarr_findings(write_store(catalog, "layout-without-asset"))[ZAR_LAYOUT_FIELDS]
    assert "names no asset" in message


def test_the_eight_bit_exemption_applies_to_one_array_only(catalog: CatalogBuilder) -> None:
    """A uint8 RGBA array beside a float32 array exempts only itself."""
    asset = zarr_asset(
        bands=[{"name": "rgba", "data_type": "uint8", "nodata": 0}, {"name": "temp", "nodata": -1}],
        **{
            "cube:variables": {
                "rgba": {"dimensions": ["y", "x", "band"], "type": "data"},
                "temp": {"dimensions": ["y", "x"], "type": "data"},
            }
        },
    )
    message = zarr_findings(write_store(catalog, "mixed-sample-types", asset=asset))[
        ZAR_DISPLAY_RANGE
    ]
    assert "temp" in message
    assert "rgba" not in message


def test_axes_named_only_by_the_convention_measure_the_levels(
    catalog: CatalogBuilder,
) -> None:
    """A store whose axes have no well-known spelling is still measurable."""
    assert zarr_findings(write_store(catalog, "named-axes-only")) == {}


def test_levels_that_halve_by_a_ceiling_division_are_accepted(
    catalog: CatalogBuilder,
) -> None:
    """2050 -> 1025 -> 513 halves exactly, within the rounding a shape forces."""
    assert ZAR_LEVEL_STEP not in zarr_findings(write_store(catalog, "ceiling-steps"))


def test_a_store_larger_than_the_document_budget_says_so(catalog: CatalogBuilder) -> None:
    """A store rashid read only part of cannot be judged in full, and says so.

    With no consolidated metadata each variable costs a request, and there are more than the budget.
    """
    bands = [{"name": f"v{index:03d}"} for index in range(80)]
    asset = zarr_asset(bands=bands)
    report = zarr_report(write_store(catalog, "flat", asset=asset))
    partial = [f for f in report.findings if f.rule_id == ZAR_STORE_VERSION]
    assert [f.severity for f in partial] == [Severity.INFO]
    assert "part of the store" in partial[0].message


def test_a_signed_store_url_keeps_its_query_string() -> None:
    """A member href must carry the signature the store href was given."""
    assert (
        store_member_href("https://host/x.zarr?sig=abc&exp=1", "zarr.json")
        == "https://host/x.zarr/zarr.json?sig=abc&exp=1"
    )
    assert store_member_href("https://host/x.zarr/?sig=abc", "0/temp") == (
        "https://host/x.zarr/0/temp?sig=abc"
    )


# --- the profile's 2026-11 revision -----------------------------------------


def test_bare_shuffle_and_delta_no_longer_qualify(catalog: CatalogBuilder) -> None:
    """The allow-list names the Zarr v3 spellings, numcodecs.shuffle and friends."""
    message = zarr_findings(write_store(catalog, "v2-filter-names"))[ZAR_CODECS]
    assert "delta, shuffle" in message


def test_the_numcodecs_spellings_qualify(catalog: CatalogBuilder) -> None:
    assert ZAR_CODECS not in zarr_findings(write_store(catalog, "numcodecs-filters"))


def test_a_band_dimension_may_chunk_wider_than_one(catalog: CatalogBuilder) -> None:
    """A band dimension holds the bands of one image, so chunking it is right."""
    asset = zarr_asset(bands=[{"name": "rgba", "data_type": "uint8"}])
    assert ZAR_NONSPATIAL_CHUNK not in zarr_findings(write_store(catalog, "rgba", asset=asset))


def test_a_band_dimension_still_counts_toward_the_sample_bound(
    catalog: CatalogBuilder,
) -> None:
    """The exemption is from the chunk-length SHOULD, not from the 8-sample MUST."""
    asset = zarr_asset(bands=[{"name": "wide", "data_type": "uint8"}])
    findings = zarr_findings(write_store(catalog, "wide-band", asset=asset))
    assert ZAR_NONSPATIAL_CHUNK not in findings
    assert "16 samples" in findings[ZAR_READ_AMPLIFICATION]


def test_a_four_band_variable_carries_an_alpha_band(catalog: CatalogBuilder) -> None:
    """The fourth band of a four-band variable is the alpha band."""
    asset = zarr_asset(bands=[{"name": "rgba", "data_type": "uint8"}])
    assert ZAR_NODATA not in zarr_findings(write_store(catalog, "rgba", asset=asset))


def test_a_three_band_variable_carries_no_alpha_band(catalog: CatalogBuilder) -> None:
    """Three bands are colour alone, so the no-data rule still binds."""
    asset = zarr_asset(bands=[{"name": "rgb", "data_type": "uint8"}])
    assert ZAR_NODATA in zarr_findings(write_store(catalog, "rgb", asset=asset))


def test_four_bands_entries_of_one_variable_carry_an_alpha_band(catalog: CatalogBuilder) -> None:
    """The fourth band of a four-band variable is its alpha band."""
    asset = zarr_asset(
        bands=[{"name": f"temp[band={band}]"} for band in ("red", "green", "blue", "alpha2")],
        **{"cube:variables": {"temp": {"dimensions": ["y", "x"], "type": "data"}}},
    )
    assert ZAR_NODATA not in zarr_findings(write_store(catalog, "flat", asset=asset))


def test_four_bands_entries_of_other_variables_carry_no_alpha_band(
    catalog: CatalogBuilder,
) -> None:
    """Four entries across four variables do not give ``temp`` an alpha band."""
    asset = zarr_asset(
        bands=[{"name": "temp"}, {"name": "b"}, {"name": "c"}, {"name": "d"}],
        **{"cube:variables": {"temp": {"dimensions": ["y", "x"], "type": "data"}}},
    )
    assert ZAR_NODATA in zarr_findings(write_store(catalog, "flat", asset=asset))


def test_an_axis_of_exactly_256_samples_keeps_the_chunk_floor(
    catalog: CatalogBuilder,
) -> None:
    """The waiver is for an axis *shorter* than 256, so 256 itself is bound."""
    message = zarr_findings(write_store(catalog, "axis-256"))[ZAR_CHUNK_SIZE]
    assert "'y': 128" in message


def test_a_convention_named_but_not_identified_does_not_count(
    catalog: CatalogBuilder,
) -> None:
    """The profile says a convention is identified by its UUID."""
    message = zarr_findings(write_store(catalog, "named-conventions"))[ZAR_CONVENTIONS]
    assert "spatial, proj" in message


@pytest.mark.parametrize(
    "media_type",
    ["application/vnd+zarr", "application/x-zarr", "application/zarr"],
)
def test_a_misspelled_zarr_media_type_still_triggers_the_checks(
    catalog: CatalogBuilder, media_type: str
) -> None:
    """A variant type names a store, and the store is checked and the type named."""
    asset = zarr_asset(type=media_type)
    findings = zarr_findings(write_store(catalog, "no-pyramid", asset=asset))
    assert ZAR_PYRAMID in findings
    assert "application/vnd.zarr; version=3" in findings[ZAR_ASSET]


def test_a_typeless_data_asset_with_a_zarr_href_triggers_the_checks(
    catalog: CatalogBuilder,
) -> None:
    asset = {"href": "./data.zarr", "roles": ["data"], "bands": zarr_asset()["bands"]}
    findings = zarr_findings(write_store(catalog, "no-pyramid", asset=asset))
    assert ZAR_PYRAMID in findings
    assert ZAR_ASSET in findings


def test_an_icechunk_asset_is_not_a_zarr_store_asset(catalog: CatalogBuilder) -> None:
    """Icechunk is its own format; the profile's media type does not name it."""
    asset = zarr_asset(href="./data.icechunk", type="application/x-icechunk")
    assert zarr_findings(write_store(catalog, "no-pyramid", asset=asset)) == {}


@pytest.mark.parametrize(
    "asset",
    [
        {"href": "./data.zarr.zip", "type": "application/zip", "roles": ["data"]},
        {"href": "./scene.tif", "type": COG_MEDIA_TYPE, "roles": ["data"]},
        {"href": "./data.parquet", "type": "application/vnd.apache.parquet", "roles": ["data"]},
    ],
)
def test_a_non_zarr_asset_is_never_treated_as_a_store(
    catalog: CatalogBuilder, asset: dict[str, Any]
) -> None:
    catalog.collection(
        "temps",
        title="Daily Temperatures",
        assets={"data": asset, "thumbnail": thumbnail_asset()},
    )
    assert zarr_findings(catalog.write()) == {}


def test_a_store_asset_needs_no_file_checksum(catalog: CatalogBuilder) -> None:
    """The profile's Size and checksum section exempts a store from the recommendation."""
    asset = zarr_asset(**{"file:size": 4096})
    report = validate(write_store(catalog, "pyramid", asset=asset))
    assert [f.message for f in report.findings if f.rule_id == "PTL-AST-003"] == []


def test_a_store_asset_still_needs_a_file_size(catalog: CatalogBuilder) -> None:
    """file:size is the total bytes of the store, so it is still asked for."""
    report = validate(write_store(catalog, "pyramid"))
    messages = [f.message for f in report.findings if f.rule_id == "PTL-AST-003"]
    assert messages == ["asset 'data' has no file:size"]


class _RecordingReader:
    """Records the hrefs a check asks for and serves nothing."""

    def __init__(self) -> None:
        self.hrefs: list[str] = []

    def locate(self, node: Node, href: str) -> Locator | None:
        self.hrefs.append(href)
        return None

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        self.hrefs.append(href)
        return None


@pytest.mark.parametrize(
    ("alternate", "expected"),
    [
        ({"https": {"href": "https://data.example.org/temps.zarr"}}, "https://data.example.org"),
        (None, "s3://example-bucket"),
    ],
)
def test_a_store_on_another_scheme_is_read_through_its_https_alternate(
    catalog: CatalogBuilder, alternate: dict[str, Any] | None, expected: str
) -> None:
    """PORTO-CORE-087: a client reads an s3 store through its https alternate."""
    asset = zarr_asset(href="s3://example-bucket/temps.zarr")
    if alternate is not None:
        asset["alternate"] = alternate
    root = write_store(catalog, "pyramid", asset=asset)
    graph = CatalogGraph.load(root)
    node = next(iter(graph.iter("collection")))
    reader = _RecordingReader()
    check_zarr(node, key="data", asset=asset, reader=reader)
    assert reader.hrefs
    assert all(href.startswith(expected) for href in reader.hrefs)


# --- review follow-ups -------------------------------------------------------


def test_a_store_with_no_discoverable_variable_says_the_array_checks_did_not_run(
    catalog: CatalogBuilder,
) -> None:
    """No consolidated metadata and no declared name leave no array to check.

    ``temp`` declares no nodata, so a silent pass would hide a real defect.
    """
    report = zarr_report(write_store(catalog, "flat", asset=zarr_asset(bands=[])))
    info = [f for f in report.findings if f.rule_id == ZAR_STORE_VERSION]
    assert [f.severity for f in info] == [Severity.INFO]
    assert "per-array checks did not run" in info[0].message


def test_a_store_with_a_declared_variable_runs_the_array_checks(
    catalog: CatalogBuilder,
) -> None:
    findings = zarr_findings(write_store(catalog, "flat"))
    assert ZAR_STORE_VERSION not in findings


def _local_store(catalog: CatalogBuilder, files: dict[str, str]) -> Path:
    """A catalog whose store directory holds exactly ``files``."""
    catalog.collection("temps", title="Daily Temperatures", assets={"data": zarr_asset()})
    root = catalog.write()
    store = root / "temps" / "data.zarr"
    store.mkdir()
    for name, text in files.items():
        (store / name).parent.mkdir(parents=True, exist_ok=True)
        (store / name).write_text(text)
    return root


def test_a_local_zarr_v2_store_is_reported_as_not_v3(catalog: CatalogBuilder) -> None:
    """A v2 store on disk gets the answer a remote 404 gets: it is not v3."""
    root = _local_store(
        catalog,
        {
            ".zgroup": '{"zarr_format": 2}',
            "temp/.zarray": '{"zarr_format": 2, "shape": [8, 8], "chunks": [8, 8]}',
        },
    )
    report = zarr_report(root)
    finding = next(f for f in report.findings if f.rule_id == ZAR_STORE_VERSION)
    assert finding.severity is Severity.WARNING
    assert "not a Zarr v3 store" in finding.message


def test_a_local_store_with_no_metadata_at_all_is_not_judged(catalog: CatalogBuilder) -> None:
    root = _local_store(catalog, {"temp/c/0/0": "bytes"})
    report = zarr_report(root)
    finding = next(f for f in report.findings if f.rule_id == ZAR_STORE_VERSION)
    assert finding.severity is Severity.INFO
    assert "did not run" in finding.message
    # The store is there, so its message must not say that rashid could not reach it.
    assert "no zarr.json on disk at the store root" in finding.message
    assert "reachable" not in finding.message


def test_a_store_at_the_catalog_root_is_looked_in(catalog: CatalogBuilder) -> None:
    catalog.collection("temps", title="Daily Temperatures", assets={"data": zarr_asset(href="../")})
    (finding,) = (
        f for f in zarr_report(catalog.write()).findings if f.rule_id == ZAR_STORE_VERSION
    )
    assert "no zarr.json on disk" in finding.message


def test_a_store_outside_the_catalog_is_not_called_empty(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path / "catalog")
    asset = zarr_asset(href="../../shared/data.zarr")
    catalog.collection("temps", title="Daily Temperatures", assets={"data": asset})
    shutil.copytree(STORES / "flat", tmp_path / "shared" / "data.zarr")
    findings = zarr_report(catalog.write()).findings
    (finding,) = (f for f in findings if f.rule_id == ZAR_STORE_VERSION)
    assert "not reachable" in finding.message


def _one_level_layout(catalog: CatalogBuilder, drop: str | None) -> Path:
    """The pyramid store with its layout cut to the finest entry, less ``drop``."""
    root = write_store(catalog, "pyramid")
    metadata = root / "temps" / "data.zarr" / "zarr.json"
    data = json.loads(metadata.read_text())
    entry = data["attributes"]["multiscales"]["layout"][0]
    if drop is not None:
        del entry[drop]
    data["attributes"]["multiscales"]["layout"] = [entry]
    metadata.write_text(json.dumps(data))
    return root


@pytest.mark.parametrize("field", ["spatial:shape", "spatial:transform"])
def test_a_one_entry_layout_missing_a_field_is_reported(
    catalog: CatalogBuilder, field: str
) -> None:
    """PORTO-ZARR-013 binds each layout entry, so one entry is enough."""
    findings = zarr_findings(_one_level_layout(catalog, field))
    assert "spatial:transform and spatial:shape" in findings[ZAR_LAYOUT_FIELDS]


def test_a_one_entry_layout_missing_its_asset_is_reported(catalog: CatalogBuilder) -> None:
    findings = zarr_findings(_one_level_layout(catalog, "asset"))
    assert "names no asset" in findings[ZAR_LAYOUT_FIELDS]


def test_a_complete_one_entry_layout_is_accepted(catalog: CatalogBuilder) -> None:
    findings = zarr_findings(_one_level_layout(catalog, None))
    assert ZAR_LAYOUT_FIELDS not in findings
    assert ZAR_LEVEL_STEP not in findings
