"""Placeholder band statistics in the metadata (PTL-DAT-028)."""

from __future__ import annotations

import sys
from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder, findings_for

pytestmark = pytest.mark.unit

_MAX = sys.float_info.max
_PLACEHOLDER = {"minimum": _MAX, "maximum": -_MAX, "mean": 0, "stddev": 0}
_REAL = {"minimum": 3, "maximum": 250, "mean": 98.1, "stddev": 20.5}


def _band(statistics: object) -> dict[str, Any]:
    return {"name": "b", "statistics": statistics}


def _findings(catalog: CatalogBuilder, **asset: Any) -> list[Finding]:
    entry = {"href": "./d.tif", "type": "image/tiff", "roles": ["data"], **asset}
    catalog.collection("roads", assets={}).item("part", assets={"data": entry})
    return _run(catalog)


def _run(catalog: CatalogBuilder) -> list[Finding]:
    report = validate(catalog.write(), options=ValidationOptions(extensions=False, data=False))
    return findings_for(report, "PTL-DAT-028")


@pytest.mark.parametrize("field", ["bands", "raster:bands"])
def test_each_band_with_placeholders_gets_an_error(catalog: CatalogBuilder, field: str) -> None:
    bands = [_band(_PLACEHOLDER), _band(_REAL), _band(_PLACEHOLDER)]
    findings = _findings(catalog, **{field: bands})
    assert [f.json_pointer for f in findings] == [
        f"/assets/data/{field}/{index}/statistics" for index in (0, 2)
    ]
    assert {f.severity for f in findings} == {Severity.ERROR}
    assert findings[0].message.startswith("asset 'data' band 1 has placeholder statistics")
    assert findings[0].actual == {"minimum": _MAX, "maximum": -_MAX}


@pytest.mark.parametrize(
    "statistics",
    [
        _REAL,
        {"minimum": 0, "maximum": 0, "mean": 0, "stddev": 0},
        # A band with a nodata value of -DBL_MAX or DBL_MAX that the exporter counted.
        {"minimum": -_MAX, "maximum": 12.5},
        {"minimum": 0.5, "maximum": _MAX},
        {"mean": 0, "stddev": 0},
        {"minimum": str(_MAX)},
        {"minimum": None, "maximum": True},
        None,
        [],
    ],
)
def test_other_statistics_pass(catalog: CatalogBuilder, statistics: object) -> None:
    assert _findings(catalog, bands=[_band(statistics)]) == []


@pytest.mark.parametrize(
    "statistics", [{"minimum": _MAX}, {"maximum": -_MAX}, {"minimum": 10**400}]
)
def test_one_placeholder_is_enough(catalog: CatalogBuilder, statistics: dict[str, Any]) -> None:
    assert len(_findings(catalog, bands=[_band(statistics)])) == 1


def test_an_asset_can_have_statistics_without_bands(catalog: CatalogBuilder) -> None:
    (finding,) = _findings(catalog, statistics=_PLACEHOLDER)
    assert finding.json_pointer == "/assets/data/statistics"


@pytest.mark.parametrize("roles", [["source"], ["data", "source"]])
def test_a_source_original_is_not_checked(catalog: CatalogBuilder, roles: list[str]) -> None:
    """PTL-DAT-009 does not check the statistics in such a file either."""
    scan = {"roles": roles, "bands": [_band(_PLACEHOLDER)]}
    catalog.collection("roads", assets={}, item_assets={"scan": scan}).item(
        "part", assets={"scan": {"href": "./d.tif", "type": "image/tiff", **scan}}
    )
    assert _run(catalog) == []


def test_shared_bands_are_read_too(catalog: CatalogBuilder) -> None:
    fields: dict[str, Any] = {
        "bands": [_band(_PLACEHOLDER), 3],
        "item_assets": {"scan": {"raster:bands": [_band(_PLACEHOLDER)]}, "bad": 1},
        # Roles in the summaries are those of the items, which can have other assets too.
        "summaries": {"bands": [_band(_PLACEHOLDER)], "roles": ["source"]},
    }
    properties = {"datetime": "2024-01-01T00:00:00Z", "bands": [_band(_PLACEHOLDER)]}
    catalog.collection("roads", assets={}, **fields).item("part", assets={}, properties=properties)
    assert sorted(f.json_pointer or "" for f in _run(catalog)) == [
        "/bands/0/statistics",
        "/item_assets/scan/raster:bands/0/statistics",
        "/properties/bands/0/statistics",
        "/summaries/bands/0/statistics",
    ]


def test_an_infinite_value_keeps_the_report_valid_json(catalog: CatalogBuilder) -> None:
    """``1e309`` in a JSON document is infinity in Python, and the word ``Infinity`` is no JSON."""
    bands = [_band({"minimum": "1e309", "maximum": ["1e309"]})]
    entry = {"href": "./d.tif", "type": "image/tiff", "roles": ["data"], "bands": bands}
    catalog.collection("roads", assets={}).item("part", assets={"data": entry})
    item = catalog.write() / "roads" / "part" / "part.json"
    item.write_text(item.read_text(encoding="utf-8").replace('"1e309"', "1e309"), encoding="utf-8")
    report = validate(catalog.root, options=ValidationOptions(extensions=False, data=False))
    (finding,) = findings_for(report, "PTL-DAT-028")
    assert finding.actual == {"minimum": "inf", "maximum": "[inf]"}
