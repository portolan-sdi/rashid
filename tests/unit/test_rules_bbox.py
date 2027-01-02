from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from tests.conftest import CatalogBuilder, findings_for, mutate_json

pytestmark = pytest.mark.unit

# These trees describe files that they do not hold.
_METADATA = ValidationOptions(data=False)


def _set_collection_bbox(root: Path, bbox: list[Any]) -> None:
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["extent"]["spatial"].__setitem__("bbox", [bbox]),
    )


def test_longitude_out_of_range(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, 190.0, 52.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "east longitude 190.0" in findings[0].message


def test_south_greater_than_north(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 52.0, 6.0, 50.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "south" in findings[0].message


def test_sentinel_value(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [-1.7976931348623157e308, 50.0, 6.0, 52.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "sentinel" in findings[0].message


@pytest.mark.parametrize("value", [10**400, -(10**400)], ids=["positive", "negative"])
def test_an_integer_past_the_largest_float_is_a_sentinel(
    catalog: CatalogBuilder, value: int
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, value, 52.0])
    findings = validate(root, options=_METADATA).findings
    assert [(f.rule_id, f.json_pointer, f.actual) for f in findings] == [
        ("PTL-BBX-001", "/extent/spatial/bbox/0", value)
    ]
    assert "effectively-infinite sentinel value" in findings[0].message


def test_a_number_past_the_float_range(catalog: CatalogBuilder) -> None:
    """JSON allows 1e400, and Python reads it as infinity."""
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [-77.25, 50.0, 6.0, 52.0])
    path = root / "roads" / "collection.json"
    text = path.read_text(encoding="utf-8").replace("-77.25", "1e400")
    path.write_text(text, encoding="utf-8")
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "NaN or infinite" in findings[0].message


def test_literal_infinity_in_item_bbox(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("roads-2024")
    root = catalog.write()
    mutate_json(
        root / "roads" / "roads-2024" / "roads-2024.json",
        lambda d: d.__setitem__("bbox", [4.0, 50.0, float("inf"), 52.0]),
    )
    [finding] = findings_for(validate(root), "PTL-GEN-001")
    assert finding.path == "roads/roads-2024/roads-2024.json"
    assert "Infinity is not valid JSON" in finding.message


def test_antimeridian_crossing_passes(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [170.0, -10.0, -170.0, 10.0])
    assert findings_for(validate(root), "PTL-BBX-001") == []


def test_3d_bbox_passes(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, 0.0, 6.0, 52.0, 3500.0])
    assert findings_for(validate(root), "PTL-BBX-001") == []


def test_3d_bbox_inverted_elevation(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, 3500.0, 6.0, 52.0, 0.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "elevation" in findings[0].message


def test_3d_bbox_inverted_elevation_past_the_float_precision(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, 2**53 + 1, 6.0, 52.0, 2**53])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert [f.actual for f in findings] == [[2**53 + 1, 2**53]]


def test_wrong_length_bbox(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, 50.0, 6.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "4 or 6 numbers" in findings[0].message


def test_non_numeric_bbox_value(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _set_collection_bbox(root, [4.0, "50", 6.0, 52.0])
    findings = findings_for(validate(root), "PTL-BBX-001")
    assert len(findings) == 1
    assert "non-numeric" in findings[0].message
