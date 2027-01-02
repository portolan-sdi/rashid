from __future__ import annotations

import pytest

from rashid_core import validate
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json

pytestmark = pytest.mark.unit


def test_no_providers(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(root / "roads" / "collection.json", lambda d: d.pop("providers"))
    report = validate(root)
    assert len(findings_for(report, "PTL-PRV-001")) == 1
    # PRV-002/003 stay silent instead of cascading
    assert findings_for(report, "PTL-PRV-002") == []
    assert findings_for(report, "PTL-PRV-003") == []


def test_no_producer_role(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[{"name": "Demo Org", "roles": ["host"], "url": "https://example.org"}],
    )
    findings = findings_for(validate(catalog.write()), "PTL-PRV-001")
    assert len(findings) == 1
    assert "producer" in findings[0].message


def test_zero_hosts(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[{"name": "Demo Org", "roles": ["producer"], "url": "https://example.org"}],
    )
    findings = findings_for(validate(catalog.write()), "PTL-PRV-002")
    assert len(findings) == 1
    assert "found 0" in findings[0].message


def test_two_hosts(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[
            {"name": "A", "roles": ["producer", "host"], "url": "https://a.example.org"},
            {"name": "B", "roles": ["host"], "url": "https://b.example.org"},
        ],
    )
    findings = findings_for(validate(catalog.write()), "PTL-PRV-002")
    assert len(findings) == 1
    assert "found 2" in findings[0].message


def test_host_not_last(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[
            {"name": "Host Org", "roles": ["host"], "url": "https://h.example.org"},
            {"name": "Maker Org", "roles": ["producer"]},
        ],
    )
    findings = findings_for(validate(catalog.write()), "PTL-PRV-002")
    assert len(findings) == 1
    assert "last element" in findings[0].message


def test_host_without_contact(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[{"name": "Demo Org", "roles": ["producer", "host"]}],
    )
    findings = findings_for(validate(catalog.write()), "PTL-PRV-003")
    assert len(findings) == 1
    assert "neither a url nor an email" in findings[0].message


def test_host_with_email_only_passes(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        providers=[{"name": "Demo Org", "roles": ["producer", "host"], "email": "gis@example.org"}],
    )
    assert findings_for(validate(catalog.write()), "PTL-PRV-003") == []


def test_a_list_of_providers_in_one_name_is_one_warning(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "fields",
        providers=[
            {"name": "Maker Org", "roles": ["producer"]},
            {
                "name": "Agency <https://a.example.org>, Institute <https://i.example.org>",
                "roles": ["host"],
                "url": "https://a.example.org",
            },
        ],
    )
    (finding,) = findings_for(validate(catalog.write()), "PTL-PRV-004")
    assert finding.severity is Severity.WARNING
    assert finding.json_pointer == "/providers/1/name"
    assert "the name of provider 2 holds" in finding.message


@pytest.mark.parametrize("name", ["USDA > NRCS > NGCE", "A -> B", "Hack<>Lab"])
def test_a_lone_angle_bracket_is_part_of_a_name(catalog: CatalogBuilder, name: str) -> None:
    provider = {"name": name, "roles": ["producer", "host"], "url": "https://a.example.org"}
    catalog.collection("fields", providers=[provider])
    assert findings_for(validate(catalog.write()), "PTL-PRV-004") == []


def test_markdown_in_a_provider_description_is_clean(catalog: CatalogBuilder) -> None:
    """STAC lets a provider description use CommonMark, where ``<url>`` is a link."""
    catalog.collection(
        "fields",
        providers=[
            {
                "name": "Agency",
                "description": "See <https://a.example.org> for the data.",
                "roles": ["producer", "host"],
                "url": "https://a.example.org",
            }
        ],
    )
    assert findings_for(validate(catalog.write()), "PTL-PRV-004") == []
