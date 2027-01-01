"""``proj:epsg`` at the root of a collection that declares Projection v2 (PTL-DAT-029)."""

from __future__ import annotations

from typing import Any

import pytest

from rashid_core import ValidationOptions, validate
from rashid_core.model import Finding, Severity
from tests.conftest import PORTOLAN_URI, CatalogBuilder, findings_for

pytestmark = pytest.mark.unit

_V2 = "https://stac-extensions.github.io/projection/v2.0.0/schema.json"
_V1 = "https://stac-extensions.github.io/projection/v1.2.0/schema.json"


def _findings(catalog: CatalogBuilder, uris: object, **fields: Any) -> list[Finding]:
    catalog.collection("roads", stac_extensions=uris, **fields)
    report = validate(catalog.write(), options=ValidationOptions(extensions=False, data=False))
    return findings_for(report, "PTL-DAT-029")


@pytest.mark.parametrize(
    ("fields", "hint"),
    [
        ({"proj:epsg": 28992}, 'replace proj:epsg with "proj:code": "EPSG:28992"'),
        ({"proj:epsg": 28992.0}, 'replace proj:epsg with "proj:code": "EPSG:28992"'),
        ({"proj:epsg": None}, "replace proj:epsg with proj:code, the code of the CRS or null"),
        ({"proj:epsg": 0}, "replace proj:epsg with proj:code, the code of the CRS or null"),
        ({"proj:epsg": 1, "proj:projjson": {}}, "remove proj:epsg, and make sure that proj:proj"),
    ],
)
def test_proj_epsg_under_projection_v2_warns(
    catalog: CatalogBuilder, fields: dict[str, Any], hint: str
) -> None:
    (finding,) = _findings(catalog, [PORTOLAN_URI, _V2], **fields)
    assert finding.severity is Severity.WARNING
    assert (finding.path, finding.json_pointer) == ("roads/collection.json", "/proj:epsg")
    assert (finding.fix_hint or "").startswith(hint)


@pytest.mark.parametrize(
    ("uris", "field"),
    [
        ([PORTOLAN_URI, _V1], "proj:epsg"),
        ([PORTOLAN_URI, _V1, _V2], "proj:epsg"),
        ([PORTOLAN_URI], "proj:epsg"),
        ([PORTOLAN_URI, _V2], "proj:code"),
        ("not a list", "proj:epsg"),
        ([PORTOLAN_URI, 7], "proj:epsg"),
        ([PORTOLAN_URI, _V2.replace("/v2.0.0", "")], "proj:epsg"),
    ],
)
def test_other_declarations_give_no_finding(
    catalog: CatalogBuilder, uris: object, field: str
) -> None:
    assert _findings(catalog, uris, **{field: 28992}) == []


@pytest.mark.parametrize(
    ("versions", "count"), [(["v0.9.0"], 0), (["v01.0.0"], 0), (["v1.02.0", "v2.0.0"], 1)]
)
def test_only_a_valid_later_version_removes_the_field(
    catalog: CatalogBuilder, versions: list[str], count: int
) -> None:
    uris = [_V2.replace("v2.0.0", version) for version in versions]
    assert len(_findings(catalog, [PORTOLAN_URI, *uris], **{"proj:epsg": 28992})) == count
