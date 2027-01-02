"""Each rule fires on a catalog built to break it, and only where the breaker broke it.

Breakers live in ``breakers_core.py``; data and live ones run in ``test_rules_fire_data_live.py``.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from hypothesis import given

from rashid_core import ValidationOptions, validate
from rashid_core.registry import CHECKS
from tests.property import breakers_core, data_live  # noqa: F401 - register the breakers
from tests.property.registry import BREAKERS, SITES, UNBREAKABLE, Target, new_sites
from tests.property.strategies import CatalogPlan, catalogs

pytestmark = pytest.mark.integration

_CORE = sorted(c for c in BREAKERS if CHECKS[c].stage not in {"data", "live"})


def test_every_check_has_a_breaker_or_a_reason() -> None:
    assert set(BREAKERS) | set(UNBREAKABLE) == set(CHECKS)
    assert not set(BREAKERS) & set(UNBREAKABLE)
    assert all(reason.strip() for reason in UNBREAKABLE.values())


def test_only_a_host_fault_has_no_expected_site() -> None:
    assert {CHECKS[c].stage for c, where in SITES.items() if where is None} == {"live"}


def _base_options(broken: ValidationOptions) -> ValidationOptions:
    """The passes ``broken`` runs, without the validators and maps that can be the fault itself."""
    return replace(
        ValidationOptions(), schema=broken.schema, data=broken.data, extensions=broken.extensions
    )


@pytest.mark.parametrize("check_id", _CORE)
@given(plan=catalogs(min_items=1))
def test_the_rule_fires(check_id: str, plan: CatalogPlan) -> None:
    where = SITES[check_id]
    assert where is not None
    with tempfile.TemporaryDirectory() as tmp:
        valid = plan.write(Path(tmp) / "valid" / "catalog")
        root = plan.write(Path(tmp) / "broken" / "catalog")
        expected = Counter(where(valid))
        broken = BREAKERS[check_id](root)
        if not isinstance(broken, Target):
            broken = Target(root, broken or ValidationOptions())
        before = validate(valid, options=_base_options(broken.options))
        after = validate(broken.location, options=broken.options)
    assert new_sites(check_id, before, after) == expected
