"""Every data and live check fires on a valid catalog broken to violate it.

Only findings that the valid base lacks count, and each must be where the breaker broke the catalog.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")
pytest.importorskip("rio_cogeo")

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from rashid_core import validate
from rashid_core.model import Severity
from rashid_core.registry import CHECKS
from rashid_core.report import Report
from tests.conftest import resolve_pointer
from tests.property.data_live import (
    Spec,
    TreeProber,
    catalog_specs,
    live_options,
    load,
    write_catalog,
)
from tests.property.registry import BREAKERS, SITES, Target, new_sites

pytestmark = pytest.mark.integration

STAGES = ("data", "live")
CHECK_IDS = sorted(check_id for check_id, info in CHECKS.items() if info.stage in STAGES)

# Each example writes real assets and validates twice; ten examples per check stay fast.
_EXAMPLES = settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


def _valid_report(root: Path, full_scan: bool = False) -> Report:
    """The data pass, and the live pass against a host that serves the tree correctly."""
    options = live_options(TreeProber(root), data=True)
    return validate(root, options=replace(options, full_scan=full_scan))


@_EXAMPLES
@given(specs=catalog_specs(), full_scan=st.booleans())
def test_base_catalogs_are_valid(specs: list[Spec], full_scan: bool) -> None:
    """No data or live check finds more than a note in a base catalog."""
    with TemporaryDirectory() as tmp:
        report = _valid_report(write_catalog(Path(tmp) / "catalog", specs), full_scan)
    faults = [
        f"{f.rule_id} {f.path} {f.message}"
        for f in report.findings
        if CHECKS[f.rule_id].stage in STAGES and f.severity is not Severity.INFO
    ]
    assert faults == []


@pytest.mark.parametrize("check_id", [c for c in CHECK_IDS if c in BREAKERS])
@_EXAMPLES
@given(specs=catalog_specs())
def test_rule_fires(check_id: str, specs: list[Spec]) -> None:
    where = SITES[check_id]
    with TemporaryDirectory() as tmp:
        root = write_catalog(Path(tmp) / "catalog", specs)
        # Naming the sites adds a collection of the kind the breaker needs, so it comes first.
        expected = Counter(where(root)) if where is not None else None
        before = _valid_report(root)
        options = BREAKERS[check_id](root)
        assert not isinstance(options, Target), "data and live breakers validate the root"
        found = new_sites(check_id, before, validate(root, options=options))
        if expected is not None:
            assert found == expected
            return
        assert found, f"{check_id} reports nothing the valid catalog did not already have"
        for site in found:
            resolve_pointer(load(root / site.path), site.pointer or "")
