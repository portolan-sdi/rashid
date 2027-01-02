"""Each rule fires on a catalog built to break it, and only where the breaker broke it.

Breakers live in ``breakers_core.py``; data and live ones run in ``test_rules_fire_data_live.py``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core.model import Finding
from rashid_core.registry import CHECKS
from rashid_core.report import Report
from tests.conftest import mutate_json, nest_items_under_organizing_catalog
from tests.property import breakers_core, data_live  # noqa: F401 - register
from tests.property.breakers_core import add_assets, aimed_at, spot
from tests.property.permitted import language_tree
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


def _organize_items(root: Path, collection: Path) -> None:
    """Move the items below a catalog in the collection, with the guides that each catalog needs."""
    organizing = nest_items_under_organizing_catalog(root, collection)
    for name in ("AGENTS.md", "README.md"):
        shutil.copy(collection / name, organizing / name)
    guides = _guide_links(collection / "collection.json")
    mutate_json(organizing / "catalog.json", lambda data: data["links"].extend(guides))


def _guide_links(document: Path) -> list[dict[str, Any]]:
    links = json.loads(document.read_text(encoding="utf-8"))["links"]
    return [link for link in links if link["rel"] in {"agents", "describedby"}]


def _contents(tree: Path) -> dict[PurePosixPath, bytes]:
    files = (path for path in tree.rglob("*") if path.is_file())
    return {PurePosixPath(path.relative_to(tree).as_posix()): path.read_bytes() for path in files}


def _unrelated(before: Report, after: Report, damaged: list[PurePosixPath]) -> list[Finding]:
    """The new findings on an object that is neither above nor below a damaged file."""

    def is_apart(finding: Finding) -> bool:
        place = PurePosixPath(finding.path).parent
        return not any(
            place.is_relative_to(file.parent) or file.is_relative_to(place) for file in damaged
        )

    known = {(f.rule_id, f.path, f.json_pointer, f.message) for f in before.findings}
    new = (f for f in after.findings if (f.rule_id, f.path, f.json_pointer, f.message) not in known)
    return [finding for finding in new if is_apart(finding)]


@pytest.mark.parametrize("check_id", _CORE)
@given(
    plan=catalogs(min_items=1),
    number=st.integers(0, 59),
    organized=st.booleans(),
    translated=st.booleans(),
)
def test_the_rule_fires(
    check_id: str, plan: CatalogPlan, number: int, organized: bool, translated: bool
) -> None:
    """The fault is at any object that can have it, and no object apart from it gets a finding."""
    where = SITES[check_id]
    assert where is not None
    with tempfile.TemporaryDirectory() as tmp:
        valid = plan.write(Path(tmp) / "valid" / "catalog")
        add_assets(valid)
        if organized:
            _organize_items(valid, plan.collection_dirs(valid)[0])
        if translated:
            language_tree(valid)
        root = Path(shutil.copytree(valid, Path(tmp) / "broken" / "catalog"))
        with aimed_at(spot(valid, number)):
            expected = Counter(where(valid))
            broken = BREAKERS[check_id](root)
        if not isinstance(broken, Target):
            broken = Target(root, broken or ValidationOptions())
        before = validate(valid, options=_base_options(broken.options))
        after = validate(broken.location, options=broken.options)
        old, new = _contents(valid), _contents(root)
    assert new_sites(check_id, before, after) == expected
    # The catalog above an added directory changed only to link it.
    linked = {file.parent.parent / "catalog.json" for file in new.keys() - old.keys()}
    changed = {file for file in old.keys() | new.keys() if old.get(file) != new.get(file)}
    damaged = [file for file in changed if file not in linked]
    assert not damaged or not _unrelated(before, after, damaged)
