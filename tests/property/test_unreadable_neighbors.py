"""A local file that rashid cannot parse adds no error to other objects, except links to it."""

from __future__ import annotations

import json
import posixpath
import tempfile
from pathlib import Path
from urllib.parse import unquote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from rashid_core.model import Finding
from tests.conftest import (
    add_catalog_beside_collection,
    mutate_json,
    nest_items_under_organizing_catalog,
)
from tests.property.permitted import catalog_files, language_tree
from tests.property.strategies import PUBLISHED_BASE, CatalogPlan, catalogs

pytestmark = pytest.mark.integration

#: Contents that are no JSON object. The last one is no UTF-8 text either.
_CONTENTS = [b"", b"{", b"[]", b"null", b'"text"', b'{"id": NaN}', b"[" * 100_000, b"\xff\xfe{}"]


def _errors(root: Path) -> dict[tuple[str, str, str | None, str], Finding]:
    report = validate(root, options=ValidationOptions(data=False))
    return {
        (f.rule_id, f.path, f.json_pointer, f.message): f
        for f in report.findings
        if f.severity is Severity.ERROR
    }


def _names(finding: Finding, root: Path, damaged: str) -> bool:
    """True when the finding is on a link to the damaged file."""
    tokens = (finding.json_pointer or "").split("/")
    if tokens[1:2] != ["links"] or len(tokens) < 3:
        return False
    links = json.loads((root / finding.path).read_text(encoding="utf-8"))["links"]
    href = links[int(tokens[2])]["href"]
    inside = href.removeprefix(PUBLISHED_BASE)
    above = "" if inside != href else posixpath.dirname(finding.path)
    return posixpath.normpath(posixpath.join(above, unquote(inside))) == damaged


@given(
    plan=catalogs(min_items=2),
    number=st.integers(0, 59),
    content=st.sampled_from(_CONTENTS),
    forms=st.sets(st.sampled_from(["organized", "beside", "translated"])),
)
def test_an_unparseable_file_adds_no_error_to_its_neighbors(
    plan: CatalogPlan, number: int, content: bytes, forms: set[str]
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = plan.write(Path(tmp) / "catalog")
        first = plan.collection_dirs(root)[0]
        # Only the items hold the data, and only the collections say which catalog is a mirror.
        mutate_json(first / "collection.json", lambda data: data["assets"].pop("data"))
        for path in catalog_files(root):
            mutate_json(path, lambda data: data.pop("updated"))
        if "organized" in forms:
            nest_items_under_organizing_catalog(root, first)
        if "beside" in forms:
            add_catalog_beside_collection(root, first)
        if "translated" in forms:
            language_tree(root)
        before = _errors(root)
        # Without its root, a run ends at once.
        files = sorted(set(root.rglob("*.json")) - {root / "catalog.json"})
        target = files[number % len(files)]
        damaged = target.relative_to(root).as_posix()
        target.write_bytes(content)
        new = [finding for key, finding in _errors(root).items() if key not in before]
        reported = [finding for finding in new if finding.path == damaged]
        others = [f for f in new if f.path != damaged and not _names(f, root, damaged)]
    assert [finding.rule_id for finding in reported] == ["PTL-GEN-001"]
    assert not others
