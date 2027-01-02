"""PTL-GEN-002: a complete crawl informs, and a crawl that missed a document warns."""

from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import unquote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from rashid_core.ids import GEN_PARTIAL_TREE
from tests.conftest import findings_for
from tests.property.strategies import CatalogPlan, catalogs
from tests.unit.test_remote import DirFetcher

pytestmark = pytest.mark.integration


@given(st.data(), catalogs(min_items=1), st.sampled_from(["complete", "broken", "capped"]))
def test_only_an_incomplete_crawl_warns(data: st.DataObject, plan: CatalogPlan, crawl: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = plan.write(Path(tmp) / "catalog")
        linked = sorted(
            path.relative_to(root).as_posix()
            for path in root.rglob("*.json")
            if path != root / "catalog.json"
        )
        unread: set[str] = set()
        limit = len(linked) + 1
        if crawl == "broken":
            unread = data.draw(st.sets(st.sampled_from(linked), min_size=1))
        elif crawl == "capped":
            limit = data.draw(st.integers(1, len(linked)))
        fetcher = DirFetcher(root, broken=unread)
        options = ValidationOptions(fetcher=fetcher, max_documents=limit, live=False, data=False)
        report = validate(f"{fetcher.base}catalog.json", options=options)
    note, *gaps = sorted(
        findings_for(report, GEN_PARTIAL_TREE),
        key=lambda finding: finding.severity is not Severity.INFO,
    )
    assert note.severity is Severity.INFO
    assert "following links" in note.message
    assert all(gap.severity is Severity.WARNING for gap in gaps)
    if crawl == "capped":
        assert len(gaps) == 1
    else:
        # Each unread document that the crawl asked for, and no descendant that it never reached.
        asked = {url for url in fetcher.calls if unquote(url.removeprefix(fetcher.base)) in unread}
        named = {gap.message.split(": ")[1] for gap in gaps}
        assert (named, len(gaps)) == (asked, len(asked))
    if crawl == "complete":
        assert report.findings == [note]
