"""The metadata rules show no user name, password, or query of an href, in the text or the JSON."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rashid_core import Report, ValidationOptions, validate
from rashid_core._stac import STRUCTURAL_RELS
from rashid_core.cli import _print_human
from rashid_core.remote import Fetched
from tests.conftest import (
    CatalogBuilder,
    findings_for,
    mutate_json,
    rule_ids,
    write_language_trees,
)

pytestmark = pytest.mark.unit

_RELS = (
    *sorted(STRUCTURAL_RELS),
    "agents",
    "alternate",
    "describedby",
    "icon",
    "latest-version",
    "license",
    "predecessor-version",
    "related",
    "successor-version",
    "version-history",
    "via",
)
_HREFS = st.builds(
    "{}{}?sig=secret{}".format,
    st.sampled_from(
        [
            "./",
            "../",
            "https://user:secret@h.example/",
            "//user:secret@h.example/",
            "\\\\user:secret@h.example/",
            "s3://user:secret@bucket/",
            " https://user:secret@h.example/",
        ]
    ),
    st.sampled_from(
        ["gone.json", "collection.json", "README.md", "AGENTS.md", "a b.tif", "*.parquet", ""]
    ),
    st.sampled_from(["", "#secret", " secret", "&x=https://u:secret@h.example/y"]),
)
_ASSETS = st.fixed_dictionaries(
    {
        "href": _HREFS,
        "roles": st.sampled_from([["data"], ["thumbnail"], ["source"], ["style"]]),
        "type": st.sampled_from(["image/tiff", "image/png", "application/vnd.apache.parquet"]),
        "file:size": st.sampled_from([1, 2]),
        "alternate": st.fixed_dictionaries({"href": _HREFS}).map(lambda entry: {"other": entry}),
    }
)


def _shown(root: Path) -> tuple[Report, str]:
    """The report of the metadata pass, and all that a person or a program reads of it."""
    options = ValidationOptions(structural=False, extensions=False, data=False)
    report = validate(root, options=options)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        _print_human(report, list_all=True)
    return report, text.getvalue() + json.dumps(report.to_dict())


@settings(max_examples=60)
@given(
    links=st.fixed_dictionaries(dict.fromkeys(_RELS, _HREFS)),
    assets=st.lists(_ASSETS, min_size=1, max_size=3),
    glob=_HREFS,
    titled=st.booleans(),
)
def test_no_href_of_a_link_or_an_asset_shows_a_secret(
    links: dict[str, str], assets: list[dict[str, Any]], glob: str, *, titled: bool
) -> None:
    title = {"title": "T"} if titled else {}
    with tempfile.TemporaryDirectory() as tmp:
        builder = CatalogBuilder(Path(tmp) / "c")
        builder.collection("t", **{"partition:glob": glob})
        root = builder.write()

        def add(data: dict[str, Any]) -> None:
            data["links"] += [{"rel": rel, "href": href, **title} for rel, href in links.items()]
            data["assets"] = {f"a{index}": asset for index, asset in enumerate(assets)}

        mutate_json(root / "t" / "collection.json", add)
        report, shown = _shown(root)
    assert "PTL-LNK-006" in rule_ids(report)
    assert "secret" not in shown


def test_each_rule_that_shows_an_href_hides_its_secret(catalog: CatalogBuilder) -> None:
    root = write_language_trees(catalog)
    private = "https://user:secret@h.example/x?sig=secret#secret"
    (root / "roads" / "README.md").write_text(
        "# Roads\n\n[a](./lost.md?sig=secret)\n", encoding="utf-8"
    )

    def add(data: dict[str, Any]) -> None:
        data["links"] = [
            link for link in data["links"] if link["rel"] not in ("agents", "describedby")
        ]
        data["links"] += [
            {"rel": "agents", "href": private, "type": "text/markdown"},
            {"rel": "describedby", "href": "./gone.md?sig=secret", "type": "text/markdown"},
            {"rel": "icon", "href": private, "type": "image/png"},
            {"rel": "latest-version", "href": "./README.md?sig=secret"},
            {"rel": "related", "href": "./gone.csv?sig=secret"},
            {"rel": "via", "href": "./a b?sig=secret"},
        ]
        size = {"href": private, "type": "image/tiff", "roles": ["source"]}
        data["assets"]["one"] = {**size, "file:size": 1}
        data["assets"]["two"] = {**size, "file:size": 2}
        data["assets"]["glob"] = {"href": "./*.parquet?sig=secret", "roles": ["data"]}

    mutate_json(root / "roads" / "collection.json", add)
    child = {"rel": "child", "href": "./ro/catalog.json?sig=secret", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(child))
    report, shown = _shown(root)
    assert rule_ids(report) >= {
        "PTL-LNK-006",
        "PTL-LNK-009",
        "PTL-LNK-010",
        "PTL-TTL-003",
        "PTL-VER-001",
        "PTL-FIL-002",
        "PTL-FIL-003",
        "PTL-FIL-006",
        "PTL-AST-012",
        "PTL-AST-013",
    }
    assert "secret" not in shown


@pytest.mark.parametrize("glob", ["https://user:secret@h.example/*?secret", "ftp://h/*?secret"])
def test_a_partition_glob_hides_its_secret(catalog: CatalogBuilder, glob: str) -> None:
    catalog.collection("roads", **{"partition:glob": glob})
    report, shown = _shown(catalog.write())
    [found] = findings_for(report, "PTL-PRT-002")
    assert found.message.endswith("; a part of it is not shown")
    assert "secret" not in shown


def test_a_root_that_answers_an_error_hides_its_password() -> None:
    class _Busy:
        def get(self, _url: str) -> Fetched:
            return Fetched(503, b"")

    report = validate(
        "https://user:secret@h.example/c/catalog.json",
        options=ValidationOptions(fetcher=_Busy(), live=False),
    )
    shown = json.dumps(report.to_dict())
    assert "503" in shown
    assert "secret" not in shown


@pytest.mark.parametrize("href", ["./a.md?q=a b", "./a b?q=c"])
def test_a_fault_in_the_hidden_part_of_an_href_is_explained(
    catalog: CatalogBuilder, href: str
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    link = {"rel": "related", "href": href}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    report, _ = _shown(root)
    [found] = [f for f in report.findings if "valid IRI reference" in f.message]
    assert found.actual == href.partition("?")[0]
    assert ("the fault is in a part that is not shown" in found.message) is (href == "./a.md?q=a b")
