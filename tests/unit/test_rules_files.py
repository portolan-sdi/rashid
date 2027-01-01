from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rashid_core import validate
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json

pytestmark = pytest.mark.unit


def test_missing_agents_md(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / "AGENTS.md").unlink()
    findings = findings_for(validate(root), "PTL-FIL-001")
    assert [(f.message, f.fix_hint) for f in findings] == [
        (
            "rashid did not find AGENTS.md in the catalog root directory;"
            " every catalog and collection must have one",
            "create AGENTS.md, or make sure that rashid can read it",
        )
    ]


def test_missing_readme_in_nested_collection(catalog: CatalogBuilder) -> None:
    env = catalog.subcatalog("environment")
    env.collection("air-quality")
    root = catalog.write()
    (root / "environment" / "air-quality" / "README.md").unlink()
    findings = findings_for(validate(root), "PTL-FIL-001")
    assert len(findings) == 1
    assert findings[0].path == "environment/air-quality/collection.json"
    assert findings[0].message == (
        "rashid did not find README.md in the collection directory 'environment/air-quality';"
        " every catalog and collection must have one"
    )
    assert findings[0].fix_hint == (
        "create environment/air-quality/README.md, or make sure that rashid can read it"
    )


def test_missing_readme_in_a_subcatalog_names_its_directory(catalog: CatalogBuilder) -> None:
    catalog.subcatalog("environment")
    root = catalog.write()
    (root / "environment" / "README.md").unlink()
    (finding,) = findings_for(validate(root), "PTL-FIL-001")
    assert "README.md in the catalog directory 'environment';" in finding.message


@pytest.mark.parametrize(
    ("rule", "target"), [("PTL-FIL-002", "AGENTS.md"), ("PTL-FIL-003", "README.md")]
)
def test_a_correct_link_to_an_absent_file_asks_for_the_file(
    catalog: CatalogBuilder, rule: str, target: str
) -> None:
    catalog.subcatalog("environment").collection("air-quality")
    root = catalog.write()
    (root / "environment" / "air-quality" / target).unlink()
    report = validate(root)
    (finding,) = findings_for(report, rule)
    path = f"environment/air-quality/{target}"
    assert finding.message.endswith(f"names {path}, which rashid did not find")
    assert finding.fix_hint == f"create {path}, or make sure that rashid can read it"
    assert len(findings_for(report, "PTL-FIL-001")) == 1


def test_a_link_to_a_case_variant_asks_for_a_rename(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "README.md").rename(root / "roads" / "readme.md")
    report = validate(root)
    for rule in ("PTL-FIL-001", "PTL-FIL-003"):
        (finding,) = findings_for(report, rule)
        assert finding.fix_hint == "rename 'roads/readme.md' to 'roads/README.md'"


def test_wrong_case_filename_is_reported(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / "README.md").rename(root / "readme.md")
    findings = findings_for(validate(root), "PTL-FIL-001")
    assert len(findings) == 1
    assert "case-sensitive" in findings[0].message
    assert "readme.md" in findings[0].message


def test_missing_agents_link(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d.__setitem__("links", [link for link in d["links"] if link["rel"] != "agents"]),
    )
    findings = findings_for(validate(root), "PTL-FIL-002")
    assert len(findings) == 1
    assert "missing rel:'agents'" in findings[0].message


def test_agents_link_with_wrong_type(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def set_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "agents":
                link["type"] = "text/plain"

    mutate_json(root / "catalog.json", set_type)
    findings = findings_for(validate(root), "PTL-FIL-002")
    assert len(findings) == 1
    assert "text/markdown" in findings[0].message


def test_agents_link_to_wrong_file(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def retarget(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "agents":
                link["href"] = "./README.md"

    mutate_json(root / "catalog.json", retarget)
    findings = findings_for(validate(root), "PTL-FIL-002")
    assert len(findings) == 1
    assert "does not resolve to the sibling AGENTS.md" in findings[0].message


def test_absolute_agents_href(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def absolutize(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "agents":
                link["href"] = "https://example.org/AGENTS.md"

    mutate_json(root / "catalog.json", absolutize)
    findings = findings_for(validate(root), "PTL-FIL-002")
    assert len(findings) == 1
    assert "relative path" in findings[0].message


def test_missing_readme_link(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d.__setitem__(
            "links", [link for link in d["links"] if link["rel"] != "describedby"]
        ),
    )
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert "missing rel:'describedby'" in findings[0].message
    assert "README.md" in findings[0].message


def test_readme_link_with_wrong_type(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def set_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "describedby":
                link["type"] = "text/plain"

    mutate_json(root / "catalog.json", set_type)
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert "text/markdown" in findings[0].message


def test_readme_link_to_wrong_file(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def retarget(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "describedby":
                link["href"] = "./AGENTS.md"

    mutate_json(root / "catalog.json", retarget)
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert "does not resolve to the sibling README.md" in findings[0].message


def test_absolute_readme_href(catalog: CatalogBuilder) -> None:
    root = catalog.write()

    def absolutize(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "describedby":
                link["href"] = "https://example.org/README.md"

    mutate_json(root / "catalog.json", absolutize)
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert "relative path" in findings[0].message


def _append_link(path: Path, link: dict[str, Any]) -> None:
    mutate_json(path, lambda d: d["links"].append(link))


def test_foreign_describedby_link_alongside_readme_is_ignored(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "data-dictionary.pdf").write_bytes(b"%PDF-1.4\n")
    _append_link(
        root / "roads" / "collection.json",
        {"rel": "describedby", "href": "./data-dictionary.pdf", "type": "application/pdf"},
    )
    assert findings_for(validate(root), "PTL-FIL-003") == []


def test_foreign_agents_link_alongside_agents_md_is_ignored(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "playbook.pdf").write_bytes(b"%PDF-1.4\n")
    _append_link(
        root / "roads" / "collection.json",
        {"rel": "agents", "href": "./playbook.pdf", "type": "application/pdf"},
    )
    assert findings_for(validate(root), "PTL-FIL-002") == []


def test_only_foreign_describedby_link_still_fails(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "data-dictionary.pdf").write_bytes(b"%PDF-1.4\n")

    def replace(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "describedby":
                link["href"] = "./data-dictionary.pdf"
                link["type"] = "application/pdf"

    mutate_json(root / "roads" / "collection.json", replace)
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 2
    assert {finding.json_pointer for finding in findings} == {"/links/3/type", "/links/3/href"}


def test_only_foreign_agents_link_still_fails(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "playbook.pdf").write_bytes(b"%PDF-1.4\n")

    def replace(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "agents":
                link["href"] = "./playbook.pdf"
                link["type"] = "application/pdf"

    mutate_json(root / "roads" / "collection.json", replace)
    findings = findings_for(validate(root), "PTL-FIL-002")
    assert len(findings) == 2
    assert {finding.json_pointer for finding in findings} == {"/links/2/type", "/links/2/href"}


def test_broken_readme_link_is_blamed_over_a_foreign_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "data-dictionary.pdf").write_bytes(b"%PDF-1.4\n")

    def set_type(d: dict) -> None:
        for link in d["links"]:
            if link["rel"] == "describedby":
                link["type"] = "text/plain"

    mutate_json(root / "roads" / "collection.json", set_type)
    _append_link(
        root / "roads" / "collection.json",
        {"rel": "describedby", "href": "./data-dictionary.pdf", "type": "application/pdf"},
    )
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert findings[0].json_pointer == "/links/3/type"
    assert "text/markdown" in findings[0].message


def test_readme_link_on_collection(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d.__setitem__(
            "links", [link for link in d["links"] if link["rel"] != "describedby"]
        ),
    )
    findings = findings_for(validate(root), "PTL-FIL-003")
    assert len(findings) == 1
    assert findings[0].path == "roads/collection.json"


def _readme(root: Path, *parts: str) -> Path:
    path = root
    for part in parts:
        path /= part
    return path / "README.md"


def test_default_readme_content_is_clean(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    report = validate(catalog.write())
    assert findings_for(report, "PTL-FIL-004") == []
    assert findings_for(report, "PTL-FIL-005") == []


def test_empty_readme_is_an_error(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text("   \n", encoding="utf-8")
    findings = findings_for(validate(root), "PTL-FIL-004")
    assert len(findings) == 1
    assert findings[0].message.startswith("roads/README.md is empty")
    assert findings[0].path == "roads/collection.json"


def test_readme_without_heading_is_an_error(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text(
        "Road centerlines. License: CC-BY-4.0. Source: city GIS.\n", encoding="utf-8"
    )
    findings = findings_for(validate(root), "PTL-FIL-004")
    assert len(findings) == 1
    assert findings[0].message.startswith("roads/README.md has no Markdown heading")


_NO_TITLE = [
    "---\nlicense: cc-by-4.0\n---\n\nRoad centerlines.\n",
    "#\nRoad centerlines.\n",
    "# \n\nRoads\n",
    "# ###\n",
    "- Roads\n---\n",
    "1. Roads\n---\n",
    "> Roads\n---\n",
    "#\n---\n",
    "***\n---\n",
    "# \u00a0\n",
    "```yaml\nname: roads\n---\n```\n",
    "~~~\n# Roads\n~~~\n",
    "<!--\n# Roads\n-->\n",
    "    Roads\n---\n",
    "```yaml\n---\nname: roads\n```\n",
]


@pytest.mark.parametrize(
    "text",
    [
        "**Roads**\n===\n",
        "Write `<!--` first.\n\n# Roads\n\n<!-- note -->\n",
        "# #1 road\n",
        "#hash\n---\n",
        "# \u00a0Roads\n",
        "1234567890. Roads\n===\n",
        "\u0661. Roads\n===\n",
        "1.\u00a0Roads\n---\n",
        "Roads\n    and bridges\n===\n",
        "```\nx\n```\nRoads\n---\n",
        "[Roads]: A (draft) dataset\n===\n",
        "- Item\n#\nRoads\n===\n",
        "<div>Intro</div>\n\n# Roads\n",
        "> ```sh\n> echo hello\n> ```\nRoads\n===\n",
    ],
)
def test_a_title_can_start_with_punctuation(catalog: CatalogBuilder, text: str) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text(text, encoding="utf-8")
    assert findings_for(validate(root), "PTL-FIL-004") == []


@pytest.mark.parametrize("text", _NO_TITLE)
def test_an_empty_heading_is_no_title(catalog: CatalogBuilder, text: str) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text(text, encoding="utf-8")
    assert len(findings_for(validate(root), "PTL-FIL-004")) == 1


def test_a_readme_that_is_not_utf8_is_an_error(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_bytes("# Căi ferate\n".encode("utf-16"))
    report = validate(root)
    [finding] = findings_for(report, "PTL-FIL-004")
    assert finding.message == "rashid cannot read roads/README.md as UTF-8 text"
    assert findings_for(report, "PTL-FIL-005") == []


def test_missing_readme_is_not_a_content_finding(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").unlink()
    report = validate(root)
    assert findings_for(report, "PTL-FIL-004") == []
    assert findings_for(report, "PTL-FIL-005") == []
    assert len(findings_for(report, "PTL-FIL-001")) == 1


def test_readme_without_license_mention_is_a_warning(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text(
        "# Roads\n\nCenterlines produced by the city GIS office.\n", encoding="utf-8"
    )
    findings = findings_for(validate(root), "PTL-FIL-005")
    assert len(findings) == 1
    assert findings[0].message == "roads/README.md does not appear to mention the license"
    assert findings[0].severity is Severity.WARNING


def test_readme_without_provenance_mention_is_a_warning(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    _readme(root, "roads").write_text(
        "# Roads\n\nCenterlines for the metro area. License: CC-BY-4.0.\n", encoding="utf-8"
    )
    findings = findings_for(validate(root), "PTL-FIL-005")
    assert len(findings) == 1
    assert findings[0].message == (
        "roads/README.md does not appear to mention the data's provenance"
    )


def test_catalog_readme_sections_are_not_graded(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    # An organizing catalog's README describes structure, not licensing.
    (root / "README.md").write_text("# Demo Catalog\n\nThematic groupings.\n", encoding="utf-8")
    report = validate(root)
    assert findings_for(report, "PTL-FIL-004") == []
    assert findings_for(report, "PTL-FIL-005") == []
