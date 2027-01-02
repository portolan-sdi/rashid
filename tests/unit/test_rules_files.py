from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from rashid_core import validate
from rashid_core._guides import declared_paths, is_declared
from rashid_core.catalog import CatalogGraph
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, findings_for, mutate_json

pytestmark = pytest.mark.unit

_SITE = "https://data.example.org/cat/"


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


_GUIDE = """# Roads

License: CC-BY-4.0. Source: city GIS.

- [data](./data.parquet), [tiles](roads.pmtiles), and [all parts](parts/)
- [docs](../docs), [top](#roads), and [site](https://example.org/gone.md)
- [hidden](../.github/CONTRIBUTING.md)

{}
"""


def test_a_glob_or_a_link_with_many_levels_takes_little_memory(catalog: CatalogBuilder) -> None:
    deep = "a/" * 3000
    catalog.collection("roads", **{"partition:glob": f"./{deep}*.parquet"})
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda data: data["links"].append({"rel": "about", "href": f"./b/{deep}x.html"}),
    )
    declared = declared_paths(CatalogGraph.load(root))
    assert not is_declared(PurePosixPath("gone.md"), declared)
    assert is_declared(PurePosixPath("roads", deep, "x.parquet"), declared)
    assert len(declared.paths) + sum(map(len, declared.patterns.values())) < 1000


def _guide(catalog: CatalogBuilder, text: str) -> Path:
    catalog.collection("roads", **{"partition:glob": "./parts/p?.parquet"})
    root = catalog.write()
    base = "https://data.example.org/cat/"
    links = [
        {"rel": "self", "href": f"{base}catalog.json", "type": "application/json"},
        {"rel": "about", "href": f"{base}roads/copy.parquet"},
    ]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    (root / "docs").mkdir()
    (root / "docs" / "a b.md").write_text("Text.", encoding="utf-8")
    (root / "roads" / "b[1].md").write_text("Text.", encoding="utf-8")
    link = {"rel": "pmtiles", "href": "./roads.pmtiles", "type": "application/vnd.pmtiles"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    _readme(root, "roads").write_text(_GUIDE.format(text), encoding="utf-8")
    return root


_OK: dict[str, str] = {
    "space": "[a](../docs/a%20b.md#top)",
    "angle": "[a](<../docs/a b.md>)",
    "code": "`[a](gone.md)`",
    "root": "[home](../) and [here](./)",
    "encoded-root": "[home](%2E%2E/)",
    "glob": "[part](parts/p1.parquet)",
    "glob-directory": "[parts](parts/)",
    "declared": "[tiles](roads.pmtiles)",
    "published": "[copy](copy.parquet)",
    "interval": "The interval (0, 1](inclusive)",
    "definition-in-prose": "[note]:\nSee [home](../) again",
    "quoted-fence": "> ~~~\n> [a](gone.md)\n> ~~~",
    "fence-in-item": "- ~~~md\n  [a](gone.md)\n  ~~~",
    "code-on-two-lines": "A `tick\n[a](gone.md)` here",
    "code-after-a-blank-line-with-spaces": "A ` tick\n  \nThe code `[a](gone.md)` here",
    "quoted-raw-html": "> <pre>\n> [a](gone.md)\n> </pre>",
    "raw-html-in-an-item": "- <pre>\n  [a](gone.md)\n  </pre>",
    "escaped-brackets-in-a-target": "[a](b\\[1\\].md)",
    "deep-parentheses": "[a](gone(v2(final(1))).png)",
    "escaped-label": "\\[a](gone.md) and \\[a\\](gone.md)",
    "code-between-a-label-and-prose": "[label]`example`(gone.md)",
    "code-that-ends-in-a-backslash": "`C:\\` and `[a](gone.md)`",
    "raw-html": "<pre>\n[a](gone.md)\n</pre>",
    "brackets-in-a-name": "[a](b[1].md)",
    "declared-directory": "[a](parts)",
}
_BROKEN: dict[str, tuple[str, str, int]] = {
    "plain": ("[a](gone.md)", "gone.md", 9),
    "not-the-glob": ("[part](parts/2025.csv)", "parts/2025.csv", 9),
    "below-the-glob": ("[part](parts/x/p1.parquet)", "parts/x/p1.parquet", 9),
    "after-an-interval": ("The interval (0, 1] has [a](gone.md)", "gone.md", 9),
    "definition": ("[a]: ../docs/gone.md", "../docs/gone.md", 9),
    "definition-after-a-titled-one": ('[a]: README.md "Home"\n[b]: gone.md', "gone.md", 10),
    "definition-on-two-lines": ("[a]:\n  gone.md", "gone.md", 9),
    "signed": ("[a](gone.md?sig=x)", "gone.md", 9),
    "twice": ("Two\n[a](gone.md) [b](gone.md#b) [c](gone.md?c)", "gone.md", 10),
    "outside": ("[a](../../x.md)", "../../x.md", 9),
    "after-a-comment-with-a-fence": ("<!--\n~~~\n-->\n[a](gone.md)", "gone.md", 12),
    "definition-after-another": ("[b]: ./README.md\n[a]: gone.md", "gone.md", 10),
    "definition-after-a-heading": ("## Links\n[a]: gone.md", "gone.md", 10),
    "after-a-quote-in-an-item": ("- > ~~~\n  > x\n\n[a](gone.md)", "gone.md", 12),
    "after-an-html-block": ("<details>\n<summary>x</summary>\n\n[a](gone.md)", "gone.md", 12),
    "between-code-spans": ("`C:\\` [a](gone.md) `b`", "gone.md", 9),
    "escaped-tick": ("\\` [a](gone.md) `", "gone.md", 9),
    "after-raw-html": ("<pre>\n\n</pre>\n[a](gone.md)", "gone.md", 12),
    "label-on-two-lines": ("[road\nmap](gone.md)", "gone.md", 10),
    "long-dotfile": (f"[a](.{'x' * 400})", f".{'x' * 400}", 9),
    "dotfile": ("[a](.env.example)", ".env.example", 9),
    "after-a-fence-in-an-item": ("- ~~~md\n  x\n  ~~~\n\n[a](gone.md)", "gone.md", 13),
    "paragraph-in-an-item": ("- Text\n\n    [a](gone.md)", "gone.md", 11),
}


@pytest.mark.parametrize("link", _OK.values(), ids=_OK)
def test_a_guide_link_that_resolves(catalog: CatalogBuilder, link: str) -> None:
    assert findings_for(validate(_guide(catalog, link)), "PTL-FIL-006") == []


@pytest.mark.parametrize(("link", "href", "line"), _BROKEN.values(), ids=_BROKEN)
def test_a_broken_guide_link(catalog: CatalogBuilder, link: str, href: str, line: int) -> None:
    [finding] = findings_for(validate(_guide(catalog, link)), "PTL-FIL-006")
    assert finding.severity is Severity.WARNING
    assert finding.message == f"roads/README.md: 1 link names no file in the catalog: '{href}'"
    assert finding.data == {"links": [{"href": href, "line": line}]}


_KEY = "example/catalog/roads/parts"


@pytest.mark.parametrize(
    ("glob", "link", "broken"),
    [
        (f"gs://{_KEY}/*.parquet", "parts/a.parquet", False),
        (f"s3://{_KEY}/*.parquet", "parts/a.parquet", False),
        (f"s3://{_KEY}/*.parquet", "parts/", False),
        (f"s3://{_KEY}/k=*/*.parquet", "parts/k=1/", False),
        (f"s3://{_KEY}/k=*/*.parquet", "parts/k=1/a.parquet", False),
        (f"s3://{_KEY}/**", "parts/k=1/", False),
        (f"s3://{_KEY}/**/*.parquet", "parts/a/b/c.parquet", False),
        (f"s3://{_KEY}/**/*.parquet", "parts/a.parquet", False),
        (f"s3://{_KEY}/**/*.parquet", "parts/k=1/", False),
        (f"s3://{_KEY}/**/*.parquet", "parts/k=1/a.csv", True),
        (f"s3://{_KEY}/*/*.parquet", "parts/k/gone.csv", True),
        (f"s3://{_KEY}/*.parquet", "parts/k/a.parquet", True),
        (f"s3://{_KEY}/2025/*.parquet", "parts/", False),
        (f"s3://{_KEY}/*.parquet", "parts/a.csv", True),
        (f"s3://{_KEY}/*.parquet", "a.parquet", True),
        ("s3://example/other/parts/*.parquet", "parts/a.parquet", True),
        ("s3://roads/parts/*.parquet", "parts/a.parquet", True),
        ("s3://[", "parts/a.parquet", True),
        ("./parts/k=*/*.parquet", "parts/k=1/", False),
        ("./parts/k=*/*.parquet", "parts/k=1", False),
    ],
)
def test_a_partition_glob_covers_its_files_and_directories(
    catalog: CatalogBuilder, glob: str, link: str, *, broken: bool
) -> None:
    catalog.collection("roads", **{"partition:glob": glob})
    root = catalog.write()
    _readme(root, "roads").write_text(f"# Roads\n[a]({link})", encoding="utf-8")
    assert len(findings_for(validate(root), "PTL-FIL-006")) == broken


@pytest.mark.parametrize("glob", ["./parts/*.parquet", "s3://b/roads[1]/parts/*.parquet"])
def test_the_directory_of_a_glob_is_no_pattern(catalog: CatalogBuilder, glob: str) -> None:
    catalog.collection("roads[1]", **{"partition:glob": glob})
    root = catalog.write()
    text = "# Roads\n[a](parts/a.parquet) [b](../roads1/parts/a.parquet)"
    _readme(root, "roads[1]").write_text(text, encoding="utf-8")
    [finding] = findings_for(validate(root), "PTL-FIL-006")
    assert finding.message.endswith(
        "1 link names no file in the catalog: '../roads1/parts/a.parquet'"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
def test_a_guide_link_to_a_symlink_needs_its_target(tmp_path: Path) -> None:
    (tmp_path / "logo.png").write_bytes(b"")
    links = "![a](logo.png) ![b](../docs/b.png) [c](gone.md)"
    root = _guide(CatalogBuilder(tmp_path / "catalog"), links)
    (root / "roads" / "logo.png").symlink_to("../../logo.png")
    (root / "docs" / "b.png").symlink_to("a b.md")
    (root / "roads" / "gone.md").symlink_to("nothing.md")
    [finding] = findings_for(validate(root), "PTL-FIL-006")
    assert finding.message.endswith("1 link names no file in the catalog: 'gone.md'")


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
def test_a_guide_that_is_a_symlink_is_read(tmp_path: Path) -> None:
    (tmp_path / "shared.md").write_text("# Roads\n[a](gone.md)", encoding="utf-8")
    root = CatalogBuilder(tmp_path / "catalog").write()
    (root / "AGENTS.md").unlink()
    (root / "AGENTS.md").symlink_to(tmp_path / "shared.md")
    [finding] = findings_for(validate(root), "PTL-FIL-006")
    assert finding.message.startswith("AGENTS.md: 1 link")


@pytest.mark.parametrize(
    ("asset", "guide"),
    [
        ({"href": "./data.zarr", "type": "application/vnd.zarr"}, "./data.zarr/"),
        ({"href": "./data.zarr/", "type": "application/vnd.zarr"}, "./data.zarr"),
        ({"href": "./tiles/."}, "./tiles/"),
        ({"href": "s3://b/a.csv", "alternate": {"web": {"href": "./a.csv"}}}, "./a.csv"),
        ({"href": "s3://b/a.csv", "alternate": {"web": {"href": f"{_SITE}roads/a.csv"}}}, "a.csv"),
    ],
)
def test_an_asset_declares_each_place_of_its_data(
    catalog: CatalogBuilder, asset: dict[str, Any], guide: str
) -> None:
    catalog.collection("roads", assets={"data": {"roles": ["data"], **asset}})
    root = catalog.write()
    claim = {"rel": "self", "href": f"{_SITE}catalog.json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(claim))
    _readme(root, "roads").write_text(f"# Roads\n\n[a]({guide})\n", encoding="utf-8")
    assert findings_for(validate(root), "PTL-FIL-006") == []


def test_a_target_with_two_queries_keeps_its_place(catalog: CatalogBuilder) -> None:
    root = _guide(catalog, "[a](a.md?1) [b](b.md) [a](a.md?2)")
    [finding] = findings_for(validate(root), "PTL-FIL-006")
    assert finding.message.endswith("'a.md', 'b.md'")


def test_the_broken_links_of_a_guide_give_one_finding(catalog: CatalogBuilder) -> None:
    root = _guide(catalog, "\n".join(f"[a]({name}.md)" for name in "dcbae"))
    (root / "roads" / "AGENTS.md").write_text("# Roads\n[a](x.md) [b](y.md)", encoding="utf-8")
    agents, readme = findings_for(validate(root), "PTL-FIL-006")
    assert agents.message == "roads/AGENTS.md: 2 links name no file in the catalog: 'x.md', 'y.md'"
    assert readme.message == (
        "roads/README.md: 5 links name no file in the catalog: 'd.md', 'c.md', 'b.md', and 2 more"
    )
    assert readme.data is not None
    assert [link["line"] for link in readme.data["links"]] == [9, 10, 11, 12, 13]


def test_a_guide_link_with_the_wrong_case_gets_the_name(catalog: CatalogBuilder) -> None:
    root = _guide(catalog, "[a](../docs/A%20b.md)")
    [finding] = findings_for(validate(root), "PTL-FIL-006")
    assert finding.fix_hint == (
        "correct each link, or remove it; one file is 'docs/a b.md', with other letter case"
    )


def test_a_file_name_that_starts_with_two_dots_is_in_the_catalog(catalog: CatalogBuilder) -> None:
    root = _guide(catalog, "[a](../..notes.md) [b](../../..notes.md)")
    (root / "..notes.md").write_text("Text.", encoding="utf-8")
    for href in ("./..notes.md", "../..notes.md"):
        _append_link(root / "catalog.json", {"rel": "about", "href": href})
    report = validate(root)
    [link] = findings_for(report, "PTL-LNK-006")
    assert "'../..notes.md'" in link.message
    [guide] = findings_for(report, "PTL-FIL-006")
    assert guide.message.endswith("1 link names no file in the catalog: '../../..notes.md'")
