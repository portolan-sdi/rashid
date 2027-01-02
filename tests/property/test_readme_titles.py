"""PTL-FIL-004: a README has a title when a heading outside code has text."""

from __future__ import annotations

import tempfile
from pathlib import Path, PurePosixPath

from hypothesis import given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.rules.files import ReadmeContentRule

_BODY = "Road centerlines from the city.\n"
_TITLES = st.text(alphabet=st.characters(categories=["Ll", "Lu"]), min_size=1, max_size=8)
_INDENTS = st.sampled_from(["", " ", "  ", "   "])


@st.composite
def _headings(draw: st.DrawFn) -> str:
    """A heading with a number sign, or a line with a rule below it."""
    title, indent = draw(_TITLES), draw(_INDENTS)
    if draw(st.booleans()):
        mark = "#" * draw(st.integers(1, 6))
        return f"{indent}{mark}{draw(st.sampled_from([' ', chr(9), '  ']))}{title}"
    return (
        f"{indent}{title}\n{draw(_INDENTS)}{draw(st.sampled_from('=-')) * draw(st.integers(1, 9))}"
    )


def _has_error(text: str) -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "README.md").write_text(text, encoding="utf-8")
        graph = CatalogGraph(Path(tmp), dir_listing={PurePosixPath("."): {"README.md"}})
        node = Node(PurePosixPath("catalog.json"), Path(tmp, "catalog.json"), "catalog", "demo", {})
        return bool(list(ReadmeContentRule().check(node, graph)))


# Complete blocks: what follows one of them is outside it.
_BLOCKS = [
    "```html\n<!--\n```\n",
    "~~~\n```\n~~~\n",
    "<!-- a\n```\n-->\n",
    "<PRE>\n```\n</PRE>\n",
    "* * *\n",
    "[source]: https://example.com\n",
    "<div>\n# a\n\n",
    "- ```sh\n  # a\n  ```\n",
    "Text\n\n",
]


@given(
    heading=_headings(),
    mark=st.booleans(),
    before=st.sampled_from(["", "\n", "\n\n", *_BLOCKS]),
)
def test_each_heading_form_is_a_title(heading: str, mark: bool, before: str) -> None:
    assert not _has_error(f"{chr(0xFEFF) if mark else ''}{before}{heading}\n\n{_BODY}")


@given(level=st.integers(1, 7), blank=st.text(alphabet=" \t", max_size=3), indent=_INDENTS)
def test_a_heading_without_text_is_no_title(level: int, blank: str, indent: str) -> None:
    assert _has_error(f"{indent}{'#' * level}{blank}\n{_BODY}")


@given(
    heading=_headings(),
    block=st.sampled_from(
        [
            "```\n{}\n```\n",
            "<!--\n{}\n-->\n",
            "<pre>\n{}\n</pre>\n",
            "<style>\n{}\n",
            "~~~\n{}",
        ]
    ),
)
def test_a_heading_in_code_or_html_is_no_title(heading: str, block: str) -> None:
    assert _has_error(block.format(heading))


@given(
    line=st.sampled_from(["\tRoads", "* * *", "- a"]),
    rule=st.sampled_from(["---", "==="]),
)
def test_a_line_that_is_no_paragraph_makes_no_title_above_a_rule(line: str, rule: str) -> None:
    assert _has_error(f"{line}\n{rule}\n")


@given(
    st.sampled_from(
        ["Roads\u2028# Roads", "- ```sh\n  # a\n  ```", "# <!-- a -->", "- <!--\n  # a\n  -->"]
    )
)
def test_a_line_that_only_looks_like_a_heading_is_no_title(text: str) -> None:
    assert _has_error(f"{text}\n")


def test_a_line_with_less_indentation_ends_the_fence_of_a_list_item() -> None:
    assert not _has_error("- ```sh\n  # a\n\n # Roads\n")
    assert not _has_error("- Example\n  ```sh\n  # a\n# Roads\n")


@given(st.sampled_from([">", "-", "> # a", "1. ", "- <!--\n  a", "[a]: b.md\n'c'\n"]))
def test_a_block_without_an_open_paragraph_ends_before_a_title(block: str) -> None:
    assert not _has_error(f"{block}\nRoads\n===\n")


def test_a_label_before_prose_is_a_title() -> None:
    assert not _has_error("[Roads]: City centerlines\n===\n")
