"""PTL-FIL-006: the scanner finds each link outside code, with its line, and nothing inside code."""

from __future__ import annotations

import tracemalloc
from pathlib import PurePosixPath

from hypothesis import given
from hypothesis import strategies as st

from rashid_core._guides import Declared, is_declared, markdown_links

_NAMES = st.from_regex(r"[a-z]{1,6}(/[a-z]{1,4})?\.(md|png)", fullmatch=True)
_LINKS = {
    "inline": "See [the page]({}) here.",
    "titled": '[the page]({} "A title")',
    "angle": "[the page](<{}>)",
    "image": "![a picture]({})",
    "nested": "**[the page]({})**, and (more)",
    "reference": '[ref]: {} "A title"',
    "item": "- [the page]({})",
    "quote": "> [the page]({})",
}
_CODE = {
    "fence": "```text\n[the page]({})\n\n[ref]: {}\n```",
    "tildes": "~~~\n```\n[the page]({})\n~~~",
    "span": "Write `[the page]({})` here.",
    "ticks": "Write `` [`]({}) `` here.",
    "indented": "    [the page]({})",
    "comment": "<!-- [the page]({})\n-->",
    "quoted": "> ~~~\n> [the page]({})\n>\n> ~~~",
    "listed": "1. ```md\n   [the page]({})\n   ```",
    "items": "- - ~~~\n    [the page]({})",
    "open": "> ```\n> [the page]({})",
}


@given(
    st.lists(
        st.tuples(st.sampled_from([*_LINKS, *_CODE]), _NAMES, st.sampled_from(["\n\n", "\n\n\n"])),
        max_size=6,
    )
)
def test_each_link_outside_code_is_found_with_its_line(blocks: list[tuple[str, str, str]]) -> None:
    text, expected = "# Title\n\n", []
    in_list = False
    for form, name, gap in blocks:
        if form in _LINKS:
            expected.append((text.count("\n") + 1, name))
        elif form == "indented" and in_list:
            continue  # Four spaces after a list item continue the item.
        text += (_LINKS | _CODE)[form].replace("{}", name) + gap
        in_list = form in {"item", "listed", "items"} or (in_list and form in {"fence", "tildes"})
    assert list(markdown_links(text)) == expected


@given(st.text(alphabet='[]()<>!`~\\\n -*:#a"', max_size=80))
def test_any_text_is_scanned(text: str) -> None:
    lines = text.count("\n") + 1
    assert all(1 <= line <= lines for line, _ in markdown_links(text))


def test_a_deep_target_takes_little_memory() -> None:
    path = PurePosixPath("parts/" + "a/" * 20_000)
    tracemalloc.start()
    try:
        assert is_declared(path, Declared(set(), {PurePosixPath("parts"): {"parts/**"}}))
        assert not is_declared(path, Declared(set(), {}))
        assert tracemalloc.get_traced_memory()[1] < 50_000_000
    finally:
        tracemalloc.stop()
