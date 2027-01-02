"""The prose of a Markdown text, without its blocks of code and raw HTML.

This reads the common forms only, so no Markdown library is needed.
"""

from __future__ import annotations

import re

# A block can start in a quote or in a list item.
_BLOCK = re.compile(
    r"([\s>]*(?:(?:[-+*]|[0-9]{1,9}[.)])\s+)*)(`{3,}+(?!.*`)|~{3,}|<!--|<(?:pre|script|style)\b)",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"\s*(?:[-+*]|[0-9]{1,9}[.)])\s")
_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(?:.*\n)*?(?:---|\.\.\.)[ \t]*$", re.MULTILINE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def without_blocks(text: str) -> str:
    """The text with an empty line for each line of code, of a long comment, and of raw HTML."""
    kept: list[str] = []
    end = ""  # What ends the open block.
    inside: tuple[str, ...] = ("",)  # How each line of the open block starts.
    blank, in_list = True, False
    text = _FRONT_MATTER.sub(lambda found: "\n" * found[0].count("\n"), text)
    for line in text.split("\n"):
        if end and f"{line}\n".startswith(inside):
            end = "" if _ends_block(end, line) else end
            kept.append("")
            continue
        # A block in a list item or in a quote ends with it.
        end, blank = "", blank or bool(end)
        indented = line.startswith(("    ", "\t"))
        if _LIST_ITEM.match(line) and not (indented and blank and not in_list):
            in_list = True
        elif line.strip() and not line[0].isspace():
            in_list = in_list and not blank
        code = indented and blank and not in_list
        block = None if code else _BLOCK.match(line)
        if block:
            prefix, mark = block[1], block[2].lower()
            listed = ("  ", "\t", "\n") if prefix and in_list else ("",)
            inside = (">",) if ">" in prefix else listed
            end = "-->" if mark == "<!--" else mark.replace("<", "</")
            if mark[0] == "<" and end in line.lower():
                end, block = "", None  # It ends on its first line.
        kept.append("" if code or block or not line.strip() else line)
        blank = not line.strip() or code
    return "\n".join(kept)


def _ends_block(end: str, line: str) -> bool:
    """True when a line has the end of a block; a fence can be longer than the one it ends."""
    mark = line.strip(" \t>")
    return end in line.lower() if end[0] not in "`~" else not mark.strip(end[0]) and end in mark


def without_comments(text: str) -> str:
    """The text without each comment on one line; :func:`without_blocks` takes the long ones."""
    parts = (line.rpartition("-->") for line in text.split("\n"))  # An open comment takes no time.
    return "\n".join(_COMMENT.sub("", head + mark) + tail for head, mark, tail in parts)
