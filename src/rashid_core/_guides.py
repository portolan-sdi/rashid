"""The links in the README.md and AGENTS.md of each catalog and collection.

A scanner of inline and reference links is enough here, so no Markdown library is needed.
"""

from __future__ import annotations

import glob
import html
import posixpath
import re
from collections.abc import Iterable, Iterator
from fnmatch import fnmatchcase
from itertools import chain
from pathlib import PurePosixPath
from typing import Any, NamedTuple

from rashid_core._href import (
    bucket_glob,
    containment_href,
    is_absolute_href,
    is_iri_reference,
    shown_url,
)
from rashid_core._markdown import without_blocks, without_comments
from rashid_core._stac import assets_of, indexed_links_of
from rashid_core.catalog import CatalogGraph, Node

#: The rule of these links; the live pass completes it for a crawl.
GUIDE_LINK_ID = "PTL-FIL-006"
_GUIDES = ("AGENTS.md", "README.md")
_TICKS = re.compile(r"`+")
# The target stops at white space, and holds parentheses in pairs, as CommonMark says.
# Each length has a limit, and a group gives nothing back, so a long line takes linear time.
_TARGET = r"<([^<>\n]{0,500})>|((?>(?:\\.|[^\s()<>\\]|\([^\s()]{0,100}\)){1,500}))"
_LINK = re.compile(
    r"(?<!\\)\]\([ \t]{0,9}\n?[ \t]{0,9}(?:"
    + _TARGET
    + r")[ \t]{0,9}\n?[ \t]{0,9}(?:(?<=\s)[\"'(][^\n]{0,300}?[\"')][ \t]{0,9})?\)"
    r"|^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]*\n?[ \t]{0,9}(?:"
    + _TARGET
    + r")(?=[ \t]{0,9}(?:(?<=\s)[\"'(][^\n]{0,300})?$)",
    re.MULTILINE,
)
_NAMED = 3  # How many links a message names.
_DEEP = 100  # How many directories above a path are kept, because a long href has many.
_SPAN = "\0"  # Stands for a code span, so the text around it does not join.
_LABEL = 500  # The longest link text that is searched for its opening bracket.
_ESCAPED_LABEL = re.compile(r"\\\[[^\[\]\n]{0,300}\](?=\()")
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


class GuideLink(NamedTuple):
    """A relative link in a guide; ``node`` is the object in the guide's directory."""

    node: Node
    guide: PurePosixPath
    line: int
    href: str


class Declared(NamedTuple):
    """What the metadata says that the catalog has; each pattern is below its directory."""

    paths: set[PurePosixPath]
    patterns: dict[PurePosixPath, set[str]]


def guide_links(graph: CatalogGraph, nodes: Iterable[Node] | None = None) -> Iterator[GuideLink]:
    """Each relative link of each guide, once per guide and target, with its first line."""
    read: set[PurePosixPath] = set()
    for node in graph.iter("catalog", "collection") if nodes is None else nodes:
        for name in _GUIDES:
            guide = node.path.with_name(name)
            if guide in read:
                continue
            read.add(guide)
            seen: set[str] = set()
            for line, href in markdown_links(graph.read_text(guide) or ""):
                named = containment_href(href)
                absolute = not is_iri_reference(href) or is_absolute_href(href)
                if named and named not in seen and not absolute:
                    seen.add(named)
                    yield GuideLink(node, guide, line, href)


def broken_links(links: list[GuideLink], problem: str) -> tuple[str, dict[str, Any]]:
    """The message and the data of one finding for the broken links of one guide."""
    named = [{"href": shown_url(link.href), "line": link.line} for link in links]
    count = f"{len(named)} links name" if len(named) > 1 else "1 link names"
    first = ", ".join(f"'{link['href']}'" for link in named[:_NAMED])
    more = f", and {len(named) - _NAMED} more" if len(named) > _NAMED else ""
    return f"{links[0].guide}: {count} {problem}: {first}{more}", {"links": named}


def markdown_links(text: str) -> Iterator[tuple[int, str]]:
    """(line number, href) of each inline link, image, and reference definition outside code."""
    prose = _ESCAPED_LABEL.sub("", without_comments(_without_spans(without_blocks(text))))
    line, counted = 1, 0
    for match in _LINK.finditer(prose):
        if match[0].startswith("]") and not _has_opening(prose, match.start()):
            continue  # Prose such as "(0, 1](x)" has no opening bracket.
        target = next(group for group in match.groups() if group is not None)
        line += prose.count("\n", counted, match.start())
        counted = match.start()
        yield line, html.unescape(_ESCAPE.sub(r"\1", target)).strip().replace(" ", "%20")


def _has_opening(prose: str, end: int) -> bool:
    """True when the bracket that closes a label at ``end`` has an opening one in its paragraph."""
    depth = 0
    for char in reversed(prose[max(0, end - _LABEL) : end].rpartition("\n\n")[2]):
        if char == "]":
            depth += 1
        elif char == "[":
            if depth == 0:
                return True
            depth -= 1
    return False


def declared_paths(graph: CatalogGraph, nodes: Iterable[Node] | None = None) -> Declared:
    """Each asset and link path, and a pattern for each glob, with the directories above them.

    A git checkout can omit these files, and the link and asset rules answer for them.
    """
    paths: set[PurePosixPath] = set()
    patterns: dict[PurePosixPath, set[str]] = {}
    for node in graph.iter("catalog", "collection", "item") if nodes is None else nodes:
        hrefs = [link.get("href") for _, link in indexed_links_of(node)]
        for _, _, asset in assets_of(node):
            named = asset.get("alternate")
            others = named.values() if isinstance(named, dict) else ()
            hrefs += [e.get("href") for e in (asset, *others) if isinstance(e, dict)]
        for href in hrefs:
            path = graph.path_of(node, href) if isinstance(href, str) and href else None
            if path is not None:
                paths.update((path, *path.parents[:_DEEP]))
        pattern = _local_glob(node)
        if pattern is not None:
            places = (pattern, *pattern.parents[:_DEEP])
            base = next((up for up in places if not glob.has_magic(str(up))), PurePosixPath())
            patterns.setdefault(base, set()).update(map(str, places))
            paths.update((base, *base.parents[:_DEEP]))
    return Declared(paths, patterns)


def _local_glob(node: Node) -> PurePosixPath | None:
    """The partition glob as a path in the tree; a bucket key has an unknown prefix before it."""
    pattern, place = node.data.get("partition:glob"), str(node.path.parent)
    if not isinstance(pattern, str):
        return None
    bucket = bucket_glob(pattern)
    if bucket is not None:
        _, found, pattern = f"/{bucket[2]}".partition(f"/{place}/")
        if not found:
            return None
    path = posixpath.normpath(posixpath.join(glob.escape(place), pattern))
    return PurePosixPath(path.replace("**/", "**"))


def _fits(path: PurePosixPath, pattern: str) -> bool:
    """True when a glob has the path; only ``**`` takes more than one level, and any directory."""
    name, (head, recursive, _) = str(path), pattern.partition("**")
    if not recursive:
        return pattern.count("/") == name.count("/") and fnmatchcase(name, pattern)
    return fnmatchcase(name, pattern) or (not path.suffix and fnmatchcase(name, f"{head}*"))


def is_declared(path: PurePosixPath, declared: Declared) -> bool:
    """True when the path is one of :func:`declared_paths` or fits one of its patterns."""
    return path in declared.paths or any(
        _fits(path, pattern)
        for up in (chain((path,), path.parents) if declared.patterns else ())
        for pattern in declared.patterns.get(up, ())
    )


def _without_spans(text: str) -> str:
    """The text with a mark for each code span, which keeps its line breaks."""
    parts: list[str] = []
    position = 0
    ticks = [match.span() for match in _TICKS.finditer(text)]
    closing = _closing_runs(ticks)
    for index, (start, end) in enumerate(ticks):
        close = closing.get(index)
        # A backslash before a backtick is an escape outside a code span, and text inside one.
        if start < position or close is None or text[start - 1 : start] == "\\":
            continue
        stop = ticks[close][1]
        if "\n\n" in text[end:stop]:
            continue  # A code span stays in its paragraph.
        parts += [text[position:start], _SPAN, "\n" * text.count("\n", start, stop)]
        position = stop
    return "".join(parts) + text[position:]


def _closing_runs(ticks: list[tuple[int, int]]) -> dict[int, int]:
    """The next run of backticks with the same length, for each run that has one."""
    later: dict[int, int] = {}
    closing: dict[int, int] = {}
    for index in range(len(ticks) - 1, -1, -1):
        length = ticks[index][1] - ticks[index][0]
        if length in later:
            closing[index] = later[length]
        later[length] = index
    return closing
