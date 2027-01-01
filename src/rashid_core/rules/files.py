"""Required-file rules (spec: core.md, Core Structure / AGENTS.md / README.md).

Existence, linkage, and README content; the graph reads README text on demand, as it is not STAC.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from itertools import groupby
from pathlib import PurePosixPath

from rashid_core._guides import (
    GUIDE_LINK_ID,
    Declared,
    GuideLink,
    broken_links,
    declared_paths,
    guide_links,
    is_declared,
)
from rashid_core._markdown import without_blocks, without_comments
from rashid_core._stac import (
    case_variant,
    missing_file_hint,
    sidecar_link_gaps,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity
from rashid_core.rule import Rule

_REQUIRED = ("AGENTS.md", "README.md")

# A Markdown heading of any level, which is the README's title: "# Title", or a line above a rule.
_HEADING = re.compile(
    r"""^(?:
        \ {0,3}\#{1,6}[ \t]++(?!\#*[ \t]*$)[^\S\n]*+\S
        | [ \t]*+(?!\#{1,6}(?:\s|$) | (?:[-+*]|[0-9]{1,9}[.)])[ \t] | > | [-=*_ \t]+$)
          \S.*\n\ {0,3}(?:=+|-+)[ \t]*$
    )""",
    re.MULTILINE | re.VERBOSE,
)
# Heuristic license and provenance markers, matched as substrings of the casefolded text,
# so "Licensed under", "data sources", and "Provenance:" all count.
_LICENSE_MARKERS = ("license", "licence", "spdx")
_PROVENANCE_MARKERS = ("provenance", "source", "produced", "derived", "origin", "collected")


def _check_markdown_link(
    rule: Rule, node: Node, graph: CatalogGraph, *, rel: str, target: str
) -> Iterable[Finding]:
    """The findings for each gap that :func:`sidecar_link_gaps` reports."""
    for gap in sidecar_link_gaps(graph, node, rel=rel, target=target):
        yield rule.finding(
            node,
            gap.message,
            json_pointer=gap.json_pointer,
            fix_hint=gap.fix_hint,
            expected=gap.expected,
            actual=gap.actual,
        )


class RequiredFilesRule(Rule):
    """Every catalog and collection directory carries its required files."""

    id = "PTL-FIL-001"
    spec_ids = ("PORTO-CORE-005",)
    default_severity = Severity.ERROR
    description = "catalog and collection directories must contain AGENTS.md and README.md"
    kinds = ()  # graph-level: needs the directory listings

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        for node in graph.iter("catalog", "collection"):
            directory = node.path.parent
            where = (
                f"{node.kind} directory '{directory}'"
                if directory.name
                else "catalog root directory"
            )
            for required in _REQUIRED:
                path = directory / required
                if graph.file_exists(path) or path in graph.unread:
                    continue
                message = (
                    f"rashid did not find {required} in the {where};"
                    " every catalog and collection must have one"
                )
                variant = case_variant(graph, path)
                if variant is not None:
                    message += f" (found '{variant}'; filenames are case-sensitive)"
                yield Finding(
                    rule_id=self.id,
                    severity=self.default_severity,
                    message=message,
                    path=str(node.path),
                    object_id=node.id,
                    fix_hint=missing_file_hint(path, variant),
                    expected=required,
                    actual=variant,
                )


class AgentsLinkRule(Rule):
    """AGENTS.md is referenced through a rel:'agents' markdown link."""

    id = "PTL-FIL-002"
    spec_ids = ("PORTO-CORE-061",)
    default_severity = Severity.ERROR
    description = "AGENTS.md must be linked with rel:'agents' and type text/markdown"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        yield from _check_markdown_link(self, node, graph, rel="agents", target="AGENTS.md")


class ReadmeLinkRule(Rule):
    """README.md is referenced through a rel:'describedby' markdown link."""

    id = "PTL-FIL-003"
    spec_ids = ("PORTO-CORE-062",)
    default_severity = Severity.ERROR
    description = "README.md must be linked with rel:'describedby' and type text/markdown"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        yield from _check_markdown_link(self, node, graph, rel="describedby", target="README.md")


class ReadmeContentRule(Rule):
    """README.md carries actual content: non-empty, with a title heading.

    This is the decidable core of core.md's README MUST; PTL-FIL-005 checks license and provenance.
    """

    id = "PTL-FIL-004"
    spec_ids = ("PORTO-CORE-063",)
    default_severity = Severity.ERROR
    description = "README.md must not be empty and must carry a title heading"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        readme = node.path.parent / "README.md"
        text = graph.read_text(readme)
        if text is None:
            if graph.file_exists(readme):  # PTL-FIL-001 reports the absence
                yield self.finding(
                    node,
                    f"rashid cannot read {readme} as UTF-8 text",
                    fix_hint="check that the file opens and is saved with the UTF-8 encoding",
                )
            return
        if not text.strip():
            yield self.finding(
                node,
                f"{readme} is empty; it must contain at minimum a title, description,"
                " license, and data provenance",
                fix_hint="write the README: what the data is, its license, and where it came from",
            )
            return
        if _HEADING.search(without_comments(without_blocks(text))) is None:
            yield self.finding(
                node,
                f"{readme} has no Markdown heading; it must open with a title",
                fix_hint="add a title heading, e.g. '# Road Centerlines 2024'",
            )


class ReadmeSectionsRule(Rule):
    """README.md mentions the license and the data's provenance.

    Keyword matching misfires, so this warns, like PTL-TTL-002; it covers collections only.
    """

    id = "PTL-FIL-005"
    spec_ids = ("PORTO-CORE-063",)
    default_severity = Severity.WARNING
    description = "a collection's README.md should mention its license and data provenance"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        readme = node.path.parent / "README.md"
        text = graph.read_text(readme)
        if text is None or not text.strip():
            return  # PTL-FIL-001/004 report absence and emptiness
        lowered = text.casefold()
        if not any(marker in lowered for marker in _LICENSE_MARKERS):
            yield self.finding(
                node,
                f"{readme} does not appear to mention the license",
                fix_hint="state the license, e.g. 'License: CC-BY-4.0'",
            )
        if not any(marker in lowered for marker in _PROVENANCE_MARKERS):
            yield self.finding(
                node,
                f"{readme} does not appear to mention the data's provenance",
                fix_hint="say where the data comes from, e.g. 'Source: national cadastre, 2024'",
            )


class GuideLinkRule(Rule):
    """A relative link in README.md or AGENTS.md names a file or a directory of the catalog.

    A crawl has no other files than STAC and the guides, so the live pass asks for these targets.
    """

    id = GUIDE_LINK_ID
    spec_ids = ("PORTO-CORE-035",)
    default_severity = Severity.WARNING
    description = "relative links in README.md and AGENTS.md should name a file in the catalog"

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        declared = declared_paths(graph)
        for _, links in groupby(guide_links(graph), key=lambda link: link.guide):
            broken = [link for link in links if _is_broken(link, graph, declared)]
            if not broken:
                continue
            message, data = broken_links(broken, "no file in the catalog")
            variants = (_variant(link, graph) for link in broken)
            right = next((name for name in variants if name is not None), None)
            yield self.finding(
                broken[0].node,
                message,
                fix_hint="correct each link, or remove it"
                + (f"; one file is '{right}', with other letter case" if right else ""),
                data=data,
            )


def _is_broken(link: GuideLink, graph: CatalogGraph, declared: Declared) -> bool:
    """True when the target is not in the catalog; a crawl shows only a target outside it."""
    path = graph.local_path(link.node, link.href)
    missing = graph.lacks_target(link.node, link.href)
    if path is None or not missing:
        return missing
    if graph.base_url is not None or is_declared(path, declared):
        return False
    # The walk skips each hidden directory and file.
    dotfile = path.name.startswith(".") and os.path.exists(graph.root_path / path)
    return not (dotfile or graph.in_hidden_directory(path))


def _variant(link: GuideLink, graph: CatalogGraph) -> PurePosixPath | None:
    path = graph.local_path(link.node, link.href)
    name = case_variant(graph, path) if path is not None else None
    return path.with_name(name) if path is not None and name is not None else None
