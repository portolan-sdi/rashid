"""Version navigation consistency (STAC version extension and RFC 5829)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath

from rashid_core._href import shown_url, shown_value
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

_NEIGHBOURS = {
    "predecessor-version": "successor-version",
    "successor-version": "predecessor-version",
}
#: Links whose target may be any file, so they join no version graph.
_FILE_RELS = {"version-history", "has-version", "is-version-of"}
_RELS = {*_NEIGHBOURS, "latest-version", *_FILE_RELS}


class VersionChainRule(Rule):
    """Check the known version graph without prescribing a catalog layout.

    RFC 5829 allows branches and merges; STAC allows one latest-version link per resource.
    """

    id = "PTL-VER-001"
    spec_ids = ()  # The delegated extension's navigation semantics have no manifest ID.
    default_severity = Severity.WARNING
    description = (
        "version links name STAC objects, neighbours agree, histories are acyclic, and latest"
        " names a head"
    )

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        resolved: dict[tuple[PurePosixPath, str], set[PurePosixPath]] = {}
        successors: dict[PurePosixPath, set[PurePosixPath]] = {}
        links, findings, uncertain = self._resolve_links(graph)
        yield from findings
        for node, _index, rel, target in links:
            resolved.setdefault((node.path, rel), set()).add(target.path)
            if rel in _NEIGHBOURS:
                older, newer = (target, node) if rel == "predecessor-version" else (node, target)
                successors.setdefault(older.path, set()).add(newer.path)
        for node, index, rel, target in links:
            pointer = json_pointer("links", index, "href")
            if rel in _NEIGHBOURS:
                inverse = _NEIGHBOURS[rel]
                if (target.path, inverse) not in uncertain and node.path not in resolved.get(
                    (target.path, inverse), set()
                ):
                    yield self.finding(
                        node,
                        f"{rel} target '{target.path}' has no reciprocal {inverse} link",
                        json_pointer=pointer,
                    )
            elif successors.get(target.path):
                yield self.finding(
                    node,
                    f"latest-version target '{target.path}' has a successor; it is not a head",
                    json_pointer=pointer,
                )
            elif target.path == node.path and _is_deprecated(node):
                yield self.finding(
                    node,
                    "latest-version of a deprecated resource points to itself",
                    json_pointer=pointer,
                )
        for path in _cycle_origins(successors):
            yield self.finding(
                graph.nodes[path],
                "version history contains a cycle",
                json_pointer=json_pointer("links"),
            )

    def _resolve_links(
        self, graph: CatalogGraph
    ) -> tuple[list[tuple[Node, int, str, Node]], list[Finding], set[tuple[PurePosixPath, str]]]:
        links: list[tuple[Node, int, str, Node]] = []
        findings: list[Finding] = []
        uncertain: set[tuple[PurePosixPath, str]] = set()
        for node in graph.iter("catalog", "collection", "item"):
            latest = 0
            for index, rel, href in _version_links(node):
                pointer = json_pointer("links", index, "href")
                if rel == "latest-version":
                    if latest == 1:
                        findings.append(
                            self.finding(
                                node,
                                "at most one latest-version link is allowed",
                                json_pointer=json_pointer("links"),
                            )
                        )
                    latest += 1
                if rel in _FILE_RELS:
                    findings.extend(self._file_link(node, index, rel, href))
                    continue
                if isinstance(href, str) and href:
                    judgeable, target = graph.resolve_structural_link(node, href)
                    # Version links do not make the crawl load their targets.
                    # The crawl asks for a path once, so another query can give another document.
                    judgeable = judgeable and (
                        graph.base_url is None
                        if target is None
                        else not graph.has_other_request(target.path)
                    )
                    if target is None and graph.lacks_target(node, href):
                        judgeable = False  # PTL-LNK-006 reports a file that is absent.
                else:
                    judgeable, target = True, None
                if not judgeable:
                    uncertain.add((node.path, rel))
                    continue
                if target is None or target.kind == "unknown":
                    uncertain.add((node.path, rel))
                    findings.append(
                        self.finding(
                            node,
                            f"{rel} href {shown_value(href)!r} does not resolve to a STAC resource",
                            json_pointer=pointer,
                            actual=shown_url(href) if isinstance(href, str) else None,
                        )
                    )
                    continue
                links.append((node, index, rel, target))
        return links, findings, uncertain

    def _file_link(self, node: Node, index: int, rel: str, href: object) -> Iterable[Finding]:
        if isinstance(href, str) and href:
            return  # PTL-LNK-006 and the live pass check that the target exists.
        yield self.finding(
            node,
            f"{rel} href {href!r} names no file",
            json_pointer=json_pointer("links", index, "href"),
            actual=href if isinstance(href, str) else None,
        )


def _is_deprecated(node: Node) -> bool:
    fields = node.data.get("properties") if node.kind == "item" else node.data
    return isinstance(fields, dict) and fields.get("deprecated") is True


def _version_links(node: Node) -> Iterator[tuple[int, str, object]]:
    raw = node.data.get("links")
    for index, link in enumerate(raw if isinstance(raw, list) else []):
        if not isinstance(link, dict):
            continue
        rel = link.get("rel")
        if isinstance(rel, str) and rel in _RELS:
            yield index, rel, link.get("href")


def _cycle_origins(successors: dict[PurePosixPath, set[PurePosixPath]]) -> Iterator[PurePosixPath]:
    """Iterative DFS: each edge is visited once, even for long or branching histories."""
    finished: set[PurePosixPath] = set()
    active: set[PurePosixPath] = set()
    reported: set[PurePosixPath] = set()
    for start in successors:
        if start in finished:
            continue
        active.add(start)
        stack = [(start, iter(sorted(successors.get(start, ()))))]
        while stack:
            node, children = stack[-1]
            child = next(children, None)
            if child is None:
                stack.pop()
                active.remove(node)
                finished.add(node)
            elif child in active:
                if node not in reported:
                    reported.add(node)
                    yield node
            elif child not in finished:
                active.add(child)
                stack.append((child, iter(sorted(successors.get(child, ())))))
