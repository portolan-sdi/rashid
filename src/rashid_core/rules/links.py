"""Structural link rules (spec: core.md, Links)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import cache, partial
from typing import Any

from rashid_core._href import is_absolute_href, is_iri_reference, names_directory, shown_url
from rashid_core._stac import (
    STRUCTURAL_RELS,
    assets_of,
    indexed_links_of,
    links_of,
    sidecar_link_gaps,
)
from rashid_core.catalog import (
    EMPTY_IN_GIT,
    UNREADABLE,
    Absence,
    CatalogGraph,
    Node,
    expected_links,
    required_link_targets,
    structural_link_type,
)
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

# What each required structural link points at, for the fix hints.
_REQUIRED_LINK_TARGETS = {
    "root": "the root catalog.json",
    "parent": "the JSON of the object that contains this one",
    "collection": "the item's enclosing collection.json",
}

# The sidecar links that PTL-FIL-002 and PTL-FIL-003 check, with the file each one names.
_SIDECARS = {"agents": "AGENTS.md", "describedby": "README.md"}

# Version links that name a STAC object, so PTL-VER-001 reports a target that is not one.
_VERSION_RELS = ("predecessor-version", "successor-version", "latest-version")

# core.md, Catalog Logo: the media types a browser renders in an <img> element.
# A client drops an icon with any other media type, even when the link is well formed.
ICON_MEDIA_TYPES = frozenset(
    {
        "image/apng",
        "image/avif",
        "image/gif",
        "image/jpeg",
        "image/png",
        "image/svg+xml",
        "image/webp",
    }
)


def _icon_links(node: Node) -> Iterable[tuple[int, dict[str, Any]]]:
    """Every rel:'icon' link on the node, with its index in the links array.

    Not only the root's: STAC Browser renders icons on collection and item cards too.
    """
    for index, link in indexed_links_of(node):
        if link.get("rel") == "icon":
            yield index, link


class RequiredLinksRule(Rule):
    """Every object carries its required structural links.

    An alternate-language tree's root needs no ``parent``, like the catalog root (core.md).
    """

    id = "PTL-LNK-001"
    spec_ids = ("PORTO-CORE-019", "PORTO-CORE-032", "PORTO-CORE-080")
    default_severity = Severity.ERROR
    description = "catalogs/collections need root+parent links; items need root, parent, collection"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        # A list, because a malformed rel can be an object or array, which no set holds.
        rels = [link.get("rel") for link in links_of(node)]
        required = required_link_targets(graph, node)
        for rel in required:
            if rel not in rels:
                message = f"missing required structural link rel:'{rel}'"
                if node.kind == "item" and rel == "collection":
                    message = f"item is not in a collection: {message}"
                yield self.finding(
                    node,
                    message,
                    json_pointer=json_pointer("links"),
                    fix_hint=f"add a rel:'{rel}' link to links, with a relative href to"
                    f" {_REQUIRED_LINK_TARGETS[rel]} and type application/json",
                )


class ChildLinkCompletenessRule(Rule):
    """A child or item link exists for every object the node contains.

    Translation roots sit in subdirectories but stay outside containment, so they are skipped.
    """

    id = "PTL-LNK-002"
    spec_ids = ("PORTO-CORE-032", "PORTO-CORE-080")
    default_severity = Severity.ERROR
    description = "every contained object is reachable through a child or item link"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        linked: set[object] = set()
        unjudged = False
        for link in links_of(node):
            if link.get("rel") not in ("child", "item"):
                continue
            href = link.get("href")
            if isinstance(href, str) and href:
                judgeable, target = graph.resolve_structural_link(node, href)
                if not judgeable:
                    unjudged = unjudged or graph.unread_target(node, href) is None
                elif target is not None:
                    linked.add(target.path)
        if unjudged:
            # With no published base, an absolute child or item link may point at a contained
            # object, so a missing-link finding would be a guess.
            return
        for expected in expected_links(graph, node):
            if expected.rel not in ("child", "item") or expected.target.path in linked:
                continue
            if graph.may_belong_beside(node, expected.target):
                continue
            yield self.finding(
                node,
                f"contained object '{expected.target.path}' has no {expected.rel} link",
                json_pointer=json_pointer("links"),
                fix_hint=f"add a rel:'{expected.rel}' link pointing to {expected.target.path}",
            )


class StructuralLinkTypeRule(Rule):
    """Structural links declare the correct media type."""

    id = "PTL-LNK-003"
    spec_ids = ("PORTO-CORE-033",)
    default_severity = Severity.ERROR
    description = "structural links carry application/json (application/geo+json for item links)"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for index, link in indexed_links_of(node):
            rel = link.get("rel")
            if rel not in STRUCTURAL_RELS:
                continue
            expected = structural_link_type(rel)
            actual = link.get("type")
            if actual != expected:
                yield self.finding(
                    node,
                    f"link rel:'{rel}' has type {actual!r}, expected '{expected}'",
                    json_pointer=json_pointer("links", index, "type"),
                    fix_hint=f"set the link's type to '{expected}'",
                    expected=expected,
                    actual=actual,
                )


def _unresolved_message(node: Node, graph: CatalogGraph, rel: str, href: str) -> tuple[str, str]:
    """Distinguish missing files from files that are not STAC objects."""
    shown = shown_url(href)
    resolved = graph.local_path(node, href)
    if resolved is not None and graph.is_lost_symlink(resolved):
        message = f"link rel:'{rel}' href '{shown}' names a symlink to no file"
        hint = "replace the symlink with the file"
    elif resolved is not None and graph.file_exists(resolved) and not names_directory(href):
        message = (
            f"link rel:'{rel}' href '{shown}' resolves to a file"
            " that is not a recognizable STAC object"
        )
        hint = "point the href at the target's catalog.json, collection.json, or item JSON"
    elif resolved is not None and graph.in_hidden_directory(resolved):
        message = (
            f"link rel:'{rel}' href '{shown}' names a file in a hidden directory,"
            " which rashid does not read"
        )
        hint = "move the file to a directory whose name does not start with '.'"
    else:
        message = f"link rel:'{rel}' href '{shown}' does not resolve to any file"
        hint = (
            "correct the href to the target's path relative to this file,"
            " or restore the missing file"
        )
    # An unescaped # or ? in a file name ends the path there.
    hidden = "" if shown == href else "; a part of the href is not shown"
    return message + hidden, hint


def _sidecar_gaps(node: Node, graph: CatalogGraph, rel: str) -> frozenset[int]:
    """The links whose href PTL-FIL-002 or PTL-FIL-003 reports."""
    target = _SIDECARS.get(rel)
    if target is None or node.kind == "item":
        return frozenset()
    pointers = {gap.json_pointer for gap in sidecar_link_gaps(graph, node, rel=rel, target=target)}
    return frozenset(
        index
        for index, link in indexed_links_of(node)
        if link.get("rel") == rel and json_pointer("links", index, "href") in pointers
    )


def _other_container(node: Node, graph: CatalogGraph, rel: str, href: str) -> Node | None:
    """The known container, when a link to a document that was not read names another directory."""
    path = graph.unread_target(node, href)
    known = {"parent": graph.parent_of, "collection": graph.enclosing_collection_of}.get(rel)
    if rel == "root" and not graph.lost_translations(node.path):
        known = graph.language_root_of
    container = known(node) if known is not None and path is not None else None
    if container is None or path is None or container.path == path:
        return None
    shared = container.path.parent == path.parent
    if rel != "root" and shared and path.name in ("catalog.json", "collection.json"):
        return None  # A catalog and a collection can share a directory.
    lost = rel != "root" and graph.has_lost_collection(node)
    unread = container.parse_error is not None or lost
    if unread and node.path.is_relative_to(path.parent):
        return None  # The crawl followed no link of it, so a nearer container can be unread.
    return container


def _is_apart(node: Node, graph: CatalogGraph, rel: str, href: str) -> bool:
    """True when a document that was not read is no container in a directory above the object."""
    path = graph.unread_target(node, href) if rel in ("parent", "collection") else None
    if path is None:
        return False
    same_tree = graph.language_directory(path) == graph.language_directory(node.path)
    container = path.name in ("catalog.json", "collection.json")
    return not (same_tree and container and node.path.is_relative_to(path.parent))


def _wrong_target(node: Node, graph: CatalogGraph, rel: str, target: Node) -> str | None:
    """Explain which structural relationship the target violates."""
    parent = graph.parent_of(node) if rel == "parent" else None
    enclosing = (
        graph.enclosing_collection_of(node) if rel == "collection" and node.kind == "item" else None
    )
    if rel == "root" and target is not graph.language_root_of(node):
        return "must point to the root catalog"
    if rel == "parent" and target is not parent:
        return "must point to the containing object" + (
            f" ({parent.path})" if parent is not None else ""
        )
    # Past a container that was not read, any collection above the item may be the nearest one.
    unknown = (
        enclosing is None
        and node.kind == "item"
        and graph.has_lost_collection(node)
        and node.path.is_relative_to(target.path.parent)
        and graph.language_directory(node.path) == graph.language_directory(target.path)
    )
    if rel == "collection" and (
        target.kind != "collection" or not (unknown or target is enclosing)
    ):
        return "must point to the item's enclosing collection" + (
            f" ({enclosing.path})" if enclosing is not None else ""
        )
    if rel == "child" and (
        target.kind not in ("catalog", "collection") or graph.parent_of(target) is not node
    ):
        return "must point to a catalog or collection contained by this object"
    if rel == "item" and (target.kind != "item" or graph.parent_of(target) is not node):
        return "must point to an item contained by this object"
    return None


class LinkResolutionRule(Rule):
    """Link and asset hrefs use IRI-reference syntax (RFC 3987); relative links resolve.

    ``collection`` targets the nearest collection ancestor; ``root``, its language tree's root.
    """

    id = "PTL-LNK-006"
    spec_ids = ("PORTO-CORE-015", "PORTO-CORE-035", "PORTO-CORE-036", "PORTO-CORE-080")
    default_severity = Severity.ERROR
    description = "links must resolve against the file tree, structural links to the correct object"
    kinds = ("catalog", "collection", "item")

    def _invalid_hrefs(self, node: Node) -> Iterable[Finding]:
        locations = [
            (json_pointer("links", index, "href"), link.get("href"))
            for index, link in indexed_links_of(node)
        ]
        locations.extend(
            (json_pointer("href", prefix=pointer), asset.get("href"))
            for pointer, _key, asset in assets_of(node)
        )
        for pointer, href in locations:
            if isinstance(href, str) and href and not is_iri_reference(href):
                shown = shown_url(href)
                hidden = (
                    "; the fault is in a part that is not shown" if is_iri_reference(shown) else ""
                )
                yield self.finding(
                    node,
                    f"href {shown!r} is not a valid IRI reference{hidden}",
                    json_pointer=pointer,
                    fix_hint="percent-encode characters that RFC 3987 does not permit in an IRI reference, such as spaces",
                    actual=shown,
                )

    def _check_file(
        self,
        node: Node,
        graph: CatalogGraph,
        index: int,
        link: dict[str, Any],
        sidecar_gaps: Callable[[str], frozenset[int]],
    ) -> Iterable[Finding]:
        """A relative link outside the tree structure names a file that is present."""
        href, rel = link.get("href"), link.get("rel")
        absence = None
        if not isinstance(href, str) or not isinstance(rel, str) or not is_iri_reference(href):
            return
        if graph.lacks_target(node, href):
            path = graph.local_path(node, href)
            # A version link names a STAC object, which git has to hold.
            absence = graph.absences.get(path) if path is not None else None
            unexplained = (None, Absence.MISSING, Absence.EMPTY)
            explained = absence not in unexplained and rel not in _VERSION_RELS
            # The crawl asks for a path once, so another query can have another answer.
            unknown = graph.base_url is not None and (path not in graph.absent or "?" in href)
            if explained or unknown or index in sidecar_gaps(rel):
                return
        else:
            target = graph.resolve_link(node, href)
            readable = target is None or target.kind != "unknown" or target.parse_error is not None
            # The crawl asks for a path once, so another query can give another document.
            if target is not None and graph.has_other_request(target.path):
                return
            if readable or rel in _VERSION_RELS:
                return  # PTL-GEN-001 and PTL-VER-001 report the others.
        message, hint = _unresolved_message(node, graph, rel, href)
        empty = absence is Absence.EMPTY
        yield self.finding(
            node,
            f"{message}; {EMPTY_IN_GIT}" if empty else message,
            severity=Severity.WARNING if empty else None,
            json_pointer=json_pointer("links", index, "href"),
            fix_hint=hint,
            actual=shown_url(href),
        )

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        yield from self._invalid_hrefs(node)
        # One answer for all links, because each call reads every link of the object.
        sidecar_gaps = cache(partial(_sidecar_gaps, node, graph))
        for index, link in indexed_links_of(node):
            rel = link.get("rel")
            if rel not in STRUCTURAL_RELS:
                yield from self._check_file(node, graph, index, link, sidecar_gaps)
                continue
            href = link.get("href")
            pointer = json_pointer("links", index, "href")
            if not isinstance(href, str) or not href:
                yield self.finding(
                    node,
                    f"link rel:'{rel}' has no href",
                    json_pointer=pointer,
                    fix_hint="set the link's href to the target's path, e.g. '../catalog.json'",
                )
                continue
            if not is_iri_reference(href):
                continue  # The syntax finding above names this exact href.
            judgeable, target = graph.resolve_structural_link(node, href)
            container = None if judgeable else _other_container(node, graph, str(rel), href)
            apart = container is None and not judgeable and _is_apart(node, graph, str(rel), href)
            if container is not None or apart:
                right = (
                    container.path if container is not None else "a file in a directory above it"
                )
                yield self.finding(
                    node,
                    f"link rel:'{rel}' href '{shown_url(href)}' points to the wrong object:"
                    f" the {'root' if rel == 'root' else 'container'} of this object is"
                    f" {right}",
                    json_pointer=pointer,
                    fix_hint=f"repoint the href to {right}",
                    actual=shown_url(href),
                )
            if not judgeable or (target is None and graph.names_other_request(node, href)):
                # The spec permits absolute structural links; without a published base from
                # the root self link (PORTO-CORE-081) this pass cannot judge one.
                continue
            shown = shown_url(href)
            if target is None:
                message, hint = _unresolved_message(node, graph, rel, href)
                yield self.finding(node, message, json_pointer=pointer, fix_hint=hint, actual=shown)
                continue
            if target.parse_error is not None:
                unreadable = target.parse_error.startswith(UNREADABLE)
                repair = f"repair the JSON in {target.path} so it parses"
                yield self.finding(
                    node,
                    f"link rel:'{rel}' href '{shown}' resolves to an"
                    f" {'unreadable' if unreadable else 'unparseable'} file",
                    json_pointer=pointer,
                    fix_hint=f"let rashid read {target.path}" if unreadable else repair,
                    actual=shown,
                )
                continue
            wrong = _wrong_target(node, graph, rel, target)
            if wrong is not None:
                yield self.finding(
                    node,
                    f"link rel:'{rel}' href '{shown}' points to the wrong object: {wrong}",
                    json_pointer=pointer,
                    fix_hint=f"repoint the href: a rel:'{rel}' link {wrong}",
                    actual=shown,
                )


class IconMediaTypeRule(Rule):
    """A logo link declares a media type a browser renders."""

    id = "PTL-LNK-007"
    spec_ids = ("PORTO-CORE-075",)
    default_severity = Severity.ERROR
    description = "a rel:'icon' link must declare a browser-displayable image media type"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        allowed = ", ".join(sorted(ICON_MEDIA_TYPES))
        for index, link in _icon_links(node):
            actual = link.get("type")
            if isinstance(actual, str) and actual in ICON_MEDIA_TYPES:
                continue
            if actual is None:
                message = "logo link rel:'icon' declares no type"
                pointer = json_pointer("links", index)
            else:
                message = f"logo link rel:'icon' has type {actual!r}, which no browser renders"
                pointer = json_pointer("links", index, "type")
            yield self.finding(
                node,
                message,
                json_pointer=pointer,
                fix_hint=f"set the link's type to one of {allowed}",
                actual=actual,
            )


class IconTitleRule(Rule):
    """A logo link carries the title a page needs as the image's alt text."""

    id = "PTL-LNK-008"
    spec_ids = ("PORTO-CORE-076",)
    default_severity = Severity.WARNING
    description = "a rel:'icon' link should carry a title for use as the accessible label"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for index, link in _icon_links(node):
            title = link.get("title")
            if isinstance(title, str) and title.strip():
                continue
            yield self.finding(
                node,
                "logo link rel:'icon' has no title",
                json_pointer=json_pointer("links", index),
                fix_hint="add a title naming what the logo shows; a page that renders"
                " the logo uses it as the image's accessible label",
            )


class IconRelativeHrefRule(Rule):
    """A logo link points at an image the catalog carries."""

    id = "PTL-LNK-009"
    spec_ids = ("PORTO-CORE-077",)
    default_severity = Severity.WARNING
    description = "a rel:'icon' link should be relative so the catalog stays portable"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for index, link in _icon_links(node):
            href = link.get("href")
            if not isinstance(href, str) or not href:
                yield self.finding(
                    node,
                    "logo link rel:'icon' has no href",
                    json_pointer=json_pointer("links", index, "href"),
                    fix_hint="set the href to the image's path relative to this file,"
                    " e.g. './_assets/logo.png'",
                )
            elif is_absolute_href(href):
                yield self.finding(
                    node,
                    f"logo link rel:'icon' should be relative, got '{shown_url(href)}'",
                    json_pointer=json_pointer("links", index, "href"),
                    fix_hint="copy the image into the catalog and point the href at it,"
                    " e.g. './_assets/logo.png'",
                    actual=shown_url(href),
                )


class ContainmentStaysInLanguageRule(Rule):
    """A child or item link does not reach into an alternate-language tree.

    Links out of a translated tree into the source tree are PTL-LNK-006's.
    """

    id = "PTL-LNK-010"
    spec_ids = ("PORTO-CORE-080",)
    default_severity = Severity.ERROR
    description = "child and item links must not reach into an alternate-language tree"
    kinds = ("catalog", "collection")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        translations = graph.translation_roots()
        if not translations:
            return
        here = graph.language_root_of(node)
        for index, link in indexed_links_of(node):
            rel = link.get("rel")
            if rel not in ("child", "item"):
                continue
            href = link.get("href")
            if not isinstance(href, str):
                continue
            target = graph.resolve_link(node, href)
            if target is None:
                continue  # PTL-LNK-006 reports a link that does not resolve
            there = graph.language_root_of(target)
            if there is here or there not in translations:
                continue
            language = there.data.get("language")
            code = language.get("code") if isinstance(language, dict) else None
            named = f" ({code})" if isinstance(code, str) else ""
            yield self.finding(
                node,
                f"link rel:'{rel}' reaches into the alternate-language tree at"
                f" '{there.path}'{named}",
                json_pointer=json_pointer("links", index),
                fix_hint="change the link to rel:'alternate' with type 'application/json'"
                " and an hreflang naming the target's language",
                actual=shown_url(href),
            )
