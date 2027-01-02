"""In-memory model of a Portolan catalog's file tree; the graph owns catalog I/O.

STAC objects stay raw JSON dicts, not pystac objects, so validation sees exactly what is on disk.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Literal
from urllib.parse import quote, unquote

from rashid_core import _json
from rashid_core._href import (
    containment_href,
    crawl_mirror_path,
    has_host_drive,
    host_path,
    href_suffix,
    is_absolute_href,
    names_directory,
    object_location,
    relative_href,
    relative_path,
    resolve_live_base,
    resolve_local_href,
    self_link_base,
    split_href,
    structural_prefix,
    wire_url,
)

Kind = Literal["catalog", "collection", "item", "unknown"]

_RESERVED = re.compile(r"%(2[1346-9A-CF]|3[ABDF]|40|5[BD])", re.IGNORECASE)
_KEPT = "%EE%80%80"  # A private-use character stands for the escape in an identity.


def _keep_reserved(url: str) -> str:
    """Some hosts read a reserved character and its escape as two keys, such as + and %2B."""
    path, mark, query = url.partition("?")
    return _RESERVED.sub(lambda escape: _KEPT + escape[1].upper(), path) + mark + query


UNREADABLE = "rashid cannot read the file"
ROOT_CATALOG = PurePosixPath("catalog.json")
_STRUCTURAL_NAMES = ("catalog.json", "collection.json")


#: Why a clone can lack a directory that its author has.
EMPTY_IN_GIT = "git keeps no directory whose files it ignores"


class Absence(Enum):
    """Why a local file that the catalog names is not there."""

    MISSING = "absent"
    IGNORED = "gitignore"
    POINTER = "pointer"
    SPARSE = "sparse_checkout"
    EMPTY = "empty"  # a directory, of which git keeps nothing
    UNCLEAR = "unclear"  # git gave no answer


@dataclass
class Node:
    """One STAC object file; ``path`` is POSIX, relative to the catalog root.

    A file that fails to parse has kind ``unknown``, empty ``data``, and a ``parse_error``.
    """

    path: PurePosixPath
    abs_path: Path
    kind: Kind
    id: str | None
    data: dict[str, Any]
    parse_error: str | None = None


@dataclass(frozen=True)
class ExpectedLink:
    """A required structural link to an existing object in the graph."""

    rel: str
    target: Node
    href: str
    type: str


def structural_link_type(rel: str) -> str:
    """Media type required for a structural link relation."""
    return "application/geo+json" if rel == "item" else "application/json"


def required_link_targets(graph: CatalogGraph, node: Node) -> dict[str, Node | None]:
    """Required ancestor relations, including missing targets on incomplete trees."""
    root = graph.language_root_of(node)
    targets = {"root": root}
    if node is not root:
        targets["parent"] = graph.parent_of(node)
    if node.kind == "item":
        targets["collection"] = graph.enclosing_collection_of(node)
    return targets


def expected_links(graph: CatalogGraph, node: Node) -> tuple[ExpectedLink, ...]:
    """Required links, in root, parent, collection, then contained-object order, in URI spelling.

    Translation trees have their own root; missing ancestors and unknown objects add no links.
    """
    if node.kind == "unknown":
        return ()
    targets = list(required_link_targets(graph, node).items())
    if node.kind in ("catalog", "collection"):
        home = graph.language_directory(node.path)
        targets.extend(
            ("item" if child.kind == "item" else "child", child)
            for child in graph.children_of(node)
            if child.kind != "unknown"
            and child.parse_error is None
            and graph.language_directory(child.path) == home
        )
    return tuple(
        ExpectedLink(
            rel=rel,
            target=target,
            href=relative_href(str(graph.href_path(node)), str(graph.href_path(target))),
            type=structural_link_type(rel),
        )
        for rel, target in targets
        if target is not None
    )


def _detect_kind(data: dict[str, Any]) -> Kind:
    stac_type = data.get("type")
    if stac_type == "Catalog":
        return "catalog"
    if stac_type == "Collection":
        return "collection"
    if stac_type == "Feature" and "stac_version" in data:
        return "item"
    return "unknown"


def _is_hidden(directory: str) -> bool:
    """True for a directory name that the graph does not walk into."""
    return directory.startswith(".")


def _tree_paths(
    keys: Iterable[str],
    seen: dict[PurePath, str],
    directories: dict[PurePath, PurePosixPath],
) -> dict[PurePosixPath, str]:
    """Map each key to its normal path, or raise ValueError for a bad key.

    ``seen`` and ``directories`` map host spellings to their first key, shared across the tree.
    """
    paths: dict[PurePosixPath, str] = {}
    for key in keys:
        rel = PurePosixPath(key)
        name = str(rel)
        if (
            "\\" in name
            or has_host_drive(name)
            or rel.is_absolute()
            or ".." in rel.parts
            or not rel.name
        ):
            raise ValueError(f"key must be a relative POSIX path inside the tree: {key!r}")
        first = seen.setdefault(host_path(name), key)
        if first != key:
            raise ValueError(f"keys {first!r} and {key!r} name the same path")
        for directory in rel.parents:
            spelling = directories.setdefault(host_path(str(directory)), directory)
            if spelling != directory:
                raise ValueError(
                    f"directories {str(spelling)!r} and {str(directory)!r} name the same path"
                )
        paths[rel] = key
    return paths


def _is_within(path: PurePosixPath, prefix: PurePosixPath) -> bool:
    """True when ``path`` sits at or below the directory ``prefix``.

    The catalog root, ``.``, has no parts, so each path is within it.
    """
    return path.parts[: len(prefix.parts)] == prefix.parts


def _links(node: Node) -> list[dict[str, Any]]:
    """The well-formed entries of the object's ``links``."""
    links = node.data.get("links")
    return [link for link in links if isinstance(link, dict)] if isinstance(links, list) else []


@dataclass
class CatalogGraph:
    """The catalog file tree in memory, which must not change after load: queries index it once.

    ``base_url`` is the https URL it was read from, ``live_base_url`` the one the caller names.
    """

    root_path: Path
    nodes: dict[PurePosixPath, Node] = field(default_factory=dict)
    dir_listing: dict[PurePosixPath, set[str]] = field(default_factory=dict)
    base_url: str | None = None
    live_base_url: str | None = field(default=None, init=False)
    #: Linked paths that a crawl did not read, so their absence from the tree says nothing.
    unread: frozenset[PurePosixPath] = field(default=frozenset(), init=False)
    #: Linked paths for which the host answered a crawl with no document, such as a 404.
    absent: frozenset[PurePosixPath] = field(default=frozenset(), init=False)
    #: Each local file that an asset or a link names and that is not there; the runner fills it.
    absences: dict[PurePosixPath, Absence] = field(default_factory=dict, init=False)
    #: The objects whose files and hosting the run checks; None means all.
    selected: frozenset[PurePosixPath] | None = field(default=None, init=False)
    #: The chosen ids that no collection has, in a catalog with a file that rashid could not read.
    unmatched: tuple[str, ...] = field(default=(), init=False)
    #: Why git did not say which absent files it ignores.
    git_error: str | None = field(default=None, init=False)
    #: Whether the live pass of a crawl asks for the links of README.md and AGENTS.md.
    asks_guides: bool = field(default=True, init=False)
    _translation_roots: list[Node] | None = field(default=None, repr=False, compare=False)
    _by_kinds: dict[frozenset[Kind], list[Node]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _parents: dict[tuple[PurePosixPath, Kind], Node | None] = field(
        default_factory=dict, repr=False, compare=False
    )
    _children: dict[PurePosixPath, list[Node]] | None = field(
        default=None, repr=False, compare=False
    )
    _items: dict[PurePosixPath, list[Node]] | None = field(default=None, repr=False, compare=False)
    _grouping: set[PurePosixPath] = field(
        default_factory=set, init=False, repr=False, compare=False
    )
    _organizing: set[PurePosixPath] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _location_base: tuple[str | None, bool] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _self_bases: dict[PurePosixPath | None, str | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _queries: dict[PurePosixPath, set[str]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _linked: dict[PurePosixPath, set[PurePosixPath]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _incomplete: dict[PurePosixPath, bool] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _lost: set[PurePosixPath] | None = field(default=None, init=False, repr=False, compare=False)
    _unclear: set[PurePosixPath] = field(  # Items that links name with two queries.
        init=False, repr=False, compare=False, default_factory=set
    )
    _named_items: set[PurePosixPath] = field(  # Failed files that only a link calls an item.
        default_factory=set, init=False, repr=False, compare=False
    )
    #: Items that failed to parse, whose nodes do not say what they are.
    _failed_items: set[PurePosixPath] = field(
        default_factory=set, init=False, repr=False, compare=False
    )
    #: The files that hold no JSON object and do not have the name of a catalog or a collection.
    _ignored: dict[PurePosixPath, str | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _linked_items: set[PurePosixPath] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _lost_roots: set[PurePosixPath] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _unparsed: dict[PurePosixPath, set[str]] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def root(self) -> Node | None:
        """The root ``catalog.json`` node, when present and parseable."""
        node = self.nodes.get(ROOT_CATALOG)
        if node is not None and node.kind == "catalog":
            return node
        return None

    def published_base(self) -> str | None:
        """The URL prefix the root catalog's ``self`` link says the tree is served under.

        This is the catalog's own claim; ``base_url`` is the caller's. See :func:`self_link_base`.
        """
        return self_link_base(self.root)

    def known_bases(self) -> list[str]:
        """Every URL prefix the tree is known to be served under, each with a trailing slash."""
        bases = (self.base_url, self.live_base_url, self.published_base())
        return [base for base in bases if base is not None]

    def translation_roots(self) -> list[Node]:
        """The root catalogs of the alternate-language trees (core.md, Alternate-Language Trees).

        Only the root catalog's own ``alternate`` links of type ``application/json`` count.
        """
        if self._translation_roots is None:
            self._translation_roots = self._find_translation_roots()
        return self._translation_roots

    def _find_translation_roots(self) -> list[Node]:
        root = self.root
        if root is None:
            return []
        found: list[Node] = []
        for path, href in self._alternate_targets(root):
            target = self._object_at(path, href)
            if target is not None and target.kind == "catalog" and target is not root:
                found.append(target)
        return found

    def _alternate_targets(self, root: Node) -> Iterator[tuple[PurePosixPath, str]]:
        """(path, href) of each JSON ``alternate`` link of the root catalog that leads into the tree."""
        for link in _links(root):
            href = link.get("href")
            if link.get("rel") != "alternate" or link.get("type") != "application/json":
                continue
            if not isinstance(href, str):
                continue
            # Not path_of: it asks for the language root, which these links decide.
            path = self.crawled_path(href) or self._path_below(root, root, href)[1]
            if path is not None:
                yield path, href

    def language_root_of(self, node: Node) -> Node | None:
        """The root catalog of the language tree ``node`` sits in.

        A node outside any translation tree answers with the catalog's own root.
        """
        return self._language_root_at(node.path)

    def _language_root_at(self, path: PurePosixPath) -> Node | None:
        best: Node | None = None
        for translation in self.translation_roots():
            prefix = translation.path.parent
            if not _is_within(path, prefix):
                continue
            if best is None or len(prefix.parts) > len(best.path.parent.parts):
                best = translation
        return best if best is not None else self.root

    @classmethod
    def load(cls, root_path: Path) -> CatalogGraph:
        """Walk ``root_path`` and load every STAC object file, skipping hidden directories.

        Catalog and collection files always load; other ``.json`` files are kept only if items.
        """
        graph = cls(root_path=root_path.resolve())
        for dirpath, dirnames, filenames in os.walk(graph.root_path):
            dirnames[:] = sorted(d for d in dirnames if not _is_hidden(d))
            rel_dir = PurePosixPath(Path(dirpath).relative_to(graph.root_path).as_posix())
            graph.dir_listing[rel_dir] = set(filenames)
            for filename in sorted(filenames):
                if not filename.endswith(".json"):
                    continue
                rel = (
                    rel_dir / filename if rel_dir != PurePosixPath(".") else PurePosixPath(filename)
                )
                try:
                    text = (Path(dirpath) / filename).read_text(encoding="utf-8")
                    data, error = _json.loads_document(text)
                except OSError as exc:
                    data, error = None, f"{UNREADABLE}: {exc.strerror or exc}"
                except ValueError as exc:
                    data, error = None, str(exc)
                graph._add_document(rel, data, parse_error=error)
                if rel not in graph.nodes and (error is not None or not isinstance(data, dict)):
                    graph._ignored[rel] = error
        graph.keep_failed_items()
        return graph

    def keep_failed_items(self) -> None:
        """Keep the error of each file that an ``item`` link names; its name alone tells nothing."""
        for path in self._ignored:  # Another base can name other files.
            self.nodes.pop(path, None)
            self._failed_items.discard(path)
        self._failed_items -= self._named_items
        self._linked_items = None
        lost = [path for path, node in self.nodes.items() if node.parse_error is not None]
        asked = self.base_url is not None or self._ignored or lost
        linked = self._item_paths() if asked else set()
        self._unclear = {path for path in linked if self.has_other_request(path)}
        linked -= self._unclear
        for path in sorted(self._ignored.keys() & linked):
            self._add_document(path, None, parse_error=self._ignored[path], linked=True)
        self._named_items = linked.intersection(lost) - self._failed_items
        self._failed_items |= self._named_items
        # These indexes were built before the graph was complete.
        self._by_kinds.clear()
        self._translation_roots = self._linked_items = None

    @classmethod
    def from_documents(
        cls, root_path: Path, documents: Mapping[str, object], files: Iterable[str] = ()
    ) -> CatalogGraph:
        """Build the graph from parsed documents keyed by root-relative POSIX path; reads no disk.

        Dicts are not copied. ValueError: a key leaves the tree, or two keys name one host path.
        """
        seen: dict[PurePath, str] = {}
        directories: dict[PurePath, PurePosixPath] = {}
        docs = _tree_paths(documents, seen, directories)
        paths = {**_tree_paths(files, seen, directories), **docs}
        graph = cls(root_path=root_path.resolve())
        for rel in sorted(paths):
            if any(_is_hidden(part) for part in rel.parent.parts):
                continue
            for directory in rel.parents:
                graph.dir_listing.setdefault(directory, set())
            graph.dir_listing[rel.parent].add(rel.name)
            if rel in docs and rel.name.endswith(".json"):
                data = documents[docs[rel]]
                graph._add_document(rel, data)
                if rel not in graph.nodes and not isinstance(data, dict):
                    graph._ignored[rel] = None
        graph.keep_failed_items()
        return graph

    def _add_document(
        self,
        rel: PurePosixPath,
        data: object,
        parse_error: str | None = None,
        *,
        linked: bool = False,
    ) -> None:
        """Keep one parsed JSON file if it is a STAC object, as :meth:`load` describes."""
        structural = rel.name in _STRUCTURAL_NAMES
        kind = _detect_kind(data) if isinstance(data, dict) else "unknown"
        if not isinstance(data, dict) or parse_error is not None:
            if kind == "item" or linked:
                self._failed_items.add(rel)
            if structural or kind == "item" or linked:
                self.nodes[rel] = Node(
                    path=rel,
                    abs_path=self.root_path / rel,
                    kind="unknown",
                    id=None,
                    data={},
                    parse_error=(
                        "top-level JSON value is not an object"
                        if parse_error is None
                        else parse_error
                    ),
                )
            return
        if not structural and kind != "item":
            return
        raw_id = data.get("id")
        self.nodes[rel] = Node(
            path=rel,
            abs_path=self.root_path / rel,
            kind=kind,
            id=raw_id if isinstance(raw_id, str) else None,
            data=data,
        )

    def iter(self, *kinds: Kind) -> Iterator[Node]:
        """Yield nodes of the given kinds (all nodes when none given), sorted by path."""
        key = frozenset(kinds)
        selected = self._by_kinds.get(key)
        if selected is None:
            selected = self._by_kinds[key] = [
                self.nodes[path]
                for path in sorted(self.nodes)
                if not kinds or self.nodes[path].kind in kinds
            ]
        yield from selected

    def repeats_in_tree(
        self, kind: Kind, value_of: Callable[[Node], str | None]
    ) -> Iterator[tuple[Node, Node]]:
        """Each node whose value an earlier node of its language tree has, with the first such node.

        A lost translation root separates the nodes below it. A value of None never repeats.
        """
        first: dict[tuple[str, PurePosixPath | None, frozenset[PurePosixPath]], Node] = {}
        for node in self.iter(kind):
            value = value_of(node)
            if value is None:
                continue
            root = self.language_root_of(node)
            tree = (
                root.path if root is not None else None,
                frozenset(self.lost_translations(node.path)),
            )
            earlier = first.setdefault((value, *tree), node)
            if earlier is not node:
                yield node, earlier

    def checked(self, *kinds: Kind) -> Iterator[Node]:
        """The nodes of :meth:`iter` whose files and hosting this run checks."""
        for node in self.iter(*kinds):
            if self.selected is None or node.path in self.selected:
                yield node

    def file_exists(self, rel_path: PurePosixPath) -> bool:
        """True when the walk saw a file at this relative path."""
        return rel_path.name in self.dir_listing.get(rel_path.parent, set())

    def lacks_target(self, from_node: Node, href: str) -> bool:
        """True for a relative href that names no file and no directory which the walk saw."""
        if is_absolute_href(href) or not containment_href(href):
            return False  # An empty path names the document itself.
        path = self.local_path(from_node, href)
        if path is None:
            return self.decoded_target(from_node, href) != "."
        if path in self.dir_listing:
            return False
        if self.file_exists(path):
            return names_directory(href) or self.is_lost_symlink(path)
        return not self._is_below_symlink(path)

    def _is_below_symlink(self, path: PurePosixPath) -> bool:
        """True when a symlink to a directory, which the walk does not follow, gives the path."""
        full = self.root_path / path
        if not os.path.exists(full):
            return False  # A very long path ends here, because the system refuses it.
        return any(os.path.islink(self.root_path / up) for up in (path, *path.parents))

    def is_lost_symlink(self, path: PurePosixPath) -> bool:
        """True for a symlink that leads to no file; an upload follows each other symlink."""
        full = self.root_path / path
        return os.path.islink(full) and not os.path.exists(full)

    def decoded_target(self, from_node: Node, href: str) -> str:
        """The decoded path of a relative href: ``.`` for the root, and ``..`` first outside it."""
        joined = posixpath.join(str(self.href_path(from_node).parent), containment_href(href))
        return posixpath.normpath(unquote(joined))

    def in_hidden_directory(self, rel_path: PurePosixPath) -> bool:
        """True when the walk skips the directory of this path."""
        return any(_is_hidden(part) for part in rel_path.parent.parts)

    def read_text(self, rel_path: PurePosixPath) -> str | None:
        """UTF-8 text for a known file without its byte order mark, or None when unreadable."""
        if not self.file_exists(rel_path):
            return None
        try:
            return (self.root_path / rel_path).read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None

    def resolve_link(self, from_node: Node, href: str) -> Node | None:
        """Resolve a relative href against the file tree to its STAC object node.

        None when the href is absolute, escapes the root, or lands on no known STAC file.
        """
        resolved = self.local_path(from_node, href)
        return self._object_at(resolved, href) if resolved is not None else None

    def _object_at(self, path: PurePosixPath, href: str) -> Node | None:
        """The object at the path of an href; an href that ends in a slash names a directory."""
        return None if names_directory(href) else self.nodes.get(path)

    def resolve_path(self, from_node: Node, href: str) -> PurePosixPath | None:
        """Normalize a relative href without decoding its document identity."""
        resolved = relative_path(str(self.href_path(from_node).parent), href)
        return PurePosixPath(resolved) if resolved is not None else None

    def href_path(self, node: Node) -> PurePosixPath:
        """URI spelling of a local filename or an already-encoded mirror name."""
        return (
            node.path
            if self.base_url is not None
            # RFC 3986 pchar: keep sub-delims, ":" and "@" literal in each segment.
            else PurePosixPath(quote(str(node.path), safe="/!$&'()*+,;=:@"))
        )

    def local_path(self, from_node: Node, href: str) -> PurePosixPath | None:
        """Path in the local tree: decoded filenames, or encoded mirror names."""
        if self.base_url is not None:
            return self.resolve_path(from_node, href)
        return resolve_local_href(from_node.path, href)

    def resolve_structural_link(self, node: Node, href: str) -> tuple[bool, Node | None]:
        """(whether the link can be judged, its target), using the language tree's published prefix.

        A link cannot be judged when it leaves the published base or its target was not read.
        """
        placed, path = self._structural_path(node, href)
        if path is None:
            return placed, None
        return not self._is_unread(path), self._object_at(path, href)

    def _structural_path(self, node: Node, href: str) -> tuple[bool, PurePosixPath | None]:
        """(whether the published prefix places the link, its path in the tree if it has one)."""
        root = self.language_root_of(node) if is_absolute_href(href) else None
        return self._path_below(root, node, href)

    def _path_below(
        self, root: Node | None, node: Node, href: str
    ) -> tuple[bool, PurePosixPath | None]:
        """:meth:`_structural_path` under the published prefix of a known language root."""
        if not is_absolute_href(href):
            return True, self.local_path(node, href)
        # A root can have thousands of links, and each call reads them all.
        key = root.path if root is not None else None
        if key not in self._self_bases:
            self._self_bases[key] = self_link_base(root)
        relative = structural_prefix(href, self._self_bases[key])
        if relative is None or root is None:
            return False, None
        if relative.startswith("/"):
            return True, None  # An empty segment names no file of the tree.
        # The crawl wrote each document below its own URL, so that base comes first.
        return True, self.crawled_path(href) or self.local_path(root, f"./{relative}")

    def target_of(self, node: Node, href: str) -> tuple[str, ...] | None:
        """One identity for the file of an href, from its decoded path; None when it has none.

        A key that two clients can read in two ways keeps its spelling.
        """
        if not containment_href(href) or re.search(
            "[\ue000\ufffd]", unquote(f"{href} {node.path}")
        ):
            return None  # The document itself, or a name whose decoded form is not exact.
        if self._location_base is None:
            claimed = self.published_base()
            named = resolve_live_base(None, self.base_url, claimed)[0]
            prefix = (self.base_url or claimed or "").partition("://")[2].upper()
            self._location_base = named, bool(re.search("//|%2F|%EE%80%80|\ue000", prefix))
        base, unclear = self._location_base
        if (base is None or unclear) and not is_absolute_href(href):
            # Two clients can read an empty segment or an escaped slash of the base in two ways.
            path = self.local_path(node, href)
            return None if path is None or unclear else (str(path), href_suffix(href).split("#")[0])
        try:
            wire = _keep_reserved(wire_url("", href))
        except UnicodeEncodeError:
            return None  # No URL can hold this href.
        parsed = split_href(href)
        # A path with an empty segment or an escaped slash is sent as written, and so is a user name.
        written = parsed is None or "@" in parsed.netloc or "//" in parsed.path
        if parsed is None or written or "%2F" in parsed.path.upper():
            return (href,) if is_absolute_href(href) else None
        directory = _keep_reserved(f"{base or ''}{self.href_path(node).parent}/")
        return object_location(wire, base=directory if base is not None else None)

    def path_of(self, node: Node, href: str) -> PurePosixPath | None:
        """The path in the tree for an href that is relative or under either published base.

        The crawl wrote each document below its own URL, so that base comes first.
        """
        return self.crawled_path(href) or self._structural_path(node, href)[1]

    def object_of(self, node: Node, href: str) -> Node | None:
        """The object that an href names, when it is relative or under either published base."""
        path = self.path_of(node, href)
        return self._object_at(path, href) if path is not None else None

    def has_other_request(self, path: PurePosixPath) -> bool:
        """True when links of a crawl name one path with two queries; the crawl asked for one."""
        if self.base_url is None:
            return False
        if self._queries is None:
            self._queries = {ROOT_CATALOG: {""}}  # The crawl asks for the root first.
            for node in self.nodes.values():
                for link in _links(node):
                    href = link.get("href")
                    named = self.path_of(node, href) if isinstance(href, str) else None
                    if named is not None and isinstance(href, str):
                        query = href.split("#")[0].partition("?")[2]
                        self._queries.setdefault(named, set()).add(query)
        return len(self._queries.get(path, ())) > 1

    def names_other_request(self, node: Node, href: str) -> bool:
        """True when a crawl asked for another query than the one of a structural link."""
        path = self._structural_path(node, href)[1]
        if path is None or names_directory(href) or not self.has_other_request(path):
            return False
        return self.file_exists(path) or "?" in href

    def unread_target(self, node: Node, href: str) -> PurePosixPath | None:
        """The path of a structural link when the crawl did not read that document."""
        path = self._structural_path(node, href)[1]
        return path if path is not None and self._is_unread(path) else None

    def _is_unread(self, path: PurePosixPath) -> bool:
        """True for a lost document, and for one below a lost container, which no crawl can reach."""
        if (self.base_url is None and not self.unread) or self.file_exists(path):
            return False
        if path in self.absent or crawl_mirror_path(path.as_posix()) is None:
            return False  # The host answered, or the href names a path that no crawl reads.
        return path.name.endswith(".json") and (path in self.unread or self.is_below_lost(path))

    def is_below_lost(self, path: PurePosixPath) -> bool:
        """True when a container above this path, in its language tree, was not read or parsed."""
        return any(
            self._unparsed_names(up) or self._lost_containers(up)
            for up in self._language_parents(path)
        )

    def has_lost_collection(self, node: Node) -> bool:
        """True when a nearer collection than the known one can enclose ``node``, and was not read."""
        known = self.enclosing_collection_of(node)
        for above in self._language_parents(node.path):
            if known is not None and above == known.path.parent:
                return False
            names = self._unparsed_names(above)
            # The walk of a local tree finds each collection below a catalog that does not parse.
            lost = bool(names) if self.base_url is not None else "collection.json" in names
            if lost or self._lost_containers(above):
                return True
        return False

    def may_belong_beside(self, container: Node, child: Node) -> bool:
        """True when the file beside ``container`` does not parse and can hold ``child`` instead."""
        names = self._unparsed_names(container.path.parent) - {container.path.name}
        if not names:
            return False
        organizer = child.kind == "catalog" and self._organizes_items(child)
        groups = child.path.parent in self._grouping
        # A lost item makes an organizer of a catalog, and a lost collection makes it a group.
        unsure = not groups and self.is_incomplete(child, containers=organizer)
        if child.kind == "catalog" and unsure:
            return bool(names)  # The file that it lost can be an item or a collection.
        wanted = "collection.json" if self.is_item(child) or organizer else "catalog.json"
        return wanted in names

    def _unparsed_names(self, directory: PurePosixPath) -> set[str]:
        """The names of the catalog and collection files in a directory that do not parse."""
        if self._unparsed is None:
            unparsed: dict[PurePosixPath, set[str]] = {}
            for node in self.nodes.values():
                if node.parse_error is not None and self._is_container(node.path):
                    unparsed.setdefault(node.path.parent, set()).add(node.path.name)
            self._unparsed = unparsed
        return self._unparsed.get(directory, set())

    def is_below_unread(self, path: PurePosixPath) -> bool:
        """True when a container above this path, in its language tree, was not read."""
        return any(map(self._lost_containers, self._language_parents(path)))

    def _language_parents(self, path: PurePosixPath) -> list[PurePosixPath]:
        """The directories above a path, to the root of its language tree."""
        top = self.language_directory(path)
        return [above for above in path.parents if _is_within(above, top)]

    def language_directory(self, path: PurePosixPath) -> PurePosixPath:
        """The directory of the language tree that holds a path, also when its root was lost."""
        root = self._language_root_at(path)
        tops = [root.path.parent] if root is not None else [PurePosixPath(".")]
        return max([*tops, *self.lost_translations(path)], key=lambda top: len(top.parts))

    def _lost_containers(self, directory: PurePosixPath) -> bool:
        """True for the directory of a lost catalog or collection, and not of an item with its name."""
        if not self.unread:
            return False
        if self._lost is None:
            self._lost = {path.parent for path in self.unread if self._is_container(path)}
        return directory in self._lost

    def is_item(self, node: Node) -> bool:
        """True for an item, also when its file does not parse."""
        return node.kind == "item" or node.path in self._failed_items

    def _is_container(self, path: PurePosixPath) -> bool:
        """True for a file with the name of a catalog or a collection that no ``item`` link names."""
        named = path in self._item_paths() and not self.has_other_request(path)
        is_item = path in self._failed_items or named
        return path.name in _STRUCTURAL_NAMES and not is_item

    def _item_paths(self) -> set[PurePosixPath]:
        """Each path that an ``item`` link names."""
        if self._linked_items is None:
            self._linked_items = {
                target
                for node in self.iter("catalog", "collection")
                for target in self._linked_paths(node, "item")
            }
        return self._linked_items

    def lost_translations(self, path: PurePosixPath) -> set[PurePosixPath]:
        """The directories above ``path`` of translation roots that were not read or parsed."""
        if self._lost_roots is None:
            self._lost_roots = self._find_lost_translations()
        return {top for top in self._lost_roots if _is_within(path, top)}

    def _find_lost_translations(self) -> set[PurePosixPath]:
        root = self.root
        found: set[PurePosixPath] = set()
        for target, _href in self._alternate_targets(root) if root is not None else ():
            if target.name != ROOT_CATALOG.name:
                continue
            node = self.nodes.get(target)
            lost = target in self.unread or (node is not None and node.parse_error is not None)
            if lost and self._is_container(target):
                found.add(target.parent)
        return found

    def is_incomplete(self, node: Node, *, containers: bool = False) -> bool:
        """True when a STAC document below ``node`` was not read or parsed, so its content is unknown.

        ``containers`` asks about catalogs and collections only.
        """
        if self._incomplete is None:
            below: dict[PurePosixPath, bool] = {}
            unparsed = {n.path for n in self.nodes.values() if n.parse_error is not None}
            for path in self.unread | unparsed | (self._unclear - self.nodes.keys()):
                if path.name.endswith(".json"):
                    structural = self._is_container(path)
                    for above in self.dir_listing.keys() & self._language_parents(path):
                        below[above] = below.get(above, False) or structural
            self._incomplete = below
        found = self._incomplete.get(node.path.parent)
        return found is True if containers else found is not None

    def parent_of(self, node: Node) -> Node | None:
        """The container of ``node``: in the nearest directory above it, or an item's own directory.

        Never an item. A collection outranks a catalog beside it only for items and their organizers.
        """
        key = (node.path, node.kind)
        if key not in self._parents:
            self._parents[key] = self._find_parent(node)
        return self._parents[key]

    def _find_parent(self, node: Node) -> Node | None:
        if node.path == ROOT_CATALOG:
            return None
        start = node.path.parent
        # Not by container kind, because a file that does not parse or has a wrong type has none.
        is_item = self.is_item(node)
        if not is_item:
            start = start.parent
        current = start
        while True:
            found = [
                candidate
                for name in _STRUCTURAL_NAMES
                if (candidate := self.nodes.get(current / name)) is not None
                and candidate.kind != "item"
                and (candidate.parse_error is None or self._is_container(candidate.path))
                and candidate.path != node.path
            ]
            if self._lost_containers(current):
                if is_item and found and found[-1].kind == "collection":
                    return found[-1]  # It outranks a lost catalog beside it.
                return next((n for n in found if self._links_to(n, node)), None)
            if len(found) > 1:
                # An unreadable file contains nothing while a readable one is beside it.
                organizes = node.kind == "catalog" and self._organizes_items(node)
                wanted = "collection" if is_item or organizes else "catalog"
                # A collection below a catalog shows that the catalog organizes no items.
                if (
                    node.kind == "catalog"
                    and self.is_incomplete(node, containers=organizes)
                    and node.path.parent not in self._grouping
                ):
                    # What it organizes is unknown, so the object that links it decides.
                    linking = [n.kind for n in found if self._links_to(n, node)]
                    wanted = linking[0] if len(linking) == 1 else wanted
                found.sort(key=lambda n: (n.kind == "unknown", n.kind != wanted))
            if found:
                return found[0]
            if str(current) == ".":
                return None
            current = current.parent

    def _links_to(self, node: Node, child: Node) -> bool:
        """True when ``node`` has a child or item link to ``child``, relative or under either base."""
        if node.path not in self._linked:
            self._linked[node.path] = self._linked_paths(node, "child", "item")
        return child.path in self._linked[node.path]

    def _linked_paths(self, node: Node, *rels: str) -> set[PurePosixPath]:
        return {
            path
            for link in _links(node)
            if link.get("rel") in rels and isinstance(href := link.get("href"), str)
            if (path := self.path_of(node, href)) and not names_directory(href)
        }

    def crawled_path(self, href: str) -> PurePosixPath | None:
        """The path of an absolute href under the URL that the tree was read from."""
        relative = structural_prefix(href, self.base_url) if is_absolute_href(href) else None
        root = self.root
        if not relative or relative.startswith("/") or root is None:
            return None
        return self.local_path(root, f"./{relative}")

    def _organizes_items(self, catalog: Node) -> bool:
        """True when the catalog's directory holds items and no collection, at any depth.

        A collection may contain such a catalog (core.md, Nested Catalogs). Translations do not count.
        """
        if self._organizing is None:
            # Built aside and assigned whole, as in children_of.
            self._grouping = self._directories_above("collection")
            self._organizing = self._directories_above("item") - self._grouping
        return catalog.path.parent in self._organizing

    def _directories_above(self, kind: Kind) -> set[PurePosixPath]:
        """Every directory that holds a node of ``kind`` from its own language tree, at any depth."""
        found: set[PurePosixPath] = set()
        for node in filter(self.is_item, self.iter()) if kind == "item" else self.iter(kind):
            found.update(self._language_parents(node.path))
        return found

    def enclosing_collection_of(self, node: Node) -> Node | None:
        """The nearest collection above ``node``, past any organizing catalogs, or None.

        A collection beside a catalog on the way up counts. The walk stays in one language tree.
        """
        home = self.language_directory(node.path)
        current = self.parent_of(node)
        while current is not None and self.language_directory(current.path) == home:
            for name in _STRUCTURAL_NAMES:
                found = self.nodes.get(current.path.with_name(name))
                if found is not None and found.kind == "collection" and found is not node:
                    return found
            current = self.parent_of(current)
        return None

    def children_of(self, node: Node) -> list[Node]:
        """Objects whose containment parent is ``node``."""
        if self._children is None:
            # Built aside and assigned whole: the data pass reads this from
            # many threads, and none may see a half-filled index.
            children: dict[PurePosixPath, list[Node]] = {}
            for n in self.iter():
                parent = self.parent_of(n)
                if parent is not None:
                    children.setdefault(parent.path, []).append(n)
            self._children = children
        return list(self._children.get(node.path, [])) if self._owns(node) else []

    def items_of(self, node: Node) -> list[Node]:
        """The items ``node`` owns, across any catalogs organizing them (core.md, Core Structure).

        Ownership follows :meth:`enclosing_collection_of`, so a nested collection keeps its items.
        """
        if self._items is None:
            # Built aside and assigned whole, as in children_of.
            items: dict[PurePosixPath, list[Node]] = {}
            for n in self.iter("item"):
                collection = self.enclosing_collection_of(n)
                if collection is not None:
                    items.setdefault(collection.path, []).append(n)
            self._items = items
        return list(self._items.get(node.path, [])) if self._owns(node) else []

    def _owns(self, node: Node) -> bool:
        """True when ``node`` is this graph's own node, not a copy with its path.

        Indexes key by path but containment compares identity: a foreign node has no children.
        """
        return self.nodes.get(node.path) is node
