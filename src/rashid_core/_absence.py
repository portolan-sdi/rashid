"""The local files that the catalog names and its directory does not have, and what git says of them.

A catalog in git keeps its data files elsewhere. Only git knows which, so this module starts git.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path, PurePosixPath
from typing import NamedTuple

from rashid_core._href import is_absolute_href, is_iri_reference, names_directory
from rashid_core._media import ZARR_SUFFIX, is_zarr_store_asset
from rashid_core._stac import STRUCTURAL_RELS, asset_refers_to_self, assets_of, indexed_links_of
from rashid_core.catalog import ROOT_CATALOG, Absence, CatalogGraph, Node
from rashid_core.model import json_pointer

_TIMEOUT = 60  # Seconds for all calls of git in one run.
_HERE = PurePosixPath(".")
_SUBMODULE = "160000"  # the mode of its entry in the index
_SHA256 = re.compile(r"^\s*objectformat\s*=\s*\"?sha256", re.IGNORECASE | re.MULTILINE)
_LEFT_OUT = "S"  # the mark of a file that a sparse checkout leaves out


class AbsentAsset(NamedTuple):
    """An asset, or an alternate of one, whose relative href names nothing on disk.

    A ``path`` outside the catalog starts with ``..``.
    """

    node: Node
    pointer: str
    label: str
    href: str
    path: PurePosixPath
    is_store: bool


class _GitError(Exception):
    """Git gave no answer about the paths."""


def absent_assets(graph: CatalogGraph) -> Iterator[AbsentAsset]:
    """Each asset and alternate of a local catalog whose valid relative href names nothing on disk."""
    if graph.base_url is not None:
        return  # The host has the files, and the live pass asks for them.
    for node in graph.iter("collection", "item"):
        for pointer, key, asset in assets_of(node):
            places = [(pointer, f"asset '{key}'", asset)]
            others = asset.get("alternate")
            for name, other in others.items() if isinstance(others, dict) else ():
                if isinstance(other, dict):
                    place = json_pointer("alternate", name, prefix=pointer)
                    places.append((place, f"alternate '{name}' of asset '{key}'", other))
            for place, label, named in places:
                href = named.get("href")
                if not isinstance(href, str) or asset_refers_to_self(node, href, graph):
                    continue
                path = _absent_path(graph, node, href)
                if path is not None:
                    is_store = is_zarr_store_asset({**asset, **named})
                    yield AbsentAsset(node, place, label, href, path, is_store)


def _absent_path(graph: CatalogGraph, node: Node, href: str) -> PurePosixPath | None:
    """The path of a valid relative href that names nothing on disk."""
    if not href.strip() or not is_iri_reference(href) or is_absolute_href(href):
        return None
    if not graph.lacks_target(node, href):
        return None
    path = graph.local_path(node, href)
    if path is None:
        return PurePosixPath(graph.decoded_target(node, href))
    return None if _is_on_disk(graph, path) else path


def _is_on_disk(graph: CatalogGraph, path: PurePosixPath) -> bool:
    """True for a path that exists in a hidden directory, which the walk skips."""
    if not any(part.startswith(".") for part in path.parts):
        return False  # The walk compares letter case, which not every file system does.
    try:
        return os.path.exists(graph.root_path / path)
    except ValueError:  # Before Python 3.14, a name with a null character raises.
        return False


def find_absences(graph: CatalogGraph) -> None:
    """Fill ``graph.absences`` with each absent file of an asset or a link, and ask git why."""
    stores: dict[PurePosixPath, bool] = {}
    directories: set[PurePosixPath] = set()
    for asset in absent_assets(graph):
        is_store = asset.is_store or names_directory(asset.href)
        stores[asset.path] = stores.get(asset.path, False) or is_store
        if names_directory(asset.href):
            directories.add(asset.path)
    for node in graph.iter("catalog", "collection", "item") if graph.base_url is None else ():
        for _index, link in indexed_links_of(node):
            href = link.get("href")
            if link.get("rel") in STRUCTURAL_RELS or not isinstance(href, str):
                continue
            path = _absent_path(graph, node, href)
            if path is not None:
                stores[path] = stores.get(path, False) or names_directory(href)
                if names_directory(href):
                    directories.add(path)
    graph.absences = {
        path: Absence.POINTER if _has_pointer(graph, path) else Absence.MISSING for path in stores
    }
    asked = {
        path: is_store or path.name.lower().endswith(ZARR_SUFFIX)
        for path, is_store in stores.items()
        if graph.absences[path] is Absence.MISSING
        and ".." not in path.parts
        and not os.path.lexists(graph.root_path / path)  # a file or a symlink has the name
    }
    answers, graph.git_error = _ask_git(graph.root_path, asked)
    graph.absences.update(answers)
    for path in directories:
        if answers.get(path) is Absence.MISSING:
            graph.absences[path] = Absence.EMPTY


def _has_pointer(graph: CatalogGraph, path: PurePosixPath) -> bool:
    """True when git-annex or DVC has a pointer in place of the file."""
    try:
        target = Path(os.readlink(graph.root_path / path)).as_posix()
    except (OSError, ValueError):
        target = ""
    if "annex/objects/" in target or ".dvc/cache/" in target:
        return True
    return any(
        graph.file_exists(up.with_name(f"{up.name}.dvc")) for up in path.parents if up.name
    ) or (graph.file_exists(path.with_name(f"{path.name}.dvc")))


def _ask_git(
    root: Path, paths: Mapping[PurePosixPath, bool]
) -> tuple[dict[PurePosixPath, Absence], str | None]:
    """What git says of each path, and why it says nothing of some. A store has the value True.

    No answer: a file that git tracks, one outside a repository, or a catalog that git ignores.
    """
    answers: dict[PurePosixPath, Absence] = {}
    error = None
    if not paths:
        return answers, error
    try:
        own = _repository_of(root)
        if own is None:
            return answers, error
        with tempfile.TemporaryDirectory() as empty:
            git = _Git(Path(empty))
            asked, faults = _by_repository(root, {**paths, ROOT_CATALOG: False})
            answers.update(dict.fromkeys(faults, Absence.UNCLEAR))
            error = next(iter(faults.values()), None)
            for repository, names in sorted(asked.items(), key=lambda entry: entry[0] != own):
                try:
                    found, reason = git.ask(repository, {n: paths.get(p, False) for n, p in names})
                except _GitError as exc:
                    found, reason = dict.fromkeys(dict(names), Absence.UNCLEAR), str(exc)
                error = reason or error
                answers.update((path, found[name]) for name, path in names if name in found)
                if answers.get(ROOT_CATALOG) is Absence.IGNORED:
                    return {}, None
    except (_GitError, OSError) as exc:  # OSError: the system has no place for the directory
        return dict.fromkeys(paths, Absence.UNCLEAR), str(exc)
    return {path: answer for path, answer in answers.items() if path in paths}, error


class _Repository(NamedTuple):
    """A work tree, the directories of its index and of its objects, and the hash of their names."""

    top: Path
    private: Path
    shared: Path
    hashed: str


def _repository_of(directory: Path) -> _Repository | None:
    """The repository that holds the directory, as git finds it, but without its configuration."""
    real = Path(os.path.realpath(directory))
    for top in (real, *real.parents):
        place = top / ".git"
        linked = os.path.isfile(place)  # a linked worktree or a submodule
        try:
            if linked:
                named = place.read_text(encoding="utf-8", errors="surrogateescape")
                place = top / named.removeprefix("gitdir:").strip()
            if os.path.lexists(place / "HEAD"):
                shared = place / "commondir"
                other = shared.read_text(encoding="utf-8") if os.path.isfile(shared) else "."
                shared = place / other.strip()
                return _Repository(top, place, shared, _hash_of(shared / "config"))
        except (OSError, ValueError) as exc:
            raise _GitError(f"{top / '.git'} cannot be read: {exc}") from exc
        if linked:
            raise _GitError(f"{top / '.git'} names a repository that is not there")
    return None


def _hash_of(config: Path) -> str:
    """The hash that git names the objects by. This reads one value, and follows no include."""
    text = config.read_text(encoding="utf-8", errors="replace") if config.is_file() else ""
    return "sha256" if _SHA256.search(text) else "sha1"


def _by_repository(
    root: Path, paths: Mapping[PurePosixPath, bool]
) -> tuple[dict[_Repository, list[tuple[PurePosixPath, PurePosixPath]]], dict[PurePosixPath, str]]:
    """Each path of a repository, as (its name from the top of the work tree, the path).

    The second part has the reason for each path whose repository cannot be read.
    """

    @cache
    def place_of(directory: PurePosixPath) -> PurePosixPath:
        for up in (directory, *directory.parents):
            full = root / up  # os.path accepts a name that is too long for the system
            if os.path.islink(full) or os.path.lexists(full / ".git"):
                return up
        return _HERE

    @cache
    def repository_at(place: PurePosixPath) -> _Repository | None:
        # A symlink can lead to a directory that is not there, or that no repository has.
        return _repository_of(root / place) if os.path.isdir(root / place) else None

    found: dict[_Repository, list[tuple[PurePosixPath, PurePosixPath]]] = {}
    faults: dict[PurePosixPath, str] = {}
    for path in paths:
        place = place_of(path.parent)
        try:
            repository = repository_at(place)
        except _GitError as exc:
            faults[path] = str(exc)
            continue
        if repository is not None:
            start = Path(os.path.realpath(root / place)).relative_to(repository.top)
            name = PurePosixPath(start.as_posix()) / path.relative_to(place)
            found.setdefault(repository, []).append((name, path))
    return found, faults


class _Git:
    """Git, in an empty repository of its own.

    The configuration of a repository can name programs, so git never reads that of the catalog.
    """

    def __init__(self, empty: Path) -> None:
        git = shutil.which("git")
        if git is None:
            raise _GitError("git is not installed")
        if not os.path.isabs(git):  # It can be a file of the catalog.
            raise _GitError(
                f"rashid does not run {git}, whose place depends on the current directory"
            )
        # The ignore file of one user says nothing about the repository.
        self._command = [git, "-c", "core.excludesFile="]
        self._end = time.monotonic() + _TIMEOUT
        self._empty = empty
        self._hash = ""

    def ask(
        self, repository: _Repository, paths: Mapping[PurePosixPath, bool]
    ) -> tuple[dict[PurePosixPath, Absence], str | None]:
        """What git says of each path that it does not track, and why it does not know some."""
        if repository.hashed != self._hash:
            self._hash = repository.hashed
            (self._empty / self._hash).mkdir(exist_ok=True)
            names = {"GIT_DEFAULT_HASH": self._hash}
            self._run(self._empty, names, "init", "-q", "--template=")
        left_out, tracked, submodules = self._index(repository)
        ignored, refused = self._ignored(repository, paths)
        found: dict[PurePosixPath, Absence] = {}
        reason = None
        for path in paths:
            if path in tracked:
                continue
            if path in left_out:
                found[path] = Absence.SPARSE
            elif not submodules.isdisjoint(path.parents):
                found[path] = Absence.UNCLEAR
                reason = "the clone does not have the submodule that holds the file"
            elif path in ignored:
                found[path] = Absence.IGNORED
            elif path in refused:
                found[path] = Absence.UNCLEAR
                reason = refused[path]
            elif any(up / ".gitignore" in left_out for up in path.parents):
                found[path] = Absence.UNCLEAR
                reason = "the sparse checkout leaves out a .gitignore that can name the file"
            else:
                found[path] = Absence.MISSING
        return found, reason

    def _index(
        self, repository: _Repository
    ) -> tuple[set[PurePosixPath], set[PurePosixPath], set[PurePosixPath]]:
        """What a sparse checkout leaves out, what else git tracks, and the submodules."""
        left_out: set[PurePosixPath] = set()
        tracked: set[PurePosixPath] = set()
        submodules: set[PurePosixPath] = set()
        names = {
            "GIT_INDEX_FILE": str(repository.private / "index"),
            "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(repository.shared / "objects"),
        }
        answer = self._run(repository.top, names, "ls-files", "-t", "-s", "-z")
        for entry in os.fsdecode(answer).split("\0")[:-1]:
            facts, _, name = entry.partition("\t")
            mark, mode, *_ = facts.split(" ")
            path = PurePosixPath(name)
            (left_out if mark == _LEFT_OUT else tracked).update((path, *path.parents))
            if mode == _SUBMODULE:
                submodules.add(path)
        return left_out, tracked, submodules

    def _ignored(
        self, repository: _Repository, paths: Mapping[PurePosixPath, bool]
    ) -> tuple[set[PurePosixPath], dict[PurePosixPath, str]]:
        """The paths that a pattern matches, and why git refuses others; git reads no index here."""
        names = {
            name: path for path, is_store in paths.items() for name in _wire_names(path, is_store)
        }
        arguments = ("check-ignore", "--no-index", "-v", "-z", "--stdin")
        ignored: set[PurePosixPath] = set()
        refused: dict[PurePosixPath, str] = {}
        batches = [list(names)] if names else []
        while batches:
            batch = batches.pop()
            request = b"".join(name + b"\0" for name in batch)
            try:
                answer = self._run(repository.top, {}, *arguments, request=request)
            except _GitError as exc:
                if time.monotonic() >= self._end:
                    raise
                # One name can end the call, so each half of the names gets a call of its own.
                half = len(batch) // 2
                if half:
                    batches += (batch[:half], batch[half:])
                else:
                    refused[names[batch[0]]] = str(exc)
                continue
            # Four fields for each name that a pattern matches: file, line, pattern, and name.
            fields = iter(answer.split(b"\0"))
            ignored.update(
                names[name]
                for _file, _line, pattern, name in zip(fields, fields, fields, fields, strict=False)
                if name in names and not pattern.startswith(b"!") and _explains(pattern, name)
            )
        return ignored, refused

    def _run(
        self, top: Path, names: Mapping[str, str], *arguments: str, request: bytes = b""
    ) -> bytes:
        """What one git command says from the top of a work tree."""
        kept = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        own = {
            "GIT_DIR": str(self._empty / self._hash),
            "GIT_WORK_TREE": str(top),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(self._empty / "no-settings"),
            "GIT_ALLOW_PROTOCOL": "none",  # also where git does not know GIT_NO_LAZY_FETCH
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C",
        }
        try:
            # Each command is fixed and uses no shell, and the paths go to stdin.
            answer = subprocess.run(  # nosec B603
                [*self._command, *arguments],
                cwd=top,
                input=request,
                env={**kept, **own, **names},
                capture_output=True,
                check=False,
                timeout=max(0, self._end - time.monotonic()),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise _GitError(f"git {arguments[0]} failed: {exc}") from exc
        said = answer.stderr.decode(errors="replace").strip().splitlines()
        # check-ignore says with 1 that it ignores none. ls-files skips a part that it cannot read.
        faults = [line for line in said if line.startswith(("error:", "fatal:"))]
        if answer.returncode not in (0, 1) or faults:
            raise _GitError(
                faults[0] if faults else f"git {arguments[0]} ended: {answer.returncode}"
            )
        return answer.stdout


def _explains(pattern: bytes, name: bytes) -> bool:
    """True unless git matched the name as a directory with a pattern that is not for directories.

    The plain name then says more, because an exception such as ``!*.csv`` can apply to it.
    """
    return not name.endswith(b"/") or pattern.endswith(b"/")


def _wire_names(path: PurePosixPath, is_store: bool) -> list[bytes]:
    """The names to ask git for, or none for a name that no file can have.

    Nothing says whether an absent path was a directory, which a pattern such as ``tiles/`` needs.
    """
    try:
        name = os.fsencode(f"./{path}")  # The prefix keeps a leading colon or dash literal.
    except UnicodeEncodeError:
        return []
    if b"\0" in name:
        return []
    return [name + b"/c", name + b"/", name] if is_store else [name, name + b"/"]
