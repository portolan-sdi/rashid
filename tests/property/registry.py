"""Shared contract for the property tests: one breaker per check ID, and where it must report.

A breaker edits a valid tree at ``root`` to violate its rule and returns options or a Target.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from rashid_core import ValidationOptions, ids
from rashid_core.report import Report


class Target(NamedTuple):
    """Validate ``location`` with ``options`` instead of the tree's root path."""

    location: str | Path
    options: ValidationOptions


class Site(NamedTuple):
    """Where a finding points: an object's path from the catalog root, and a JSON pointer in it."""

    path: str
    pointer: str | None = None


Breaker = Callable[[Path], ValidationOptions | Target | None]
Locate = Callable[[Path], Path]
#: Names the expected sites, one per finding. It reads the valid tree, before the breaker edits it.
Where = Callable[[Path], list[Site]]

BREAKERS: dict[str, Breaker] = {}
#: The sites of each breaker; None when one fault of a host is reported on a file rashid picks.
SITES: dict[str, Where | None] = {}

#: Check IDs no catalog contents can trigger, each with the reason.
UNBREAKABLE: dict[str, str] = {
    ids.DAT_STORAGE_SCHEME: "it needs a 404 from Amazon S3; test_partition_buckets.py covers it",
}


def at(locate: Locate, *pointers: str | None) -> Where:
    """One finding per pointer in the object ``locate`` names; no pointer stands for None."""
    return lambda root: [
        Site(locate(root).relative_to(root).as_posix(), pointer) for pointer in pointers or (None,)
    ]


def whole_catalog(root: Path) -> Path:
    """The catalog as a whole, for a finding about no single object."""
    return root


def root_catalog(root: Path) -> Path:
    return root / "catalog.json"


def last_link(document: Path, rel: str) -> int:
    """The index of the last ``rel`` link of ``document``."""
    links = json.loads(document.read_text(encoding="utf-8"))["links"]
    return max(index for index, link in enumerate(links) if link["rel"] == rel)


def at_last_link(locate: Locate, rel: str, member: str) -> Where:
    """One finding on ``member`` of the last ``rel`` link in the object ``locate`` names."""
    return lambda root: at(locate, f"/links/{last_link(locate(root), rel)}/{member}")(root)


def new_sites(check_id: str, before: Report, after: Report) -> Counter[Site]:
    """Where ``after`` reports ``check_id`` and ``before`` does not, counting each finding."""

    def found(report: Report) -> Counter[tuple[Site, str]]:
        return Counter(
            (Site(f.path, f.json_pointer), f.message)
            for f in report.findings
            if f.rule_id == check_id
        )

    return Counter(site for site, _message in (found(after) - found(before)).elements())


def breaks(check_id: str, where: Where | None) -> Callable[[Breaker], Breaker]:
    """Register ``fn`` as the breaker for ``check_id``; a duplicate ID fails."""

    def register(fn: Breaker) -> Breaker:
        assert check_id not in BREAKERS, f"duplicate breaker for {check_id}"
        BREAKERS[check_id] = fn
        SITES[check_id] = where
        return fn

    return register
