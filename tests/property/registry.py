"""Shared contract for the property tests: one breaker per check ID.

A breaker edits a valid tree at ``root`` to violate its rule and returns options or a Target.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from rashid_core import ValidationOptions, ids


class Target(NamedTuple):
    """Validate ``location`` with ``options`` instead of the tree's root path."""

    location: str | Path
    options: ValidationOptions


Breaker = Callable[[Path], ValidationOptions | Target | None]

BREAKERS: dict[str, Breaker] = {}

#: Check IDs no catalog contents can trigger, each with the reason.
UNBREAKABLE: dict[str, str] = {
    ids.DAT_STORAGE_SCHEME: "it needs a 404 from Amazon S3; test_partition_buckets.py covers it",
}


def breaks(check_id: str) -> Callable[[Breaker], Breaker]:
    """Register ``fn`` as the breaker for ``check_id``; a duplicate ID fails."""

    def register(fn: Breaker) -> Breaker:
        assert check_id not in BREAKERS, f"duplicate breaker for {check_id}"
        BREAKERS[check_id] = fn
        return fn

    return register
