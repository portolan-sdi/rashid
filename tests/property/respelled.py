"""Rewrite the links and assets of a written catalog, and compare reports before and after."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core.registry import CHECKS
from tests.conftest import mutate_json
from tests.property import breakers_core  # noqa: F401 - register the breakers
from tests.property.registry import BREAKERS, Target

#: One finding without its message, which can quote the text that a test rewrites.
Found = tuple[str, str, str | None, str]
#: Rewrites one link or asset in place, given the directory of its document.
Respell = Callable[[dict[str, Any], str], None]

#: One seed rather than many draws: a large catalog has hundreds of names to rewrite.
RANDOMS = st.integers(0, 2**32 - 1).map(random.Random)
METADATA_BREAKERS = sorted(
    check_id for check_id in BREAKERS if CHECKS[check_id].stage == "metadata"
)


def break_one(root: Path, check_id: str) -> None:
    """Apply one breaker, whose options must not matter to a metadata run."""
    assert not isinstance(BREAKERS[check_id](root), Target)


def found(root: Path) -> Counter[Found]:
    """The findings of the metadata rules, without the extension schemas."""
    options = replace(ValidationOptions(), data=False, extensions=False)
    return Counter(
        (f.rule_id, f.path, f.json_pointer, f.severity.name)
        for f in validate(root, options=options).findings
    )


def respell(root: Path, change: Respell) -> None:
    """Apply ``change`` to each link and asset of each STAC object below ``root``."""
    for path in sorted(root.rglob("*.json")):
        if "stac_version" not in json.loads(path.read_text(encoding="utf-8")):
            continue
        directory = path.relative_to(root).parent.as_posix()

        def mutate(data: dict[str, Any], directory: str = directory) -> None:
            for entry in (*data.get("links", []), *data.get("assets", {}).values()):
                change(entry, directory)

        mutate_json(path, mutate)
