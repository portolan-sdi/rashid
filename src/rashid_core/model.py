"""Validation findings and JSON pointers.

A rule emits zero or more findings; the absence of findings is a pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Severity(Enum):
    """Severity of a finding: ERROR breaks a MUST, WARNING a SHOULD or an excepted MUST.

    INFO is a suggestion the validator cannot fully decide from metadata.
    """

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


def json_pointer(*tokens: str | int, prefix: str = "") -> str:
    """Build an RFC 6901 pointer, optionally extending an already-encoded prefix."""
    return prefix + "".join(
        "/" + str(token).replace("~", "~0").replace("/", "~1") for token in tokens
    )


@dataclass(frozen=True)
class Finding:
    """A single defect found in a single object; ``path`` is POSIX, relative to the catalog root.

    ``expected``, ``actual``, and ``data`` are JSON-serializable; mutable ones make it unhashable.
    """

    rule_id: str
    severity: Severity
    message: str
    path: str
    object_id: str | None = None
    json_pointer: str | None = None
    fix_hint: str | None = None
    expected: Any | None = None
    actual: Any | None = None
    data: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict, omitting empty optionals."""
        d: dict[str, Any] = {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "message": self.message,
            "path": self.path,
        }
        if self.object_id is not None:
            d["object_id"] = self.object_id
        if self.json_pointer is not None:
            d["json_pointer"] = self.json_pointer
        if self.fix_hint is not None:
            d["fix_hint"] = self.fix_hint
        if self.expected is not None:
            d["expected"] = _serializable(self.expected)
        if self.actual is not None:
            d["actual"] = _serializable(self.actual)
        if self.data is not None:
            d["data"] = {key: _serializable(value) for key, value in self.data.items()}
        return d


def _serializable(value: Any) -> Any:
    """``value`` as JSON can hold it, or a text when it has more levels than Python can follow."""
    try:
        return _finite(value)
    except RecursionError:
        return "a value with too many levels to show"


def _finite(value: Any) -> Any:
    """``value`` with text for each NaN and infinity, such as 1e400, which JSON cannot hold."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return dict(zip(value, map(_finite, value.values()), strict=True))
    if isinstance(value, (list, tuple)):
        return list(map(_finite, value))  # map adds no Python frame for each level.
    return value
