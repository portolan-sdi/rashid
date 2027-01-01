"""Shared asset defects and ordered result aggregation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rashid_core.model import Severity, json_pointer


@dataclass(frozen=True)
class DataDefect:
    """One byte-vs-metadata mismatch for one asset; :func:`validate_data` makes it a Finding.

    ``asset_key`` and ``field`` locate it; a node-level defect sets ``json_pointer`` instead.
    """

    rule_id: str
    severity: Severity
    message: str
    asset_key: str
    field: str | None = None
    json_pointer: str | None = None
    expected: Any | None = None
    actual: Any | None = None
    fix_hint: str | None = None


class DataResults:
    """Finding sources; each build derives shared-field and partition results anew."""

    def __init__(self) -> None:
        self._sources: list[tuple[DataDefect, int | None]] = []

    def extend(self, defects: list[DataDefect], *, partition_total: int | None = None) -> None:
        self._sources.extend((defect, partition_total) for defect in defects)

    def build(self) -> list[DataDefect]:
        groups: dict[tuple[object, ...], list[DataDefect]] = {}
        totals: dict[tuple[object, ...], int] = {}
        signature: tuple[object, ...]
        for index, (defect, total) in enumerate(self._sources):
            if total is not None:
                signature = ("partition", defect.rule_id, defect.severity)
                totals[signature] = total
            elif defect.json_pointer is not None:
                signature = ("field", defect.rule_id, defect.json_pointer, defect.message)
            else:
                signature = ("asset", index)
            groups.setdefault(signature, []).append(defect)
        results: list[DataDefect] = []
        for signature, members in groups.items():
            first = members[0]
            if signature[0] != "partition":
                results.append(first)
                continue
            files = {member.asset_key for member in members}
            own = (member.message for member in members if member.asset_key == first.asset_key)
            message = "; ".join(dict.fromkeys(own))
            if len(files) > 1:
                message = (
                    f"{len(files)} of {totals[signature]} partition files fail this check; "
                    f"e.g. {message}"
                )
            results.append(
                DataDefect(
                    first.rule_id,
                    first.severity,
                    message,
                    "",
                    json_pointer=json_pointer("partition:glob"),
                    fix_hint=first.fix_hint,
                )
            )
        return results
