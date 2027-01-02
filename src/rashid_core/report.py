"""Aggregated validation results and their JSON representation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from rashid_core import _package, _profile
from rashid_core.model import Finding, Severity
from rashid_core.registry import describe


@dataclass(frozen=True)
class RuleSummary:
    """How often one check fired at one severity, and over how many files.

    ``description`` is the check's one-line requirement, empty when the id is not registered.
    """

    rule_id: str
    severity: Severity
    count: int
    file_count: int
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return {
            "rule_id": self.rule_id,
            "severity": self.severity.value,
            "count": self.count,
            "file_count": self.file_count,
            "description": self.description,
        }


@dataclass
class LinkCoverage:
    """What the live pass learned about the links with one ``rel`` to one host of somebody else."""

    rel: str
    host: str
    served: int = 0
    absent: int = 0
    denied: int = 0
    unreachable: int = 0
    other: int = 0
    not_checked: int = 0


#: The hosting checks a live report states as run, sampled (some files stand for all), or not_run.
HOSTING_CHECKS = (
    "anonymous_access",
    "content_type",
    "range",
    "cors",
    "http_version",
    "size",
    "links",
    "external_links",
)


@dataclass
class LiveCoverage:
    """What the live pass learned about each declared asset; every asset counts in one of six.

    ``size_checked`` and ``range_checked`` count the assets whose size or ranges were judged too.
    """

    served: int = 0
    absent: int = 0
    denied: int = 0
    unreachable: int = 0
    other: int = 0
    not_probed: int = 0
    size_checked: int = 0
    range_checked: int = 0
    external_links: list[LinkCoverage] = field(default_factory=list)
    base_url: str | None = None
    checked_at: str | None = None  # RFC 3339, in UTC
    checks: dict[str, str] = field(default_factory=lambda: dict.fromkeys(HOSTING_CHECKS, "not_run"))

    @property
    def declared(self) -> int:
        """Every asset that a readable collection or item declares."""
        answered = self.served + self.absent + self.denied + self.other
        return answered + self.unreachable + self.not_probed

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        counts = asdict(self)
        links = counts.pop("external_links")
        hosting = {name: counts.pop(name) for name in ("base_url", "checked_at", "checks")}
        return {
            "hosting": hosting,
            "assets": {"declared": self.declared, **counts},
            "external_links": links,
        }


@dataclass
class DataCoverage:
    """Which files the data pass could read: ``all``, ``local``, or ``none`` when it did not run.

    With a caller's own reader or validator the scope is None, as rashid does not know.
    """

    scope: str | None = "none"

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return {"scope": self.scope}


@dataclass(frozen=True)
class NotChecked:
    """Something that a run left out: how many of what, and the option or the fact behind it.

    The report schema defines each field; ``names`` holds rule ids, ``total`` counts collections.
    """

    what: str
    count: int
    reason: str
    names: tuple[str, ...] = ()
    total: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return {**asdict(self), "names": list(self.names)}


# The JSON Schema of Report.to_dict(), shipped at _schemas/report/<version>/.
REPORT_VERSION = "1.1.0"
REPORT_SCHEMA_URI = f"https://schemas.portolan-sdi.org/rashid/report/v{REPORT_VERSION}/schema.json"

# Loudest first: errors before warnings before infos.
_SEVERITY_RANK = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}


@dataclass
class Report:
    """Aggregate of all findings from one validation run, plus the ``passes`` that ran.

    ``live`` is set by a live pass; ``not_checked`` lists what the run left out.
    """

    findings: list[Finding] = field(default_factory=list)
    files_checked: int = 0
    declared_profile: str | None = None  # the one profile schema URI that the root declares
    passes: tuple[str, ...] = ()
    live: LiveCoverage | None = None
    data: DataCoverage = field(default_factory=DataCoverage)
    not_checked: list[NotChecked] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when no ERROR-severity finding was produced."""
        return not any(f.severity is Severity.ERROR for f in self.findings)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    @property
    def infos(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.INFO]

    def by_rule(self) -> list[RuleSummary]:
        """Findings collapsed to one row per (rule id, severity), loudest first.

        Rows sort by severity, then count descending, then rule id.
        """
        counts: dict[tuple[str, Severity], int] = {}
        paths: dict[tuple[str, Severity], set[str]] = {}
        for finding in self.findings:
            key = (finding.rule_id, finding.severity)
            counts[key] = counts.get(key, 0) + 1
            paths.setdefault(key, set()).add(finding.path)

        summaries = [
            RuleSummary(
                rule_id=rule_id,
                severity=severity,
                count=count,
                file_count=len(paths[(rule_id, severity)]),
                description=describe(rule_id),
            )
            for (rule_id, severity), count in counts.items()
        ]
        summaries.sort(key=lambda s: (_SEVERITY_RANK[s.severity], -s.count, s.rule_id))
        return summaries

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict for machine output.

        The shape follows the JSON Schema at ``REPORT_SCHEMA_URI``.
        """
        return {
            "$schema": REPORT_SCHEMA_URI,
            "report_version": REPORT_VERSION,
            "validator": {
                "name": "rashid",
                "version": _package.version(),
                "spec_commit": _profile.spec_commit(),
                "bundled_profiles": list(_profile.bundled_profile_versions()),
                "applied_profile": _profile.newest_profile_version(),
                "declared_profile": self.declared_profile,
                "passes": list(self.passes),
            },
            "passed": self.passed,
            "files_checked": self.files_checked,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "info_count": len(self.infos),
            "summary": {
                "by_severity": {
                    "error": len(self.errors),
                    "warning": len(self.warnings),
                    "info": len(self.infos),
                },
                "by_rule": [s.to_dict() for s in self.by_rule()],
            },
            "data": self.data.to_dict(),
            "not_checked": [left_out.to_dict() for left_out in self.not_checked],
            **({} if self.live is None else {"live": self.live.to_dict()}),
            "findings": [f.to_dict() for f in self.findings],
        }
