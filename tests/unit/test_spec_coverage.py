"""The spec-coverage gate: the manifest's requirements have checks, or a stated reason for none.

docs/development.md describes the gate; the manifest is tests/fixtures/requirements.yaml.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import tests.unit.test_may_permissions as may_permissions
from rashid_core import ids, registry
from rashid_core.model import Severity
from rashid_core.registry import CHECKS

pytestmark = pytest.mark.unit

_TESTS_DIR = Path(__file__).resolve().parent.parent
_MANIFEST = _TESTS_DIR / "fixtures" / "requirements.yaml"

# The spec repo validates the manifest's fixed field order, so a regex scan is
# reliable and keeps rashid free of a YAML dependency.
_COMMENTS = r"(?:\s*#[^\n]*\n)*"
_ENTRY = re.compile(
    r"- id: (PORTO-[A-Z]+-\d{3})\s*\n"
    + _COMMENTS
    + r"\s+severity: (MUST|SHOULD|MAY)\s*\n"
    + _COMMENTS
    + r"\s+enforcement: (validator|process)\s*\n"
    + r"(?:"
    + _COMMENTS
    + r"\s+status: (incubating)\s*\n)?"
)
_ID_LINE = re.compile(r"^\s*- id:", re.MULTILINE)
INCUBATING = "incubating"

# MUSTs the spec itself pins below ERROR. An entry that stops being needed
# fails the gate, so the table cannot rot.
_SEVERITY_EXCEPTIONS: dict[str, str] = {
    # core.md, Conformance and Versioning: a schema-URI mismatch "is a warning,
    # not an error" (PTL-CNF-002).
    "PORTO-CORE-010": "spec pins the schema-URI mismatch to a warning",
    # core.md, Human-Readable Titles: "because heuristics misfire, the finding
    # is a warning, not an error." (PTL-TTL-002)
    "PORTO-CORE-038": "spec pins the heuristic readability finding to a warning",
    # Same clause: PORTO-CORE-040's own MUST ("it MUST flag") is discharged by
    # PTL-TTL-002 flagging at the warning severity the sentence prescribes.
    "PORTO-CORE-040": "spec pins the heuristic readability finding to a warning",
}

# Process rules that no check cites, each with the reason. A rule that gets a check, or that
# leaves the process class, fails the gate until its entry goes.
_PROCESS_REASONS: dict[str, str] = {
    "PORTO-CORE-011": "It binds the validator. --no-data --no-live runs the metadata passes alone.",
    "PORTO-CORE-012": "It permits a catalog without versions.json, so no catalog can break it.",
    "PORTO-CORE-020": "Only the meaning of a custom field shows that it repeats an extension.",
    "PORTO-CORE-024": "Most https URLs do not show whether the data also has a bucket URL.",
    "PORTO-CORE-048": "Only the publisher knows who processed or licensed the data.",
    "PORTO-CORE-064": "'Many' and 'complex' are judgments. PTL-DAT-020 checks the descriptions.",
    "PORTO-CORE-065": "The spec says that metadata cannot decide it. PTL-VIZ-004 gives the advice.",
    "PORTO-CORE-074": "It permits a logo link. The PTL-LNK icon rules check the form of one.",
    "PORTO-FMT-002": "Only the upstream site shows whether the original is a direct download.",
    "PORTO-FMT-003": "Only the publisher knows which alternate formats exist.",
    "PORTO-FMT-010": "It applies when the source does not render directly, which is a judgment.",
    "PORTO-FMT-018": "The spec gives no form for such a path. Where partition:strategy is h3, s2 or quadkey,"
    " a path could show its cell, but rashid does not check it.",
    "PORTO-FMT-019": "No portolan-cli version writes the glob into the description yet.",
    "PORTO-FMT-022": "'A clear meaning to users' is a judgment. partition:strategy can say h3 or s2, but"
    " rashid does not check that such partitions are not items.",
    "PORTO-FMT-032": "It needs a comparison with every pixel. Only --deep-raster reads every pixel, and it"
    " does not compare the statistics.",
    "PORTO-FMT-038": "No field says that two files join, and the README is free text.",
    "PORTO-FMT-039": "The spec does not support point clouds yet.",
    "PORTO-FMT-049": "Only the producer can declare that pixels are categories.",
    "PORTO-FMT-055": "It binds software that draws the raster.",
    "PORTO-FMT-056": "It permits a tool to fill in a field, so no catalog can break it.",
    "PORTO-FMT-058": "It binds clients that draw the raster.",
    "PORTO-FMT-059": "Only the producer can declare that pixels are measurements.",
    "PORTO-FMT-069": "The spec has no closed list of projections that suit web maps.",
    "PORTO-FMT-070": "No field says which items form one mosaic. PTL-VIZ-007 checks for one overview.",
    "PORTO-FMT-071": "It permits more overviews, so no catalog can break it.",
    "PORTO-FMT-074": "It needs every pixel, and the full rectangle is often the right footprint.",
    "PORTO-FMT-078": "The README is free text, and no field says that descriptions do not exist.",
    "PORTO-FMT-079": "A check could find placeholder words or a copied column name, but on published data it"
    " also reports true descriptions.",
    "PORTO-FMT-080": "Only the publisher knows what the tools can write.",
    "PORTO-FMT-082": "It points to a guide. Other rules have the parts that a check can measure.",
    "PORTO-ZARR-015": "A store does not record which group an append wrote to.",
    "PORTO-ZARR-019": "Only chunk data shows partial coverage, and rashid reads no chunk data.",
    "PORTO-ZARR-022": "No field says that one store is a copy of another.",
}

_RANK = {Severity.INFO: 0, Severity.WARNING: 1, Severity.ERROR: 2}


def _manifest_entries() -> list[tuple[str, str, str, str]]:
    """(id, severity, enforcement, status) from the vendored manifest.

    ``status`` is ``"incubating"`` or empty.
    """
    text = _MANIFEST.read_text(encoding="utf-8")
    entries = _ENTRY.findall(text)
    # A field-order or ID-family change upstream must fail here, not drop entries.
    assert len(entries) == len(_ID_LINE.findall(text)), "manifest scan skipped some entries"
    assert len(entries) > 100, "manifest scan found suspiciously few entries"
    return entries


def _checks() -> dict[str, tuple[tuple[str, ...], Severity]]:
    """Every check: id -> (cited manifest IDs, strongest severity)."""
    return {info.id: (info.spec_ids, info.severity) for info in CHECKS.values()}


def _citations() -> dict[str, list[tuple[str, Severity]]]:
    """Manifest ID -> the (check id, severity) pairs citing it."""
    cited: dict[str, list[tuple[str, Severity]]] = {}
    for check_id, (spec_ids, severity) in _checks().items():
        for spec_id in spec_ids:
            cited.setdefault(spec_id, []).append((check_id, severity))
    return cited


def test_manifest_ids_are_unique() -> None:
    ids = [entry[0] for entry in _manifest_entries()]
    assert len(ids) == len(set(ids))


def test_documented_rule_groups_match_the_registry() -> None:
    rules_doc = _TESTS_DIR.parent / "docs" / "rules.md"
    groups = re.findall(
        r"\| `(PTL-[A-Z]{3})` \| ([\d–, ]+) \|",
        rules_doc.read_text(encoding="utf-8"),
    )
    documented = {
        f"{prefix}-{number:03d}"
        for prefix, ranges in groups
        for segment in ranges.split(", ")
        for bounds in [segment.split("–")]
        for number in range(int(bounds[0]), int(bounds[-1]) + 1)
    }
    assert documented == set(CHECKS)


def test_every_validator_must_and_should_is_cited() -> None:
    cited = _citations()
    missing = [
        f"{req_id} ({severity})"
        for req_id, severity, enforcement, _status in _manifest_entries()
        if enforcement == "validator" and severity in ("MUST", "SHOULD") and req_id not in cited
    ]
    assert not missing, f"validator requirements cited by no check: {missing}"


def _validator_mays() -> list[str]:
    """Every ``MAY`` requirement the manifest assigns to the validator."""
    return [
        req_id
        for req_id, severity, enforcement, _status in _manifest_entries()
        if enforcement == "validator" and severity == "MAY"
    ]


def test_every_validator_may_is_cited_or_has_a_permission_test() -> None:
    """A MAY is a permission, so the proof is that rashid does not report it.

    A check citing it also counts, as for a MAY that lets a validator say something.
    """
    cited = _citations()
    covered = set(cited) | set(may_permissions.PERMISSION_TESTS)
    missing = [req_id for req_id in _validator_mays() if req_id not in covered]
    assert not missing, (
        "validator MAY requirements with neither a citation nor a permission test: "
        f"{missing}; add one to tests/unit/test_may_permissions.py"
    )


def test_every_permission_test_named_in_the_registry_exists() -> None:
    """The registry cannot outlive the tests it names.

    Deleting a test fails here; deleting its entry too fails the coverage gate above.
    """
    for req_id, name in may_permissions.PERMISSION_TESTS.items():
        test = getattr(may_permissions, name, None)
        assert callable(test), f"{req_id} names a permission test that does not exist: {name}"
        assert name.startswith("test_"), f"{req_id} names {name}, which pytest will not collect"


def test_permission_tests_claim_only_validator_mays() -> None:
    """An entry for a requirement that is not a validator MAY is stale."""
    mays = set(_validator_mays())
    stale = [req_id for req_id in may_permissions.PERMISSION_TESTS if req_id not in mays]
    assert not stale, f"permission tests claim requirements that are not validator MAYs: {stale}"


def test_every_process_rule_is_cited_or_has_a_reason() -> None:
    """The process class does not excuse silence: a check cites the rule, or a reason says why not."""
    process = {
        req_id for req_id, _sev, enforcement, _st in _manifest_entries() if enforcement == "process"
    }
    cited, reasons = set(_citations()), set(_PROCESS_REASONS)
    silent = sorted(process - cited - reasons)
    assert not silent, f"process requirements with neither a check nor a reason: {silent}"
    both = sorted(cited & reasons)
    assert not both, f"requirements with a check and a reason for no check: {both}"
    stale = sorted(reasons - process)
    assert not stale, f"reasons for requirements that are not in the process class: {stale}"
    short = sorted(key for key, reason in _PROCESS_REASONS.items() if len(reason.split()) < 5)
    assert not short, f"process requirements with a placeholder for a reason: {short}"


def test_every_cited_id_exists_in_the_manifest() -> None:
    known = {entry[0] for entry in _manifest_entries()}
    unknown = [
        f"{check_id} cites {spec_id}"
        for check_id, (spec_ids, _severity) in _checks().items()
        for spec_id in spec_ids
        if spec_id not in known
    ]
    assert not unknown, f"checks cite IDs absent from the manifest: {unknown}"


def test_severity_mapping() -> None:
    cited = _citations()
    floors = {"MUST": _RANK[Severity.ERROR], "SHOULD": _RANK[Severity.WARNING]}
    weak: list[str] = []
    for req_id, severity, enforcement, status in _manifest_entries():
        if enforcement != "validator" or req_id not in cited:
            continue
        strongest = max(_RANK[s] for _c, s in cited[req_id])
        if status == INCUBATING:
            if strongest > _RANK[Severity.WARNING]:
                weak.append(f"{req_id} is incubating but a citation is above WARNING")
            elif severity != "MAY" and strongest < _RANK[Severity.WARNING]:
                weak.append(
                    f"{req_id} ({severity}, incubating) strongest citation is below WARNING"
                )
            continue
        if severity not in floors:
            continue
        if req_id in _SEVERITY_EXCEPTIONS:
            # An exception whose check now errors is stale and must be removed.
            assert severity == "MUST", f"{req_id}: exceptions are for MUST entries"
            assert strongest < _RANK[Severity.ERROR], f"stale severity exception: {req_id}"
            assert strongest >= _RANK[Severity.WARNING], f"{req_id} not even warned about"
            continue
        if strongest < floors[severity]:
            weak.append(f"{req_id} ({severity}) strongest citation is below the floor")
    assert not weak, weak


def test_incubating_requirements_are_enforced_by_incubating_checks() -> None:
    """A check citing incubating text must be in a family that cannot error.

    Otherwise it would pass the severity floors above yet still fail a catalog.
    """
    statuses = {req_id: status for req_id, _sev, _enf, status in _manifest_entries()}
    stray = [
        f"{check_id} cites {spec_id}"
        for check_id, (spec_ids, _severity) in _checks().items()
        for spec_id in spec_ids
        if statuses.get(spec_id) == INCUBATING and not registry.is_incubating(check_id)
    ]
    assert not stray, f"incubating requirements enforced by conformance checks: {stray}"


def _constant_aliases() -> dict[str, set[str]]:
    """Check id -> the module-constant names tests may reference it by."""
    aliases: dict[str, set[str]] = {}
    for name, value in vars(ids).items():
        if isinstance(value, str) and re.fullmatch(r"PTL-[A-Z]{3}-\d{3}", value):
            aliases.setdefault(value, set()).add(name)
    return aliases


def test_every_citing_check_is_exercised_by_a_test() -> None:
    corpus = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(_TESTS_DIR.rglob("*.py"))
        if path.name != Path(__file__).name
    )
    aliases = _constant_aliases()
    untested = [
        check_id
        for check_id, (spec_ids, _severity) in _checks().items()
        if spec_ids
        and check_id not in corpus
        and not any(name in corpus for name in aliases.get(check_id, ()))
    ]
    assert not untested, f"checks citing spec IDs but referenced by no test: {untested}"
