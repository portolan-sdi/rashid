"""The --json report matches its published JSON Schema."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from importlib import resources
from typing import Any

import pytest
from click.testing import CliRunner
from jsonschema import Draft202012Validator

from rashid_core import ValidationOptions, _profile, validate
from rashid_core.cli import _LEFT_OUT, _REASONS, main
from rashid_core.report import (
    HOSTING_CHECKS,
    REPORT_SCHEMA_URI,
    REPORT_VERSION,
    DataCoverage,
    LinkCoverage,
    LiveCoverage,
    NotChecked,
    Report,
)
from tests.conftest import PORTOLAN_URI, CatalogBuilder, default_asset, mutate_json

pytestmark = pytest.mark.unit


def _schema() -> dict[str, Any]:
    path = resources.files("rashid_core").joinpath(f"_schemas/report/v{REPORT_VERSION}/schema.json")
    schema: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return schema


def _cli_report(args: list[str]) -> dict[str, Any]:
    result = CliRunner().invoke(main, args)
    assert result.exit_code in (0, 1), result.output
    report: dict[str, Any] = json.loads(result.stdout)
    return report


def test_the_schema_is_valid_and_names_the_uri_the_report_cites() -> None:
    schema = _schema()
    Draft202012Validator.check_schema(schema)
    assert schema["$id"] == REPORT_SCHEMA_URI
    assert f"/v{REPORT_VERSION}/" in REPORT_SCHEMA_URI


@pytest.mark.parametrize("timings", [False, True])
def test_a_clean_report_matches_the_schema(catalog: CatalogBuilder, timings: bool) -> None:
    catalog.collection("roads")
    args = [*(["--timings"] if timings else []), "check", "--json", str(catalog.write())]
    report = _cli_report(args)
    Draft202012Validator(_schema()).validate(report)
    assert report["$schema"] == REPORT_SCHEMA_URI
    assert ("meta" in report) is timings


def test_a_report_with_findings_matches_the_schema(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(root / "roads" / "collection.json", lambda d: d.pop("license"))
    report = _cli_report(["check", "--json", "--schema", str(root)])
    assert report["findings"]
    Draft202012Validator(_schema()).validate(report)


def test_a_live_report_states_its_coverage(catalog: CatalogBuilder) -> None:
    """The block follows the schema, and its text form says the same."""
    catalog.collection("roads", assets={"data": default_asset()})
    root = str(catalog.write())
    report = _cli_report(["check", "--json", "--no-data", "--live", root])
    Draft202012Validator(_schema()).validate(report)
    assert report["live"]["assets"]["declared"] == report["live"]["assets"]["not_probed"] == 1

    hosting = report["live"]["hosting"]
    assert datetime.fromisoformat(hosting["checked_at"]).utcoffset() == timedelta(0)
    assert hosting["base_url"] is None
    assert hosting["checks"] == dict.fromkeys(HOSTING_CHECKS, "not_run")

    text = CliRunner().invoke(main, ["check", "--no-data", "--live", root]).output
    assert "Live: 1 asset(s) declared: 1 not probed." in text
    assert "live" not in _cli_report(["check", "--json", "--no-data", root])


@pytest.mark.parametrize(
    ("scope", "right"),
    [("all", True), ("local", True), ("none", True), (None, True), ("remote", False)],
)
def test_the_data_block_follows_the_schema(scope: str | None, right: bool) -> None:
    report = Report(data=DataCoverage(scope)).to_dict()
    assert report["data"] == {"scope": scope}
    assert Draft202012Validator(_schema()).is_valid(report) is right


def _values(name: str) -> set[str]:
    values: list[str] = _schema()["properties"]["not_checked"]["items"]["properties"][name]["enum"]
    return set(values)


def test_the_schema_and_the_text_report_know_the_same_values() -> None:
    assert set(_LEFT_OUT) == _values("what")
    assert set(_REASONS) == _values("reason")


@pytest.mark.parametrize(
    ("left_out", "right"),
    [
        (NotChecked("rules", 2, "disabled", ("PTL-AST-010", "PTL-TTL-002")), True),
        (NotChecked("files", 1, "absent"), True),
        (NotChecked("files", 0, "absent"), False),
        (NotChecked("files", 1, "bored"), False),
        (NotChecked("moods", 1, "absent"), False),
    ],
)
def test_what_was_not_checked_follows_the_schema(left_out: NotChecked, right: bool) -> None:
    report = json.loads(json.dumps(Report(not_checked=[left_out]).to_dict()))
    assert Draft202012Validator(_schema()).is_valid(report) is right


def test_counts_of_external_links_match_the_schema() -> None:
    coverage = LiveCoverage(served=1, external_links=[LinkCoverage("via", "a.example", absent=1)])
    report = Report(live=coverage).to_dict()
    Draft202012Validator(_schema()).validate(report)
    assert report["live"]["external_links"][0]["absent"] == 1


def test_the_schema_rejects_a_report_without_the_validator_block(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    report = _cli_report(["check", "--json", str(catalog.write())])
    del report["validator"]
    assert list(Draft202012Validator(_schema()).iter_errors(report))


def test_the_validator_block_names_the_versions_and_the_passes(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    options = ValidationOptions(structural=False, extensions=False, data=False, schema=True)
    block = validate(catalog.write(), options=options).to_dict()["validator"]
    assert block["declared_profile"] == PORTOLAN_URI
    assert block["applied_profile"] == _profile.newest_profile_version()
    assert block["bundled_profiles"] == list(_profile.bundled_profile_versions())
    assert block["spec_commit"] == _profile.spec_commit()
    assert block["passes"] == ["metadata", "schema"]


def test_a_root_with_two_profile_uris_declares_none(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    second = _profile.profile_uri(_profile.bundled_profile_versions()[0])
    mutate_json(root / "catalog.json", lambda d: d["stac_extensions"].append(second))
    assert validate(root).to_dict()["validator"]["declared_profile"] is None
