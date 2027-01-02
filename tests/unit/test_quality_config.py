"""Pin the owner boundaries and prevent gate settings from weakening silently."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import tomllib
from collections import Counter
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
JSCPD_BASELINE_FINGERPRINTS = 26
JSCPD_BASELINE_CLONES = 26


def test_tid251_bans_the_owner_apis() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lint = config["tool"]["ruff"]["lint"]
    assert "TID251" in lint["select"] + lint["extend-select"]
    assert lint["flake8-tidy-imports"]["banned-api"] == {
        "pytest.xfail": {
            "msg": "use @pytest.mark.xfail(strict=True) keyed to an open issue and listed in the ledger"
        },
    }
    assert "TID251" not in lint["per-file-ignores"]["tests/**"]
    source = tomllib.loads((ROOT / "src/ruff.toml").read_text(encoding="utf-8"))
    assert source["extend"] == "../pyproject.toml"
    banned = source["lint"]["flake8-tidy-imports"]["extend-banned-api"]
    assert all(entry["msg"].strip() for entry in banned.values())
    assert {
        "importlib.resources.files",
        "importlib.metadata.version",
        "importlib.import_module",
    } <= set(banned)


def test_owner_layer_contracts_cover_new_modules() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    contracts = {row.get("id"): row for row in config["tool"]["importlinter"]["contracts"]}
    assert set(contracts) == {
        "package-layers",
        "formats-only-geo",
        "cli-only-click",
        "formats-entry-point",
        "rules-no-network",
        "rules-independent",
        "rules-only-registry",
    }
    assert all(not contract.get("ignore_imports") for contract in contracts.values())
    assert config["tool"]["importlinter"]["exclude_type_checking_imports"] is True
    layers = contracts["package-layers"]
    assert layers["type"] == "layers"
    assert layers["containers"] == ["rashid_core"]
    assert layers["exhaustive"] is True
    assert not layers.get("exhaustive_ignores")
    assert layers["layers"] == [
        "__main__",
        "cli",
        "api",
        "runner",
        "_not_checked",
        "schema | structural | extensions | remote | live | data",
        "_jsonschema",
        "report",
        "registry",
        "rules",
        "_guides | _absence",
        "_media",
        "_profile | _stac | rule",
        "catalog | config",
        "_store",
        "_href | _http | _json",
        "_trace | _markdown | _multihash | _spdx | ids | model | _package",
    ]
    for contract_id, modules, importers in (
        (
            "formats-only-geo",
            ["pyarrow", "rasterio", "pyproj", "rio_cogeo", "shapely", "numpy"],
            ["rashid_core.data.formats"],
        ),
        ("cli-only-click", ["click"], ["rashid_core.cli"]),
        (
            "formats-entry-point",
            ["rashid_core.data.formats", "rashid_core.data.formats.**"],
            ["rashid_core.data", "rashid_core.data.formats.**"],
        ),
    ):
        contract = contracts[contract_id]
        assert contract["type"] == "protected"
        assert contract["protected_modules"] == modules
        assert contract["allowed_importers"] == importers
        assert contract.get("as_packages", True) is (contract_id != "formats-entry-point")
    rules = contracts["rules-no-network"]
    assert rules["type"] == "forbidden"
    assert rules["source_modules"] == ["rashid_core.rules"]
    assert rules["forbidden_modules"] == ["rashid_core._store"]
    assert rules.get("as_packages", True) is True
    assert rules.get("allow_indirect_imports", False) is False

    independent = contracts["rules-independent"]
    assert independent["type"] == "independence"
    assert not independent.get("ignore_imports")
    assert set(independent["modules"]) == {
        "rashid_core.rules." + path.stem
        for path in (ROOT / "src/rashid_core/rules").glob("*.py")
        if path.stem != "__init__"
    }
    owner = contracts["rules-only-registry"]
    assert owner["type"] == "protected"
    assert owner["protected_modules"] == ["rashid_core.rules"]
    assert owner["allowed_importers"] == ["rashid_core.registry"]
    assert owner.get("as_packages", True) is True
    assert not owner.get("ignore_imports")


def test_jscpd_baseline_only_shrinks() -> None:
    """Delete only: lower the pin after deduplication, never raise it."""
    config = json.loads((ROOT / ".jscpd.json").read_text(encoding="utf-8"))
    assert config["minTokens"] == 50
    assert config["failOnEmpty"] is True
    assert config["format"] == ["python"]
    assert set(config["ignore"]) == {"**/tests/fixtures/**", "**/.venv/**"}
    baseline = json.loads((ROOT / ".jscpd-baseline.json").read_text(encoding="utf-8"))
    assert len(baseline["fingerprints"]) == JSCPD_BASELINE_FINGERPRINTS
    assert sum(baseline["fingerprints"].values()) == JSCPD_BASELINE_CLONES
    approved_path = os.environ.get("RASHID_BASELINE_PATH")
    if approved_path:
        approved = json.loads(Path(approved_path).read_text(encoding="utf-8"))
    else:
        reference = subprocess.run(
            ["git", "rev-parse", "--verify", "origin/main"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if reference.returncode:
            pytest.skip("origin/main is unavailable; cannot compare baseline fingerprints")
        listed = subprocess.run(
            ["git", "ls-tree", "--name-only", "origin/main", "--", ".jscpd-baseline.json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        if not listed.stdout.strip():
            return  # The first baseline has no previous fingerprints to compare.
        previous = subprocess.run(
            ["git", "show", "origin/main:.jscpd-baseline.json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        approved = json.loads(previous.stdout)
    assert Counter(baseline["fingerprints"]) <= Counter(approved["fingerprints"]), (
        "baseline adds clone fingerprints"
    )


def test_jscpd_baseline_skips_when_base_ref_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RASHID_BASELINE_PATH", raising=False)

    def git(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if kwargs.get("check"):
            raise subprocess.CalledProcessError(128, command)
        return subprocess.CompletedProcess(command, 128, stdout="", stderr="unknown revision")

    monkeypatch.setattr(subprocess, "run", git)
    with pytest.raises(pytest.skip.Exception, match=r"origin/main.*unavailable"):
        test_jscpd_baseline_only_shrinks()


@pytest.mark.parametrize("change", ["replace", "count-transfer"])
def test_jscpd_baseline_rejects_unapproved_fingerprints(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.delenv("RASHID_BASELINE_PATH", raising=False)
    approved = json.loads((ROOT / ".jscpd-baseline.json").read_text(encoding="utf-8"))
    fingerprints = approved["fingerprints"]
    first, second = list(fingerprints)[:2]
    if change == "replace":
        fingerprints["other-clone"] = fingerprints.pop(first)
    else:
        fingerprints[first] -= 1
        fingerprints[second] += 1

    def git(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        output = ".jscpd-baseline.json\n" if command[1] == "ls-tree" else json.dumps(approved)
        return subprocess.CompletedProcess(command, 0, stdout=output)

    monkeypatch.setattr(subprocess, "run", git)
    with pytest.raises(AssertionError, match="baseline adds clone fingerprints"):
        test_jscpd_baseline_only_shrinks()

    # An actual deletion remains allowed, including multiple copies of a clone.
    fingerprints.update(
        json.loads((ROOT / ".jscpd-baseline.json").read_text(encoding="utf-8"))["fingerprints"]
    )
    fingerprints[first] += 1
    test_jscpd_baseline_only_shrinks()


def test_jscpd_hook_runs_in_the_ci_commit_stage() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "jscpd"]
    command = shlex.split(hook["entry"])
    assert command[0] == "uvx"
    assert command[1].startswith("jscpd@")
    assert command[1].removeprefix("jscpd@")
    assert command[2:] == [
        "src/rashid_core",
        "tests",
        "--baseline",
        ".jscpd-baseline.json",
        "--fail-on-new-clones",
        "0",
    ]
    assert hook["pass_filenames"] is False
    assert hook["language"] == "system"
    assert hook["stages"] == ["pre-commit"]
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    # The local copy of the reusable workflow runs prek against both hook stages.
    assert ci["jobs"]["ci"]["uses"] == "./.github/workflows/reusable-python-ci.yml"
    assert (ROOT / ".github/workflows/reusable-python-ci.yml").is_file()
    assert "pytest -n 8" in ci["jobs"]["ci"]["with"]["test-command"]
    assert ci["jobs"]["ci"]["with"]["sync-args"] == "--all-packages --all-extras"


def test_check_comments_hook_runs_in_the_commit_stage() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    (hook,) = [
        hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "check-comments"
    ]
    assert hook["entry"] == "uv run python scripts/check_comments.py"
    assert hook["language"] == "system"
    assert hook.get("pass_filenames", True) is True
    assert hook["stages"] == ["pre-commit"]
    covered = re.compile(hook["files"])
    excluded = re.compile(hook["exclude"])
    for path in (
        "src/rashid_core/api.py",
        "tests/unit/test_api.py",
        "scripts/gate_selftest.py",
        "pyproject.toml",
        "meta/rashid/pyproject.toml",
        ".pre-commit-config.yaml",
        ".github/workflows/spec-sync.yml",
    ):
        assert covered.search(path), path
        assert not excluded.search(path), path
    assert not covered.search("docs/development.md")
    assert excluded.search("tests/fixtures/reference-catalog/x.py")


def test_ci_runs_the_gate_selftest_on_linux() -> None:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["guardrail-selftest"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["needs"] == "changes"
    assert " ".join(job["if"].split()) == (
        "github.event_name == 'schedule' || "
        "github.event_name == 'workflow_dispatch' || "
        "needs.changes.outputs.gate-config == 'true'"
    )
    changes = ci["jobs"]["changes"]
    assert changes["outputs"]["gate-config"] == "${{ steps.filter.outputs.gate-config }}"
    filter_step = next(step for step in changes["steps"] if step.get("id") == "filter")
    assert yaml.safe_load(filter_step["with"]["filters"])["gate-config"] == [
        "pyproject.toml",
        ".pre-commit-config.yaml",
        "scripts/gate_*",
        ".github/workflows/**",
    ]
    assert not job.get("continue-on-error", False)
    steps = job["steps"]
    setup = next(
        index
        for index, step in enumerate(steps)
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    )
    install = next(
        index
        for index, step in enumerate(steps)
        if "uv sync --locked --all-packages --all-extras" in step.get("run", "")
    )
    run = next(
        index
        for index, step in enumerate(steps)
        if step.get("run") == "uv run python scripts/gate_selftest.py"
    )
    assert setup < install < run
    assert not steps[run].get("if")
    assert not steps[run].get("continue-on-error", False)


def test_ci_checks_built_wheels_on_linux() -> None:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = ci["jobs"]["wheel-smoke"]
    assert job["runs-on"] == "ubuntu-latest"
    assert job["timeout-minutes"] <= 20
    assert job["permissions"] == {"contents": "read"}
    assert not job.get("if")
    assert not job.get("continue-on-error", False)
    for step in job["steps"]:
        if "uses" in step:
            assert len(step["uses"].partition("@")[2]) == 40
    assert job["steps"][-1]["run"] == "uv run python scripts/wheel_smoke.py"


def test_publish_builds_both_distributions_and_uploads_core_first() -> None:
    config = yaml.safe_load((ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8"))
    job = config["jobs"]["publish"]
    assert job["environment"] == "pypi"
    steps = job["steps"]
    builds = [step["run"] for step in steps if step.get("name") == "Build distributions"]
    assert builds == [
        "uv build --package rashid-core --out-dir dist/core\n"
        "uv build --package rashid --out-dir dist/meta\n"
    ]
    uploads = [
        step for step in steps if step.get("uses", "").startswith("pypa/gh-action-pypi-publish@")
    ]
    assert [step["with"]["packages-dir"] for step in uploads] == ["dist/core", "dist/meta"]
    assert all(step["with"]["skip-existing"] for step in uploads)
