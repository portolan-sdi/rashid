"""PTL-AST-015 and PTL-LNK-006 on absent local files: git decides which ones are absent on purpose."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from click.testing import CliRunner

from rashid_core import NotChecked, Report, Severity, ValidationOptions, _absence, validate
from rashid_core.catalog import CatalogGraph
from rashid_core.cli import main
from tests.conftest import CatalogBuilder, findings_for, mutate_json

pytestmark = pytest.mark.unit

_RULE = "PTL-AST-015"
_QUICK = ValidationOptions(structural=False, extensions=False, data=False)


def git(directory: Path, *args: str) -> None:
    """Run git without the settings of the user who runs the tests."""
    person = ("-c", "user.name=a", "-c", "user.email=a@example.com", "-c", "commit.gpgsign=false")
    subprocess.run(["git", "-C", str(directory), *person, *args], check=True, capture_output=True)


def _write(root: Path, *hrefs: str, links: tuple[dict[str, Any], ...] = ()) -> Path:
    """A catalog whose collection names each href in one asset, with no data file on disk."""
    builder = CatalogBuilder(root / "catalog")
    builder.in_git = False
    assets = {f"a{i}": {"href": href, "roles": ["data"]} for i, href in enumerate(hrefs)}
    builder.collection("roads", assets=assets)
    builder.write()
    collection = root / "catalog" / "roads" / "collection.json"
    mutate_json(collection, lambda data: data["links"].extend(links))
    return root / "catalog"


def _repository(root: Path, ignore: str) -> Path:
    root.mkdir(exist_ok=True)
    git(root, "init", "-q")
    (root / ".gitignore").write_text(ignore, encoding="utf-8")
    return root


def _check(root: Path) -> Report:
    return validate(root, options=_QUICK)


def _faults(report: Report) -> list[str]:
    """The href of each absent file that is an error."""
    found = findings_for(report, _RULE)
    return [f.actual for f in found if f.severity is Severity.ERROR]


def _files(report: Report) -> dict[str, int]:
    return {entry.reason: entry.count for entry in report.not_checked if entry.what == "files"}


def test_git_decides_which_files_are_absent_on_purpose(tmp_path: Path) -> None:
    """A nested file, a negation, a directory pattern, and a deeper directory that is not there."""
    repository = _repository(
        tmp_path / "repo", "*.parquet\n!/catalog/roads/keep.parquet\n*.zarr/\n"
    )
    left_out = ("./a.parquet", "./store.zarr", "./gone/deep/b.parquet", "./sub/c.png")
    faults = ("./keep.parquet", "./a.csv", "./sub/d.parquet")
    root = _write(repository, *left_out, *faults)
    (root / "roads" / "sub").mkdir()
    (root / "roads" / "sub" / ".gitignore").write_text("c.png\n!d.parquet\n", encoding="utf-8")
    report = _check(root)
    assert _faults(report) == sorted(faults, key=[*left_out, *faults].index)
    assert _files(report) == {"gitignore": 4, "absent": 3}
    assert not report.passed


@pytest.mark.parametrize("name", ["data/a.parquet", "s.zarr/zarr.json"])
def test_a_directory_pattern_does_not_explain_a_tracked_file(tmp_path: Path, name: str) -> None:
    repository = _repository(tmp_path / "repo", "data/\n*.zarr/\n")
    href = f"./{name}" if name.startswith("data") else "./s.zarr"
    root = _write(repository, href, "./data/b.parquet")
    path = root / "roads" / name
    path.parent.mkdir()
    path.write_bytes(b"x")
    git(repository, "add", "--force", f"catalog/roads/{name}")
    path.unlink()
    path.parent.rmdir()
    assert _faults(_check(root)) == [href]


def test_a_catalog_that_git_tracks_in_an_ignored_directory(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "/catalog/\n")
    root = _write(repository, "./a.parquet")
    git(repository, "add", "--force", "catalog/catalog.json")
    assert _faults(_check(root)) == []


def test_a_submodule_that_the_clone_lacks_hides_no_other_fault(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "*.tif\n")
    root = _write(repository, "./sub/a.csv", "./gone.csv", "./b.tif")
    entry = f"160000,{'1' * 40},catalog/roads/sub"
    git(repository, "update-index", "--add", "--cacheinfo", entry)
    (root / "roads" / "sub").mkdir()
    report = _check(root)
    assert _faults(report) == ["./gone.csv"]
    (warning,) = [f for f in findings_for(report, _RULE) if f.severity is Severity.WARNING]
    assert "1 file(s)" in warning.message
    assert "submodule" in warning.message


def test_a_repository_that_git_cannot_open_gives_one_warning(tmp_path: Path) -> None:
    """A container can hold a linked worktree without the repository that it belongs to."""
    root = _write(tmp_path / "repo", "./a.tif", "./b.tif")
    (tmp_path / "repo" / ".git").write_text("gitdir: /gone/.git/worktrees/x\n", encoding="utf-8")
    report = _check(root)
    assert _faults(report) == []
    (warning,) = findings_for(report, _RULE)
    assert "2 file(s)" in warning.message


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
def test_a_file_below_a_symlink_to_a_lost_directory_is_an_error(tmp_path: Path) -> None:
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "./data/a.csv", "./b.tif")
    (root / "roads" / "data").symlink_to("gone")
    assert _faults(_check(root)) == ["./data/a.csv"]


def test_a_directory_name_that_the_system_refuses(tmp_path: Path) -> None:
    href = f"./{'d' * 300}/a.csv"
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), href)
    assert _faults(_check(root)) == [href]


@pytest.mark.parametrize("href", ["./tiles", "./tiles/", "./a.gdb", "./a.gdb/b.gdbtable"])
def test_a_directory_pattern_explains_an_absent_directory(tmp_path: Path, href: str) -> None:
    """Nothing says that an absent path was a directory."""
    root = _write(_repository(tmp_path / "repo", "tiles/\n*.gdb/\n"), href)
    assert _faults(_check(root)) == []


@pytest.mark.parametrize("hrefs", [("./tiles/", "./tiles"), ("./tiles", "./tiles/")])
@pytest.mark.parametrize("linked", [True, False])
def test_one_slash_is_enough_for_each_name_of_a_directory(
    tmp_path: Path, hrefs: tuple[str, str], linked: bool
) -> None:
    first, second = hrefs
    repository = _repository(tmp_path / "repo", "**/tiles/*\n")
    if linked:
        root = _write(repository, first, links=({"rel": "about", "href": second},))
    else:
        root = _write(repository, first, second)
    report = _check(root)
    assert findings_for(report, _RULE) == findings_for(report, "PTL-LNK-006") == []
    assert _files(report) == {"gitignore": 1}


def test_an_exception_to_a_pattern_for_everything_is_a_fault(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "*\n!*/\n!*.json\n!*.csv\n")
    root = _write(repository, "./a.csv", "./b.tif")
    assert _faults(_check(root)) == ["./a.csv"]


def test_git_starts_once_for_each_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A catalog can have an item directory for each of thousands of files."""
    hrefs = [f"./i{i}/{name}" for i in range(9) for name in ("a.tif", "b.tif")]
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "./sub/a.tif", *hrefs)
    for i in range(9):
        (root / "roads" / f"i{i}").mkdir()
    _repository(root / "roads" / "sub", "")
    run = mock.Mock(side_effect=subprocess.run)
    monkeypatch.setattr(subprocess, "run", run)
    assert _faults(_check(root)) == ["./sub/a.tif"]
    # One to make the empty repository, and two for each of the repositories.
    assert run.call_count == 5


def test_a_file_that_git_tracks_is_not_absent_on_purpose(tmp_path: Path) -> None:
    """Git has the file, so its pattern does not explain why the directory lacks it."""
    repository = _repository(tmp_path / "repo", "*.parquet\n")
    root = _write(repository, "./a.parquet", "./b.parquet")
    (root / "roads" / "a.parquet").write_bytes(b"x")
    git(repository, "add", "--force", "catalog/roads/a.parquet")
    (root / "roads" / "a.parquet").unlink()
    assert _faults(_check(root)) == ["./a.parquet"]


def test_a_catalog_outside_a_repository_has_each_file(tmp_path: Path) -> None:
    """A .gitignore that no repository reads explains nothing."""
    root = _write(tmp_path, "./a.parquet")
    (tmp_path / ".gitignore").write_text("*.parquet\n", encoding="utf-8")
    assert _faults(_check(root)) == ["./a.parquet"]


def test_a_repository_that_ignores_the_catalog_explains_nothing(tmp_path: Path) -> None:
    root = _write(_repository(tmp_path / "repo", "/catalog/\n"), "./a.parquet")
    assert _faults(_check(root)) == ["./a.parquet"]


@pytest.mark.parametrize("hrefs", [("./a.parquet",), ()])
@pytest.mark.parametrize("fault", ["not installed", "broken"])
def test_no_answer_from_git_is_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, hrefs: tuple[str, ...]
) -> None:
    """rashid cannot tell a correct clone from a broken one then."""
    link = {"rel": "about", "href": "./b.pdf", "type": "application/pdf"}
    repository = _repository(tmp_path / "repo", "*.parquet\n")
    root = _write(repository, *hrefs, links=(link,))
    if fault == "broken":
        (repository / ".git" / "index").write_bytes(b"x")
    else:
        monkeypatch.setattr(shutil, "which", lambda _name: None)
    report = _check(root)
    (finding,) = findings_for(report, _RULE)
    assert (finding.severity, finding.path) == (Severity.WARNING, ".")
    assert ("git is not installed" if fault == "not installed" else "index") in finding.message
    assert findings_for(report, "PTL-LNK-006") == []
    assert f"{len(hrefs) + 1} file(s) that assets or links name" in finding.message
    assert _files(report) == {"absent": len(hrefs) + 1}


def test_a_git_that_does_not_start_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write(_repository(tmp_path / "repo", ""), "./a.parquet")
    monkeypatch.setattr(shutil, "which", lambda _name: str(tmp_path / "no-git"))
    (finding,) = findings_for(_check(root), _RULE)
    assert finding.severity is Severity.WARNING


def test_a_git_in_the_current_directory_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows looks there first, and the catalog can hold such a file."""
    root = _write(_repository(tmp_path / "repo", ""), "./a.parquet")
    found = os.path.join(".", "git.EXE")
    monkeypatch.setattr(shutil, "which", lambda _name: found)
    (finding,) = findings_for(_check(root), _RULE)
    assert f"rashid does not run {found}" in finding.message
    assert "not installed" not in finding.message


@pytest.mark.skipif(sys.platform == "win32", reason="the programs are shell scripts")
def test_no_program_that_the_repository_names_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Git fetches a tree that the index lacks, and the catalog chooses the program that does it."""
    repository = _repository(tmp_path / "repo", "*.tif\n")
    root = _write(repository, "./a.tif", "./b.csv")
    (repository / "other" / "deep").mkdir(parents=True)
    (repository / "other" / "deep" / "k").write_text("1", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "x")
    git(repository, "sparse-checkout", "set", "--cone", "--sparse-index", "catalog/roads")
    marker, private = tmp_path / "marker", repository / ".git"
    program = tmp_path / "program"
    program.write_text(f"#!/bin/sh\necho ran >> '{marker}'\nexit 1\n", encoding="utf-8")
    program.chmod(0o755)
    for hook in ("post-index-change", "reference-transaction", "pre-auto-gc"):
        (private / "hooks").mkdir(exist_ok=True)
        shutil.copy(program, private / "hooks" / hook)
    with (private / "config").open("a", encoding="utf-8") as config:
        config.write(
            f"[core]\n fsmonitor = {program}\n pager = {program}\n sshCommand = {program}\n"
            f' repositoryformatversion = 1\n[protocol "ext"]\n allow = always\n'
            f'[remote "o"]\n url = ext::{program} %S\n promisor = true\n'
            "[extensions]\n partialClone = o\n"
        )
    for path in (private / "objects").glob("??/*"):
        path.unlink()
    # Some versions of git do not know the variable that stops the fetch.
    old = tmp_path / "bin" / "git"
    old.parent.mkdir()
    old.write_text(
        f"#!/bin/sh\nunset GIT_NO_LAZY_FETCH\nexec '{shutil.which('git')}' \"$@\"\n",
        encoding="utf-8",
    )
    old.chmod(0o755)
    monkeypatch.setenv("PATH", str(old.parent), prepend=os.pathsep)
    before = {path: path.stat().st_mtime_ns for path in private.rglob("*")}
    report = _check(root)
    assert not marker.exists()
    assert {path: path.stat().st_mtime_ns for path in private.rglob("*")} == before
    assert _files(report) in ({"absent": 2}, {"gitignore": 1, "absent": 1})
    # The repository is a trap: git with its configuration runs the program.
    subprocess.run([str(old), "-C", str(repository), "ls-files"], check=False, capture_output=True)
    assert marker.exists()


def test_a_repository_with_other_object_names(tmp_path: Path) -> None:
    (tmp_path / "repo").mkdir()
    git(tmp_path / "repo", "init", "-q", "--object-format=sha256")
    repository = _repository(tmp_path / "repo", "*.tif\n")
    root = _write(repository, "./a.tif", "./b.csv")
    git(repository, "add", ".")
    report = _check(root)
    assert _faults(report) == ["./b.csv"]
    assert _files(report) == {"gitignore": 1, "absent": 1}


def test_no_place_for_a_temporary_directory_is_no_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "./a.tif")
    fault = mock.Mock(side_effect=FileNotFoundError("No usable temporary directory found"))
    monkeypatch.setattr(tempfile, "TemporaryDirectory", fault)
    (warning,) = findings_for(_check(root), _RULE)
    assert warning.severity is Severity.WARNING
    assert "No usable temporary directory" in warning.message


def test_an_href_with_very_many_parts(tmp_path: Path) -> None:
    href = f"./{'a/' * 1900}x.csv"
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), href)
    assert len(_faults(_check(root))) == 1


@pytest.mark.parametrize("href", ["./x.csv/", "./x.zarr/"])
def test_a_slash_after_a_file_that_is_there(tmp_path: Path, href: str) -> None:
    """The name is that of a file, so no clone can have a directory there."""
    link = {"rel": "about", "href": "./real.html/"}
    root = _write(_repository(tmp_path / "repo", "x.*\n"), href, links=(link,))
    for name in (href.strip("./"), "real.html"):
        (root / "roads" / name).write_text("x", encoding="utf-8")
    report = _check(root)
    assert _faults(report) == [href]
    (finding,) = findings_for(report, "PTL-LNK-006")
    assert finding.severity is Severity.ERROR


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
@pytest.mark.parametrize(
    ("name", "target"), [("x.csv", "collection.json"), ("x.csv", "gone"), (".h/x.csv", "gone")]
)
def test_a_slash_after_a_symlink_hides_no_other_fault(
    tmp_path: Path, name: str, target: str
) -> None:
    """Git ends the call for a name below a symlink."""
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), f"./{name}/", "./gone.csv", "./a.tif")
    (root / "roads" / name).parent.mkdir(exist_ok=True)
    (root / "roads" / name).symlink_to(target)
    report = _check(root)
    assert _faults(report) == [f"./{name}/", "./gone.csv"]
    assert _files(report) == {"gitignore": 1, "absent": 2}


@pytest.mark.parametrize("content", ["gitdir: /gone/.git/modules/sub\n", "x"])
def test_a_directory_with_a_broken_repository_hides_no_other_fault(
    tmp_path: Path, content: str
) -> None:
    repository = _repository(tmp_path / "repo", "*.tif\n")
    root = _write(repository, "./sub/a.csv", "./sub/b.csv", "./gone.csv", "./a.tif")
    (root / "roads" / "sub").mkdir()
    (root / "roads" / "sub" / ".git").write_text(content, encoding="utf-8")
    report = _check(root)
    assert _faults(report) == ["./gone.csv"]
    assert _files(report) == {"gitignore": 1, "absent": 3}
    (warning,) = [f for f in findings_for(report, _RULE) if f.severity is Severity.WARNING]
    assert "2 file(s)" in warning.message
    assert "names a repository that is not there" in warning.message


@pytest.mark.parametrize("href", [f"./{'a/' * 1900}x.tif", "./a%5C..%5C..%5C..%5C..%5Cx.tif"])
def test_a_name_that_git_cannot_read_hides_no_other_fault(tmp_path: Path, href: str) -> None:
    """Some versions of git crash on the first, and on Windows the second leaves the repository."""
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), href, "./gone.csv", "./a.tif")
    assert _faults(_check(root)) == ["./gone.csv"]


def test_git_answers_for_each_other_name_of_a_failed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = subprocess.run

    def refuse(command: list[str], **options: Any) -> Any:
        if b"odd" in options.get("input", b""):
            return subprocess.CompletedProcess(command, 128, b"", b"warning: x\nfatal: odd name\n")
        return run(command, **options)

    hrefs = ("./a.tif", "./gone.csv", "./odd.csv", "./b.tif", "./lost.csv")
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), *hrefs)
    monkeypatch.setattr(subprocess, "run", refuse)
    report = _check(root)
    assert _faults(report) == ["./gone.csv", "./lost.csv"]
    assert _files(report) == {"gitignore": 2, "absent": 3}
    (warning,) = [f for f in findings_for(report, _RULE) if f.severity is Severity.WARNING]
    assert "1 file(s)" in warning.message
    assert "fatal: odd name" in warning.message


def test_all_calls_of_git_share_one_time_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "./a.tif", "./sub/b.tif")
    (root / "roads" / "sub").mkdir()
    _repository(root / "roads" / "sub", "")
    monkeypatch.setattr(_absence, "_TIMEOUT", 0)
    (warning,) = findings_for(_check(root), _RULE)
    assert warning.severity is Severity.WARNING
    assert "timed out" in warning.message


def test_a_file_that_the_sparse_checkout_leaves_out(tmp_path: Path) -> None:
    """Git tracks the file, or a .gitignore that can name it, and the directory has neither."""
    repository = _repository(tmp_path / "repo", "*.parquet\n")
    hrefs = ("./big/a.csv", "./big/b.csv", "./big/c.parquet", "./styles/s.json", "./gone.csv")
    root = _write(repository, *hrefs, "./styles/t.json", "./s.zarr")
    for name in ("big/a.csv", "styles/s.json", "s.zarr/zarr.json"):
        (root / "roads" / name).parent.mkdir()
        (root / "roads" / name).write_text("x", encoding="utf-8")
    (root / "roads" / "big" / ".gitignore").write_text("b.csv\n", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "x")
    left_out = [f"!/catalog/roads/{name}/" for name in ("big", "styles", "s.zarr")]
    git(repository, "sparse-checkout", "set", "--no-cone", "/*", *left_out)
    report = _check(root)
    assert _faults(report) == ["./gone.csv", "./styles/t.json"]
    assert _files(report) == {"gitignore": 1, "sparse_checkout": 3, "absent": 3}
    (warning,) = [f for f in findings_for(report, _RULE) if f.severity is Severity.WARNING]
    assert "1 file(s)" in warning.message
    assert "the sparse checkout leaves out a .gitignore" in warning.message


def test_a_deleted_file_is_not_left_out_of_a_sparse_checkout(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "")
    root = _write(repository, "./a.csv", "./b.csv")
    for name in ("a.csv", "b.csv"):
        (root / "roads" / name).write_text("x", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "update-index", "--skip-worktree", "catalog/roads/a.csv")
    for name in ("a.csv", "b.csv"):
        (root / "roads" / name).unlink()
    assert _faults(_check(root)) == ["./b.csv"]


def test_a_linked_worktree_has_an_index_of_its_own(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "*.tif\n")
    _write(repository, "./a.tif", "./b.csv")
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "x")
    git(repository, "worktree", "add", "-q", str(tmp_path / "linked"))
    roads = tmp_path / "linked" / "catalog" / "roads"
    (roads / "a.tif").write_bytes(b"x")
    git(tmp_path / "linked", "add", "--force", "catalog/roads/a.tif")
    (roads / "a.tif").unlink()
    assert _faults(_check(repository / "catalog")) == ["./b.csv"]
    assert _faults(_check(roads.parent)) == ["./a.tif", "./b.csv"]


def test_an_absent_directory_can_be_an_empty_one_in_a_clone(tmp_path: Path) -> None:
    """The author ignores each file below it, and git keeps no empty directory."""
    link = {"rel": "about", "href": "./docs/"}
    repository = _repository(tmp_path / "repo", "*.parquet\n")
    root = _write(repository, "./parts/", "./parts.csv", links=(link,))
    report = _check(root)
    assert _faults(report) == ["./parts.csv"]
    asset = next(f for f in findings_for(report, _RULE) if f.actual == "./parts/")
    (other,) = findings_for(report, "PTL-LNK-006")
    for finding in (asset, other):
        assert finding.severity is Severity.WARNING
        assert "git keeps no directory whose files it ignores" in finding.message
    outside = _check(_write(tmp_path / "plain", "./parts/"))
    assert _faults(outside) == ["./parts/"]


def test_an_alternate_follows_the_rule_of_its_asset(tmp_path: Path) -> None:
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "https://example.com/a.csv")
    others = {"local": {"href": "./gone.csv"}, "kept": {"href": "./a.tif"}, "odd": "./b.csv"}

    def edit(data: dict[str, Any]) -> None:
        data["assets"]["a0"]["alternate"] = others

    mutate_json(root / "roads" / "collection.json", edit)
    report = _check(root)
    (finding,) = findings_for(report, _RULE)
    assert "alternate 'local' of asset 'a0' href './gone.csv' names no file" in finding.message
    assert finding.json_pointer == "/assets/a0/alternate/local/href"
    assert _files(report) == {"gitignore": 1, "absent": 1}


def test_an_empty_git_directory_is_no_repository(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    assert _faults(_check(_write(tmp_path, "./a.parquet"))) == ["./a.parquet"]


def test_a_submodule_answers_for_its_own_files(tmp_path: Path) -> None:
    repository = _repository(tmp_path / "repo", "*.tif\n")
    root = _write(repository, "./sub/a.parquet", "./sub/b.tif", "./c.tif")
    inner = _repository(root / "roads" / "sub", "*.parquet\n")
    git(inner, "add", ".gitignore")
    git(inner, "commit", "-qm", "x")
    git(repository, "add", "catalog/roads/sub")
    report = _check(root)
    assert _faults(report) == ["./sub/b.tif"]
    assert _files(report) == {"gitignore": 2, "absent": 1}


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
def test_a_directory_outside_the_repository_ignores_nothing(tmp_path: Path) -> None:
    """A symlink can lead to a directory that no repository describes."""
    root = _write(_repository(tmp_path / "repo", "*.tif\n"), "./data/a.tif", "./b.tif")
    (tmp_path / "volume").mkdir()
    (root / "roads" / "data").symlink_to(tmp_path / "volume")
    report = _check(root)
    assert _faults(report) == ["./data/a.tif"]
    assert _files(report) == {"gitignore": 1, "absent": 1}


def test_the_ignore_file_of_one_clone_does_not_count(tmp_path: Path) -> None:
    """The author has .git/info/exclude, and no clone does."""
    repository = _repository(tmp_path / "repo", "/catalog/roads/b.*\n")
    exclude = repository / ".git" / "info" / "exclude"
    exclude.parent.mkdir(exist_ok=True)
    exclude.write_text("*.csv\n/catalog/roads/\n", encoding="utf-8")
    assert _faults(_check(_write(repository, "./a.csv", "./b.csv"))) == ["./a.csv"]


def test_a_git_hook_of_another_repository_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _repository(tmp_path / "other", "")
    root = _write(_repository(tmp_path / "repo", "*.parquet\n"), "./a.parquet")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    assert _faults(_check(root)) == []


def test_the_ignore_file_of_the_user_does_not_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Else the run passes for one user and fails for the next."""
    root = _write(_repository(tmp_path / "repo", ""), "./a.parquet")
    (tmp_path / "ignore").write_text("*.parquet\n", encoding="utf-8")
    settings = tmp_path / "settings"
    settings.write_text(
        f"[core]\n\texcludesFile = {(tmp_path / 'ignore').as_posix()}\n", encoding="utf-8"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    assert _faults(_check(root)) == ["./a.parquet"]


@pytest.mark.skipif(sys.platform == "win32", reason="a symlink needs a privilege")
def test_a_git_annex_pointer_is_absent_on_purpose(tmp_path: Path) -> None:
    """git-annex commits a symlink to content that a clone does not have."""
    root = _write(tmp_path, "./a.parquet", "./b.parquet")
    store = "../../.git/annex/objects/Xk/2v/SHA256E-s1--00.parquet/SHA256E-s1--00.parquet"
    (root / "roads" / "a.parquet").symlink_to(store)
    (root / "roads" / "b.parquet").symlink_to("nothing.parquet")
    report = _check(root)
    (finding,) = findings_for(report, _RULE)
    assert "href './b.parquet' names a symlink to no file" in finding.message
    assert _files(report) == {"pointer": 1, "absent": 1}


def test_a_dvc_pointer_is_absent_on_purpose(tmp_path: Path) -> None:
    """A .dvc file stands for one file or for a directory."""
    root = _write(tmp_path, "./a.parquet", "./parts/b.parquet", "./c.parquet")
    for name in ("a.parquet.dvc", "parts.dvc"):
        (root / "roads" / name).write_text("outs: []\n", encoding="utf-8")
    report = _check(root)
    assert _faults(report) == ["./c.parquet"]
    assert _files(report) == {"pointer": 2, "absent": 1}


@pytest.mark.parametrize("name", ["a.pmtiles", "a.pdf"])
def test_a_link_follows_the_same_rule_as_an_asset(tmp_path: Path, name: str) -> None:
    """The media type and the suffix of the file say nothing about its absence."""
    repository = _repository(tmp_path / "repo", "")
    root = _write(repository, links=({"rel": "related", "href": f"./{name}"},))
    assert len(findings_for(_check(root), "PTL-LNK-006")) == 1
    (repository / ".gitignore").write_text(f"{name}\n", encoding="utf-8")
    report = _check(root)
    assert findings_for(report, "PTL-LNK-006") == []
    assert _files(report) == {"gitignore": 1}


def test_a_version_link_needs_its_document(tmp_path: Path) -> None:
    link = {"rel": "successor-version", "href": "./next.json"}
    root = _write(_repository(tmp_path / "repo", "next.json\n"), links=(link,))
    assert len(findings_for(_check(root), "PTL-LNK-006")) == 1


@pytest.mark.parametrize("options", [[], ["--no-data"], ["--data-scope", "local"]])
def test_no_option_hides_an_absent_file(tmp_path: Path, options: list[str]) -> None:
    root = _write(tmp_path, "./a.csv")
    result = CliRunner().invoke(main, ["check", "--all", *options, str(root)])
    assert result.exit_code == 1
    assert f"error   {_RULE}  asset 'a0' href './a.csv' names no file" in result.output
    assert "Not checked: 1 file that the catalog directory does not have." in result.output


def test_the_text_report_counts_the_files_that_git_ignores(tmp_path: Path) -> None:
    hrefs = [f"./a{i}.parquet" for i in range(8)]
    root = _write(_repository(tmp_path / "repo", "*.parquet\n"), *hrefs)
    result = CliRunner().invoke(main, ["check", str(root)])
    assert "Not checked: 8 files that .gitignore leaves out." in result.output


@pytest.mark.parametrize(
    ("href", "problem"),
    [
        ("./A.csv", "(found 'a.csv'; filenames are case-sensitive)"),
        ("../../out.csv", "names a file outside the catalog directory"),
        ("./gone/", "names no file in the catalog directory"),
        ("./a.csv/", "names no file in the catalog directory"),
    ],
)
def test_the_message_says_what_is_wrong(tmp_path: Path, href: str, problem: str) -> None:
    root = _write(tmp_path, href)
    (root / "roads" / "a.csv").write_text("x", encoding="utf-8")
    (finding,) = findings_for(_check(root), _RULE)
    assert problem in finding.message
    assert finding.json_pointer == "/assets/a0/href"


@pytest.mark.parametrize(
    "href", ["", " ", "./a b.csv", "./%00.csv", "./collection.json", "https://example.com/a.csv"]
)
def test_an_href_that_another_rule_reports_is_not_absent(tmp_path: Path, href: str) -> None:
    """Except a name that no file can have: nothing else says that it is absent."""
    root = _write(_repository(tmp_path / "repo", "*.csv\n"), href)
    assert _faults(_check(root)) == (["./%00.csv"] if href == "./%00.csv" else [])


def test_a_directory_is_not_a_file_that_was_read(tmp_path: Path) -> None:
    root = _write(tmp_path, "./tiles")
    (root / "roads" / "tiles").mkdir()
    report = _check(root)
    assert findings_for(report, _RULE) == []
    assert NotChecked("directories", 1, "directory") in report.not_checked


def test_a_graph_without_the_runner_reports_each_absent_file(tmp_path: Path) -> None:
    from rashid_core.rules.assets import AssetFileRule

    graph = CatalogGraph.load(_write(tmp_path, "./a.csv"))
    assert [finding.actual for finding in AssetFileRule().check_graph(graph)] == ["./a.csv"]
    graph.base_url = "https://data.example.com/"
    assert list(AssetFileRule().check_graph(graph)) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such names")
def test_a_name_that_git_reads_as_a_pattern(tmp_path: Path) -> None:
    hrefs = ["../:(a).parquet", "./%2Aa.parquet", "./-a.parquet", "./%C3%A9%0A.parquet"]
    root = _write(_repository(tmp_path / "repo", "*.parquet\n"), *hrefs)
    assert findings_for(_check(root), _RULE) == []
