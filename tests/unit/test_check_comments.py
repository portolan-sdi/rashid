"""Tests for scripts/check_comments.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_comments import check, main

pytestmark = pytest.mark.unit


def _codes(tmp_path: Path, name: str, text: str) -> list[str]:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return [line.split()[1] for line in check(path, tmp_path)]


def test_two_line_docstring_passes(tmp_path: Path) -> None:
    assert _codes(tmp_path, "a.py", '"""One.\n\nTwo.\n"""\n') == []


def test_three_line_docstring_fails(tmp_path: Path) -> None:
    src = 'def f() -> None:\n    """One.\n\n    Two.\n    Three.\n    """\n'
    assert _codes(tmp_path, "a.py", src) == ["DOC-LEN"]


def test_section_lines_count_toward_the_cap(tmp_path: Path) -> None:
    src = 'def f(x: int) -> None:\n    """One.\n\n    Args:\n        x: X.\n    """\n'
    assert _codes(tmp_path, "a.py", src) == ["DOC-LEN"]


def test_nested_docstrings_are_checked(tmp_path: Path) -> None:
    src = 'class A:\n    def f(self) -> None:\n        """One.\n        Two.\n        Three.\n        """\n'
    assert _codes(tmp_path, "a.py", src) == ["DOC-LEN"]


@pytest.mark.parametrize("block", ["if TYPE_CHECKING:", "try:", "with x:", "for _ in x:"])
def test_defs_inside_compound_statements_are_checked(tmp_path: Path, block: str) -> None:
    tail = "\nexcept ImportError:\n    pass\n" if block == "try:" else "\n"
    src = f'{block}\n    def f() -> None:\n        """One.\n        Two.\n        Three.\n        """{tail}'
    assert _codes(tmp_path, "a.py", src) == ["DOC-LEN"]


def test_two_line_comment_block_passes(tmp_path: Path) -> None:
    assert _codes(tmp_path, "a.py", "# one\n# two\nx = 1\n# three\n") == []


def test_three_line_comment_block_fails(tmp_path: Path) -> None:
    assert _codes(tmp_path, "a.py", "x = 1\n    # one\n# two\n# three\n") == ["COM-LEN"]


def test_trailing_comments_never_join_a_block(tmp_path: Path) -> None:
    src = "# one\nx = 1  # noqa: E501 - long\ny = 2  # type: ignore[misc]\n# two\n"
    assert _codes(tmp_path, "a.py", src) == []


@pytest.mark.parametrize("pragma", ["# noqa: E501", "# nosec B310", "# pragma: no cover"])
def test_pragma_lines_do_not_join_a_block(tmp_path: Path, pragma: str) -> None:
    assert _codes(tmp_path, "a.py", f"# one\n{pragma}\n# two\n") == []


@pytest.mark.parametrize(
    "text",
    [
        "see #123",
        "this used to fail",
        "No longer needed",
        "previously cached",
        "formerly named x",
        "agent B owns it",
        "lane 2 work",
        "track A1 item",
        "added 2026-10-23",
        "since March 2026",
    ],
)
def test_history_is_banned(tmp_path: Path, text: str) -> None:
    assert _codes(tmp_path, "a.py", f"x = 1  # {text}\n") == ["COM-HIST"]
    assert _codes(tmp_path, "b.py", f'"""{text}."""\n') == ["DOC-HIST"]


@pytest.mark.parametrize("text", ["color &#123;", "a/#12 path", "track a file", "the C#5 note"])
def test_history_lookalikes_pass(tmp_path: Path, text: str) -> None:
    assert _codes(tmp_path, "a.py", f"# {text}\n") == []


def test_url_line_is_exempt_from_history(tmp_path: Path) -> None:
    src = "# upstream: https://github.com/o/r/issues/12 used to break (#12)\n"
    assert _codes(tmp_path, "a.py", src) == []


def test_hash_in_string_is_not_a_comment(tmp_path: Path) -> None:
    src = 'x = "# one"\ny = """\n# two\n# three\n# four #12\n"""\n'
    assert _codes(tmp_path, "a.py", src) == []


LONG = '"""One.\n\n    Two.\n    Three.\n    """'


@pytest.mark.parametrize("decorator", ["@main.command()", "@click.group()", '@cli.command("x")'])
def test_click_docstrings_are_exempt_from_length(tmp_path: Path, decorator: str) -> None:
    src = f"{decorator}\ndef cmd() -> None:\n    {LONG}\n"
    assert _codes(tmp_path, "a.py", src) == []


def test_click_docstrings_keep_the_history_ban(tmp_path: Path) -> None:
    src = '@main.command()\ndef cmd() -> None:\n    """Run it (#12)."""\n'
    assert _codes(tmp_path, "a.py", src) == ["DOC-HIST"]


def test_click_docstrings_may_show_example_dates(tmp_path: Path) -> None:
    src = '@main.command()\ndef cmd() -> None:\n    """Run it.\n\n    rashid check x --since 2024-06-15\n    """\n'
    assert _codes(tmp_path, "a.py", src) == []


def test_other_docstrings_keep_the_date_ban(tmp_path: Path) -> None:
    src = 'def f() -> None:\n    """Fixed on 2024-06-15."""\n'
    assert _codes(tmp_path, "a.py", src) == ["DOC-HIST"]


def test_api_module_docstring_is_exempt(tmp_path: Path) -> None:
    src = '"""API.\n\nOne.\nTwo.\n"""\n\n\ndef f() -> None:\n    """One.\n    Two.\n    Three.\n    """\n'
    assert _codes(tmp_path, "src/rashid_core/api.py", src) == ["DOC-LEN"]
    assert _codes(tmp_path, "src/rashid_core/other.py", src) == ["DOC-LEN", "DOC-LEN"]


def test_config_files_count_only_comment_lines(tmp_path: Path) -> None:
    good = 'a = "# not a comment"\n# one\n# two\nb = 1  # trailing\n'
    assert _codes(tmp_path, "pyproject.toml", good) == []
    hooks = "repos:\n  # one\n  # two\n  # three\n"
    assert _codes(tmp_path, ".pre-commit-config.yaml", hooks) == ["COM-LEN"]
    yml = "jobs:\n  # see #12\n  x: '# a'\n"
    assert _codes(tmp_path, ".github/workflows/ci.yml", yml) == ["COM-HIST"]


def test_attribute_doc_comments_count_toward_the_cap(tmp_path: Path) -> None:
    assert _codes(tmp_path, "a.py", "#: one\n#: two\nX = 1\n") == []
    assert _codes(tmp_path, "a.py", "#: one\n#: two\n#: three\nX = 1\n") == ["COM-LEN"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("pyproject.toml", 'version = "1.0"  # pinned for #123\n'),
        (".pre-commit-config.yaml", "    rev: v1  # see #12\n"),
        (".pre-commit-config.yaml", "    name: don't # see #12\n"),
    ],
)
def test_trailing_config_comments_are_checked_for_history(
    tmp_path: Path, name: str, text: str
) -> None:
    assert _codes(tmp_path, name, text) == ["COM-HIST"]


def test_hashes_in_quoted_config_values_are_not_comments(tmp_path: Path) -> None:
    toml = 'a = "x #12"\nb = \'y #13\'\nc = "q\\" #14"\n'
    assert _codes(tmp_path, "pyproject.toml", toml) == []
    multiline = 'd = """\n# one\n# two\n# three #15\n"""\n'
    assert _codes(tmp_path, "pyproject.toml", multiline) == []


@pytest.mark.parametrize(
    "toml",
    [
        '# write """ docstrings\nb = 1  # see #12\n',
        "a = \"'''\"\nb = 1  # see #12\n",
        'd = """\nx\n"""  # see #12\n',
        's = """x""""  # see #12\n',
        "s = '''x''''  # see #12\n",
    ],
)
def test_triple_quotes_outside_toml_strings_keep_checking(tmp_path: Path, toml: str) -> None:
    assert _codes(tmp_path, "pyproject.toml", toml) == ["COM-HIST"]


def test_yaml_triple_quotes_open_no_string(tmp_path: Path) -> None:
    yml = 'run: |\n  echo """\nx: 1  # see #12\n'
    assert _codes(tmp_path, ".github/workflows/ci.yml", yml) == ["COM-HIST"]


def test_trailing_config_comments_never_join_a_block(tmp_path: Path) -> None:
    assert _codes(tmp_path, "pyproject.toml", "# one\na = 1  # two\n# three\n") == []


def test_files_synced_from_ops_are_skipped(tmp_path: Path) -> None:
    head = "# Thin caller — synced from portolan-sdi/portolan-ops (ci/x.yml).\n# Edit it there.\n"
    assert _codes(tmp_path, ".github/workflows/x.yml", head + "# a\n# b\n# see #12\n") == []


@pytest.mark.parametrize("name", ["reusable-python-ci.yml", "reusable-links.yml"])
def test_unmarked_synced_copies_are_skipped(tmp_path: Path, name: str) -> None:
    bad = "# a\n# b\n# see #12\n"
    assert _codes(tmp_path, f".github/workflows/{name}", bad) == []
    assert _codes(tmp_path, f"other/{name}", bad) == ["COM-HIST", "COM-LEN"]


def test_main_ignores_other_paths_and_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "notes.md").write_text("# one\n# two\n# three\n", encoding="utf-8")
    assert main([str(tmp_path / "notes.md")]) == 0
    bad = tmp_path / "a.py"
    bad.write_text("x = 1  # used to\n", encoding="utf-8")
    assert main([str(bad)]) == 1
    assert capsys.readouterr().out == f"{bad}:1: COM-HIST history in a comment\n"


def test_a_file_on_another_drive_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def other_drive(*_args: str) -> str:
        raise ValueError("path is on mount 'C:', start on mount 'D:'")

    monkeypatch.setattr("scripts.check_comments.os.path.relpath", other_drive)
    assert _codes(tmp_path, "a.py", "x = 1  # used to\n") == ["COM-HIST"]
