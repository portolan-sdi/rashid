"""Cap docstrings and comment blocks at 2 lines and ban history in them.

Usage: ``python scripts/check_comments.py FILE...``. The exit status is 1 on any finding.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAP = 2
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
HISTORY = re.compile(
    rf"(?<![\w&/])#\d+\b|(?i:\b(used to|no longer|previously|formerly)\b)"
    rf"|(?i:\b(agent|lane|track))\s+([A-Z]\d*|\d+)\b|\b20\d\d-\d\d-\d\d\b|(?i:\b({MONTHS})\s+20\d\d\b)"
)
ISO_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
PRAGMA = re.compile(r"#!|#\s*(noqa|type:|pragma|fmt:|pyright:|mypy:|nosec)")
# A YAML quoted value, blanked so a "#" inside it is not a comment. A word apostrophe opens no quote.
QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|(?<!\w)'[^']*'")
TRAILING = re.compile(r"(?:^|\s)(#.*)$")
COVERED = re.compile(
    r"(^|/)(pyproject\.toml|\.pre-commit-config\.yaml|\.github/workflows/[^/]+\.yml|[^/]+\.py)$"
)
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# Files that portolan-ops syncs are edited there, so this repo cannot fix them.
SYNCED = "synced from portolan-sdi/portolan-ops"
SYNCED_COPIES = {".github/workflows/reusable-python-ci.yml", ".github/workflows/reusable-links.yml"}
API_MODULE = "src/rashid_core/api.py"

Node = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _hist(text: str, click: bool = False) -> bool:
    # A Click docstring is --help text, so a date in it is an example value.
    text = ISO_DATE.sub("", text) if click else text
    return "://" not in text and bool(HISTORY.search(text))


def _comments(lines: list[tuple[int, str, bool]]) -> list[tuple[int, str]]:
    """Check ``(row, text, alone)`` comments for block length and history."""
    found: list[tuple[int, str]] = []
    run, last = 0, -1
    for row, text, alone in lines:
        if _hist(text):
            found.append((row, "COM-HIST history in a comment"))
        if alone and not PRAGMA.match(text):
            run, last = (run + 1 if row == last + 1 else 1), row
            if run == CAP + 1:
                found.append((row, f"COM-LEN comment block over {CAP} lines"))
    return found


def _toml_comment(row: str, state: str) -> tuple[int, str]:
    """The column of the comment on a TOML line, or -1, and the string still open at its end."""
    i = 0
    while i < len(row):
        if state:
            if row.startswith(state, i):
                # A multiline string may end in up to two extra quotes before its delimiter.
                run = len(row[i : i + 5]) - len(row[i : i + 5].lstrip(state[0]))
                i, state = i + (run if len(state) == 3 else 1), ""
            else:
                i += 2 if state[0] == '"' and row[i] == "\\" else 1
            continue
        delim = next((d for d in ('"""', "'''", '"', "'") if row.startswith(d, i)), "")
        if delim:
            i, state = i + len(delim), delim
        elif row[i] == "#":
            return i, state
        else:
            i += 1
    return -1, state if len(state) == 3 else ""


def _config_comments(rows: list[str], toml: bool) -> list[tuple[int, str, bool]]:
    """``(row, text, alone)`` for each comment of a TOML or YAML file, outside quoted values."""
    found: list[tuple[int, str, bool]] = []
    state = ""
    for n, row in enumerate(rows, 1):
        if toml:
            start, state = _toml_comment(row, state)
        else:
            hit = TRAILING.search(QUOTED.sub(lambda m: "x" * len(m[0]), row))
            start = hit.start(1) if hit else -1
        if start >= 0:
            found.append((n, row[start:].strip(), not row[:start].strip()))
    return found


def _is_click(node: Node) -> bool:
    decorators = getattr(node, "decorator_list", [])
    funcs = [d.func if isinstance(d, ast.Call) else d for d in decorators]
    return any(isinstance(f, ast.Attribute) and f.attr in {"command", "group"} for f in funcs)


def _docstrings(tree: ast.Module, rel: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, *DEFS)):
            continue
        doc = ast.get_docstring(node, clean=False)
        if doc is not None:
            start = node.body[0].lineno
            click = _is_click(node)
            found += [
                (start + n, "DOC-HIST history in a docstring")
                for n, line in enumerate(doc.splitlines())
                if _hist(line, click)
            ]
            exempt = click or (rel == API_MODULE and isinstance(node, ast.Module))
            if not exempt and sum(1 for line in doc.splitlines() if line.strip()) > CAP:
                found.append((start, f"DOC-LEN docstring over {CAP} lines"))
    return found


def check(path: Path, root: Path) -> list[str]:
    """Return the findings for one file as ``path:line: CODE message`` lines."""
    try:
        rel = Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()
    except ValueError:  # Windows: the file is on another drive than the repo.
        rel = path.as_posix()
    rows = path.read_text(encoding="utf-8").splitlines()
    if rel in SYNCED_COPIES or any(SYNCED in row for row in rows[:5]):
        return []
    if path.suffix != ".py":
        found = _comments(_config_comments(rows, path.suffix == ".toml"))
    else:
        with path.open("rb") as handle:
            toks = [t for t in tokenize.tokenize(handle.readline) if t.type == tokenize.COMMENT]
        found = _comments(
            [(t.start[0], t.string, rows[t.start[0] - 1].lstrip()[:1] == "#") for t in toks]
        )
        found += _docstrings(ast.parse("\n".join(rows)), rel)
    return [f"{path}:{row}: {msg}" for row, msg in sorted(found)]


def main(argv: list[str] | None = None) -> int:
    """Check the given files and print one line per finding."""
    args = sys.argv[1:] if argv is None else argv
    files = [Path(a) for a in args if COVERED.search(Path(a).as_posix())]
    findings = [line for f in files for line in check(f, ROOT)]
    if findings:
        print("\n".join(findings))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
