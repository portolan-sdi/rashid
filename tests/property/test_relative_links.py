"""PTL-LNK-006: a relative link gives one error exactly when its target is absent from the tree."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from urllib.parse import quote

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from tests.conftest import CatalogBuilder, mutate_json

pytestmark = pytest.mark.integration

_METADATA_ONLY = ValidationOptions(data=False, structural=False, extensions=False)
_SOURCES = ("catalog.json", "roads/collection.json", "roads/seg/seg.json")
_RELS = (
    "license",
    "icon",
    "alternate",
    "agents",
    "describedby",
    "has-version",
    "latest-version",
    "predecessor-version",
    "enclosure",
)
#: Root-relative directories; ``..`` leaves the tree, and a dot name is not read.
_DIRECTORIES = ("", "docs", "roads/seg", "a/b c", ".hidden", "..")
_NAMES = st.from_regex(r"x-[a-z東%# ]{1,6}[a-z東]\.(txt|json|png)", fullmatch=True)


def _write(tmp: str, source: str, link: dict[str, object]) -> Path:
    builder = CatalogBuilder(Path(tmp) / "tree" / "catalog")
    builder.in_git = False
    builder.collection("roads").item("seg")
    root = builder.write()
    mutate_json(root / source, lambda data: data["links"].append(link))
    return root


def _found(root: Path, source: str) -> list[tuple[str, Severity]]:
    position = len(json.loads((root / source).read_text(encoding="utf-8"))["links"]) - 1
    return [
        (f.rule_id, f.severity)
        for f in validate(root, options=_METADATA_ONLY).findings
        if f.path == source and f.json_pointer == f"/links/{position}/href"
    ]


@given(
    source=st.sampled_from(_SOURCES),
    rel=st.sampled_from(_RELS),
    path_parts=st.tuples(st.sampled_from(_DIRECTORIES), _NAMES),
    suffix=st.sampled_from(["", "?v=1", "#part"]),
    present=st.sampled_from(["file", "directory", "absent"]),
)
def test_a_relative_link_is_reported_exactly_when_its_target_is_absent(
    source: str, rel: str, path_parts: tuple[str, str], suffix: str, present: str
) -> None:
    directory, name = path_parts
    target = f"{directory}/{name}".lstrip("/")
    up = "../" * source.count("/")
    href = f"./{up}{quote(target)}{suffix}"
    link: dict[str, object] = {"rel": rel, "href": href, "type": "text/plain"}
    with tempfile.TemporaryDirectory() as tmp:
        root = _write(tmp, source, link)
        path = root / target
        if present != "absent":
            path.parent.mkdir(parents=True, exist_ok=True)
        if present == "file":
            path.write_text("{}", encoding="utf-8")
        elif present == "directory":
            path.mkdir()
        every = _found(root, source)
    found = [f for f in every if f[0] != "PTL-VER-001"]
    versions = [f for f in every if f[0] == "PTL-VER-001"]
    if present != "absent" and directory not in {".hidden", ".."}:
        assert found == []
        # The target is there, but it is not the STAC object that these relations name.
        assert bool(versions) is (rel in {"latest-version", "predecessor-version"})
    else:
        assert (found, versions) == ([("PTL-LNK-006", Severity.ERROR)], [])
