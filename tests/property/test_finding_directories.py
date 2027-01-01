"""A file finding names its directory: portolan-cli prints the message without the path."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from tests.conftest import CatalogBuilder, findings_for

pytestmark = pytest.mark.integration

# Spaces, quotes, and percent signs, in names that every platform can write.
_NAMES = st.from_regex(r"[abd1東'%(][abd1東'%( -]{0,6}[abd1東')]", fullmatch=True)
_METADATA_ONLY = ValidationOptions(data=False, structural=False, extensions=False)

#: What each README does wrong, and the rules that report it on a collection.
_READMES = {
    "": ["PTL-FIL-004"],
    " \n\t": ["PTL-FIL-004"],
    "Roads.\n": ["PTL-FIL-004", "PTL-FIL-005"],
    "# Roads\n": ["PTL-FIL-005"],
    "# Roads\n\nLicense: CC0-1.0\n": ["PTL-FIL-005"],
}


@given(
    st.lists(_NAMES, min_size=1, max_size=3),
    st.sets(st.sampled_from(["AGENTS.md", "README.md"]), min_size=1),
    st.sampled_from(sorted(_READMES)),
)
def test_every_file_finding_names_its_directory(
    names: list[str], absent: set[str], readme: str
) -> None:
    *parents, collection = names
    directory = "/".join(names)
    with tempfile.TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp) / "catalog")
        parent = catalog
        for name in parents:
            parent = parent.subcatalog(name)
        parent.collection(collection)
        root = catalog.write()

        (root / directory / "README.md").write_text(readme, encoding="utf-8")
        bad_content = validate(root, options=_METADATA_ONLY)
        for name in absent:
            (root / directory / name).unlink()
        no_file = validate(root, options=_METADATA_ONLY)

    for rule in _READMES[readme]:
        found = findings_for(bad_content, rule)
        assert found
        assert all(f"{directory}/README.md" in finding.message for finding in found)
    rules = {"AGENTS.md": "PTL-FIL-002", "README.md": "PTL-FIL-003"}
    missing = findings_for(no_file, "PTL-FIL-001")
    assert len(missing) == len(absent)
    assert all(f"'{directory}'" in finding.message for finding in missing)
    for name in absent:
        (link,) = findings_for(no_file, rules[name])
        assert f"{directory}/{name}" in link.message
        assert str(link.fix_hint).startswith(f"create {directory}/{name}, or ")
