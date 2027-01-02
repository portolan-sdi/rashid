"""The report counts each thing that a run left out, and only those."""

from __future__ import annotations

import tempfile
from pathlib import Path

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, validate
from rashid_core.data.reader import LocalOnlyReader
from tests.conftest import CatalogBuilder

_PLACES = {"present": "./a{}.bin", "absent": "./a{}.bin", "remote": "https://example.invalid/a{}"}


@given(
    places=st.lists(st.sampled_from(sorted(_PLACES)), max_size=6),
    data=st.booleans(),
)
@example(places=["absent", "remote", "present"], data=True)
@example(places=["absent", "remote", "present"], data=False)
def test_each_asset_that_was_not_read_is_counted(places: list[str], data: bool) -> None:
    assets = {
        f"a{i}": {"href": _PLACES[place].format(i), "roles": ["data"]}
        for i, place in enumerate(places)
    }
    with tempfile.TemporaryDirectory() as tmp:
        builder = CatalogBuilder(Path(tmp) / "catalog")
        builder.collection("roads", assets=assets)
        root = builder.write()
        for i, place in enumerate(places):
            if place == "present":
                (root / "roads" / f"a{i}.bin").write_bytes(b"x")
        options = ValidationOptions(
            rules=(), structural=False, data=data, data_reader_factory=LocalOnlyReader
        )
        report = validate(root, options=options)
    expected = {
        ("assets", "no_data"): 0 if data else len(places),
        ("remote_assets", "local_scope"): places.count("remote") if data else 0,
        ("files", "absent"): places.count("absent"),
        ("objects", "no_structural"): 2,  # the catalog and its collection
    }
    found = {(entry.what, entry.reason): entry.count for entry in report.not_checked}
    assert found == {key: count for key, count in expected.items() if count}
