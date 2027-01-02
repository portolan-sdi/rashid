"""One tree gives the same data findings from disk and over HTTPS."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, _store, validate
from tests._https import serving_tree
from tests.conftest import mutate_json
from tests.property.data_live import Spec, catalog_specs, seal, write_catalog

pytestmark = pytest.mark.integration

# The metadata passes read one local tree in both runs, so only the data pass can differ.
_DATA_ONLY = ValidationOptions(rules=(), structural=False, extensions=False, live=False)


def test_a_served_name_is_found_by_its_escaped_url(tmp_path: Path) -> None:
    (tmp_path / "my data #1,2[a]^.bin").write_bytes(b"abc")
    with serving_tree(tmp_path) as served:
        url = served.url("my%20data%20%231,2[a]^.bin")
        assert _store.get(url) == b"abc"
        # A probe goes out over urllib.
        assert _store.probe(url, "HEAD", {})[-1].status == 200


def _rewrite(change: Callable[[bytes], bytes], *, sealed: bool) -> Callable[[Path, Path], None]:
    """A fault in the bytes of an asset, with or without a true size and checksum."""

    def apply(document: Path, file: Path) -> None:
        file.write_bytes(change(file.read_bytes()))
        if sealed:
            seal(document)

    return apply


def _rename(document: Path, file: Path) -> None:
    """A name that an href must escape."""
    file.rename(file.with_name(f"my data #1%{file.suffix}"))
    href = f"./my%20data%20%231%25{file.suffix}"
    mutate_json(document, lambda data: data["assets"]["data"].update(href=href))


_CHANGES: dict[str, Callable[[Path, Path], None]] = {
    "none": lambda _document, _file: None,
    "renamed": _rename,
    "cut": _rewrite(lambda body: body[: len(body) * 2 // 3], sealed=True),
    "cut, not described": _rewrite(lambda body: body[: len(body) * 2 // 3], sealed=False),
    "html": _rewrite(lambda _body: b"<html>gone</html>" * 99, sealed=True),
    "changed": _rewrite(lambda body: body[:-1] + b"?", sealed=False),
}


def _change(root: Path, name: str) -> None:
    """Apply one change to the first data file of each kind."""
    for suffix in ("parquet", "tif"):
        for file in sorted(root.rglob(f"data.{suffix}"))[:1]:
            (document,) = file.parent.glob("*.json")
            _CHANGES[name](document, file)


def _findings(target: Path | str, place: str) -> list[tuple[str, str, str, str]]:
    """What the run says, with every spelling of the place where it read the tree taken out."""
    report = validate(target, options=_DATA_ONLY)
    return sorted(
        (f.severity.value, f.rule_id, f.path, _plain(f.message, place))
        for f in report.findings
        if f.rule_id != "PTL-GEN-002" or f.severity is not Severity.INFO  # each crawl has that one
    )


def _plain(message: str, place: str) -> str:
    return message.replace("/vsicurl/", "").replace(place, "")


_MIXED = [Spec("raster", "a"), Spec("vector", "v", 0)]


@pytest.mark.parametrize("change", sorted(_CHANGES))
def test_each_change_gives_the_same_findings_on_disk_and_over_https(change: str) -> None:
    _compare(_MIXED, change)


@settings(max_examples=3)
@given(specs=catalog_specs(), change=st.sampled_from(sorted(_CHANGES)))
def test_a_run_on_disk_and_one_over_https_agree(specs: list[Spec], change: str) -> None:
    _compare(specs, change)


def _compare(specs: list[Spec], change: str) -> None:
    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = write_catalog(Path(tmp).resolve() / "catalog", specs)
        _change(root, change)
        authority = Path(tmp) / "ca.pem"
        with serving_tree(root) as served:
            authority.write_bytes(served.ca_pem)
            patch.setenv("GDAL_CURL_CA_BUNDLE", str(authority))
            remote = _findings(served.url("catalog.json"), f"{served.base}/")
        assert _findings(root, f"{root}/") == remote
