"""Bytes that are no whole file of the declared format always give a finding."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import rasterio
from hypothesis import assume, example, given
from hypothesis import strategies as st
from rasterio.transform import from_bounds

from rashid_core import validate
from rashid_core._media import COG_MEDIA_TYPE, PARQUET_MEDIA_TYPE, PMTILES_MEDIA_TYPE
from rashid_core.ids import DAT_COG, DAT_FORMAT
from rashid_core.model import Finding, Severity
from tests.conftest import CatalogBuilder
from tests.integration import _data_assets as assets
from tests.property.data_live import _LEAN, seal

#: The media type and the first bytes of each format, as the specification of each states them.
_FORMATS: dict[str, tuple[str, tuple[bytes, ...]]] = {
    "parquet": (PARQUET_MEDIA_TYPE, (b"PAR1", b"PARE")),
    "pmtiles": (PMTILES_MEDIA_TYPE, (b"PMTiles", b"PM\x01\0", b"PM\x02\0")),
    "cog": (COG_MEDIA_TYPE, (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")),
    "png": ("image/png", (b"\x89PNG\r\n\x1a\n",)),
    "jpeg": ("image/jpeg", (b"\xff\xd8\xff",)),
}

_LFS = b"version https://git-lfs.github.com/"


def _write_raster(path: Path, driver: str, **options: str) -> None:
    shape = {"width": 64, "height": 64, "count": 1, "dtype": "uint8"}
    where = {"crs": "EPSG:4326", "transform": from_bounds(*assets.BBOX, 64, 64)}
    with rasterio.open(path, "w", driver=driver, **shape, **where, **options) as out:
        out.write(np.random.default_rng(0).integers(1, 200, (1, 64, 64), "uint8"))


_WRITERS: dict[str, Callable[[Path], None]] = {
    "parquet": assets.write_geoparquet,
    "pmtiles": assets.write_pmtiles,
    "cog": lambda path: _write_raster(path, "COG"),
    "bigtiff": lambda path: _write_raster(path, "COG", BIGTIFF="YES"),
    "png": lambda path: _write_raster(path, "PNG"),
    "jpeg": lambda path: _write_raster(path, "JPEG"),
}


@cache
def _valid(name: str) -> bytes:
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.bin"
        _WRITERS[name](path)
        return path.read_bytes()


def _findings(declared: str, body: bytes, *, sealed: bool, role: str = "data") -> list[Finding]:
    """What the data pass says of ``body``. Only a sealed file has its true size and checksum."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        catalog = CatalogBuilder(root)
        asset = {"href": "./a.bin", "type": _FORMATS[declared][0], "roles": [role]}
        catalog.collection("roads", assets={}).item("part", assets={"data": asset})
        catalog.write()
        document = root / "roads" / "part" / "part.json"
        document.with_name("a.bin").write_bytes(body)
        if sealed:
            seal(document)
        return list(validate(root, options=_LEAN).findings)


def _errors(found: list[Finding]) -> list[str]:
    return [f.rule_id for f in found if f.severity is Severity.ERROR]


_bodies = (
    st.sampled_from([b"", b"<!DOCTYPE html><html>Not Found</html>" * 50])
    | st.sampled_from(sorted(_WRITERS)).map(_valid)
    | st.binary(max_size=300)
)


@given(declared=st.sampled_from(sorted(_FORMATS)), body=_bodies, sealed=st.booleans())
@example(declared="parquet", body=b"<html>404</html>", sealed=True)
@example(declared="pmtiles", body=b"<html>404</html>", sealed=True)
@example(declared="png", body=b"<html>404</html>", sealed=True)
@example(declared="pmtiles", body=b"", sealed=True)
@example(declared="parquet", body=b"", sealed=False)
@example(declared="png", body=_valid("bigtiff"), sealed=True)
@example(declared="pmtiles", body=_valid("bigtiff"), sealed=False)
def test_bytes_of_another_format_are_an_error(declared: str, body: bytes, sealed: bool) -> None:
    assume(not body.startswith((*_FORMATS[declared][1], _LFS)))
    errors = _errors(_findings(declared, body, sealed=sealed))
    if declared == "cog":  # the COG check reports them too
        assert DAT_COG in errors
    else:
        assert errors == [DAT_FORMAT]


@given(
    name=st.sampled_from(["parquet", "pmtiles", "cog", "bigtiff"]),
    kept=st.floats(0, 1),
    sealed=st.booleans(),
)
@example(name="pmtiles", kept=1.0, sealed=True)  # one byte of the tile is missing
@example(name="pmtiles", kept=1.0, sealed=False)
@example(name="parquet", kept=1.0, sealed=True)
@example(name="parquet", kept=1.0, sealed=False)
def test_a_file_cut_at_any_byte_is_reported(name: str, kept: float, sealed: bool) -> None:
    body, declared = _valid(name), "cog" if name == "bigtiff" else name
    # GDAL writes four bytes behind the last block of a COG, which no reader needs.
    last = len(body) - (5 if declared == "cog" else 1)
    found = _findings(declared, body[: round(kept * last)], sealed=sealed)
    if declared == "cog":
        assert DAT_COG in {f.rule_id for f in found}
    else:
        assert _errors(found) == [DAT_FORMAT]


@pytest.mark.parametrize("sealed", [False, True])
@pytest.mark.parametrize("role", ["data", "source"])
@pytest.mark.parametrize("name", sorted(_WRITERS))
def test_a_whole_file_has_the_declared_format(name: str, role: str, sealed: bool) -> None:
    declared = "cog" if name == "bigtiff" else name
    found = _findings(declared, _valid(name), sealed=sealed, role=role)
    assert not {DAT_FORMAT, DAT_COG} & {f.rule_id for f in found}


def test_an_encrypted_parquet_file_is_parquet() -> None:
    """A file with an encrypted footer has its own signature at both ends."""
    body = b"PARE" + bytes(100) + (20).to_bytes(4, "little") + b"PARE"
    assert _errors(_findings("parquet", body, sealed=True)) == []


def test_a_parquet_footer_longer_than_the_file_is_an_error() -> None:
    """Both signatures are there, as in a file whose middle is lost."""
    body = _valid("parquet")
    assert _errors(_findings("parquet", body[:4] + body[-8:], sealed=True)) == [DAT_FORMAT]


@pytest.mark.parametrize("name", ["parquet", "pmtiles", "png"])
def test_a_git_lfs_pointer_gives_information(name: str) -> None:
    pointer = _LFS + b"spec/v1\noid sha256:00\nsize 5\n"
    found = [f for f in _findings(name, pointer, sealed=True) if f.rule_id == DAT_FORMAT]
    assert [(f.severity, "git lfs pull" in f.message) for f in found] == [(Severity.INFO, True)]


@pytest.mark.parametrize("name", sorted(_FORMATS))
@pytest.mark.parametrize("damage", ["empty", "page", "cut"])
def test_a_damaged_source_asset_does_not_fail(name: str, damage: str) -> None:
    """formats.md: a validator must not fail the format of an asset with the source role."""
    whole = _valid(name)
    body = {"empty": b"", "page": b"<html>404</html>", "cut": whole[: len(whole) // 2]}[damage]
    assert _errors(_findings(name, body, sealed=True, role="source")) == []
