"""``--deep-raster``: an empty or constant base is an error only under overviews that hold data."""

from __future__ import annotations

import dataclasses
import functools
import math
import shutil
import tempfile
import tracemalloc
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import rasterio
import rasterio.shutil
from click.testing import CliRunner
from hypothesis import example, given
from hypothesis import strategies as st
from rasterio.errors import RasterioIOError
from rasterio.windows import Window

from rashid_core import ValidationOptions, validate
from rashid_core.cli import main
from rashid_core.config import RulesConfig
from rashid_core.data.formats import raster
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_RASTER_BASE
from rashid_core.model import Severity
from rashid_core.registry import check_ids
from tests.property.data_live import Spec, first_item, write_catalog

_RESAMPLINGS = ["NEAREST", "AVERAGE", "BILINEAR", "CUBIC", "CUBICSPLINE", "LANCZOS", "MODE", "RMS"]
_COMPRESSIONS = ["NONE", "DEFLATE", "LERC", "JPEG"]


def _write(path: Path, pixels: np.ndarray[Any, Any], **options: Any) -> None:
    count, height, width = pixels.shape
    shape = {"count": count, "height": height, "width": width, "dtype": pixels.dtype}
    if options.get("INTERLEAVE") == "BAND":  # before GDAL 3.11, the COG driver ignores it
        options |= {"tiled": True, "blockxsize": 128, "blockysize": 128}
        with rasterio.open(path, "w", driver="GTiff", **shape, **options) as out:
            out.write(pixels)
            out.build_overviews([2, 4])
        return
    options = {"COMPRESS": "NONE", "BLOCKSIZE": 128, **shape, **options}
    with rasterio.open(path, "w", driver="COG", **options) as out:
        out.write(pixels)


def _overwrite(path: Path, value: float, *, bands: tuple[int, ...] = (1,)) -> None:
    """Replace the full-resolution pixels and leave the overviews, as a failed rewrite does."""
    with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
        for band in bands:
            out.write(np.full((out.height, out.width), value, dtype=out.dtypes[0]), band)


def _deep(path: Path, *, remote: bool = False) -> list[tuple[Severity, str]]:
    located = Locator(is_remote=False, source=str(path))
    with AssetFiles(located) as files:
        files.raster()  # opened from disk, then treated as remote
        files.located = dataclasses.replace(located, is_remote=remote)
        found = raster.check_base_pixels("data", files, check_ended=lambda: None)
    assert {defect.rule_id for defect in found} <= {DAT_RASTER_BASE}
    return [(defect.severity, defect.message) for defect in found]


def _ramp(size: int, *, count: int = 1, dtype: str = "uint8") -> np.ndarray[Any, Any]:
    """Pixels from 1 to 200 that vary at every scale."""
    row = np.linspace(1, 200, size)
    return np.broadcast_to(np.add.outer(row, row) / 2, (count, size, size)).astype(dtype)


@given(
    size=st.integers(1, 700),
    kind=st.sampled_from(["ramp", "constant", "empty", "one-pixel", "noise", "nan"]),
    dtype=st.sampled_from(
        ["uint8", "int16", "int32", "uint32", "int64", "uint64", "float32", "float64"]
    ),
    nodata=st.sampled_from([None, 0]),
    resampling=st.sampled_from(_RESAMPLINGS),
    compression=st.sampled_from(_COMPRESSIONS),
    value=st.sampled_from([0, 7, 0.1, 199.7]) | st.integers(-(2**63), 2**64 - 1),
)
@example(500, "one-pixel", "float32", 0, "CUBIC", "NONE", 7)
@example(500, "empty", "uint8", 0, "AVERAGE", "NONE", 7)
@example(130, "one-pixel", "uint8", 0, "BILINEAR", "JPEG", 0)
@example(500, "nan", "float32", None, "AVERAGE", "DEFLATE", 0.1)
@example(700, "constant", "float32", None, "LANCZOS", "NONE", 0.1)
@example(129, "constant", "float64", None, "AVERAGE", "NONE", 7)
@example(700, "constant", "uint8", None, "CUBIC", "JPEG", 7)
@example(700, "constant", "int64", None, "LANCZOS", "DEFLATE", 2**60 + 12345)
@example(700, "constant", "uint64", None, "CUBIC", "DEFLATE", 2**64 - 1)
@example(700, "constant", "uint64", None, "LANCZOS", "DEFLATE", 2**64 - 2**17 - 1)
@example(501, "constant", "float64", None, "RMS", "NONE", -0.1)
def test_a_raster_whose_overviews_come_from_its_base_has_no_finding(  # noqa: PLR0913, PLR0917 - one draw per creation option
    size: int,
    kind: str,
    dtype: str,
    nodata: int | None,
    resampling: str,
    compression: str,
    value: float,
) -> None:
    pixels = np.zeros((1, size, size), dtype=dtype)
    if kind == "ramp":
        pixels = _ramp(size, dtype=dtype)
    elif kind in {"constant", "nan"}:
        limits = np.iinfo(dtype) if np.issubdtype(dtype, np.integer) else None
        pixels[:] = value if limits is None else min(max(int(value), limits.min), limits.max)
    elif kind == "one-pixel":
        pixels[0, size // 2, size // 2] = 9
    elif kind == "noise":
        pixels[:] = np.random.default_rng(size).integers(0, 200, pixels.shape)
    if kind == "nan" and dtype.startswith("float"):
        pixels[:, : size // 2] = np.nan
    supported = {"JPEG": dtype == "uint8", "LERC": dtype not in {"int64", "uint64"}}
    options = {"COMPRESS": compression if supported.get(compression, True) else "NONE"}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        _write(path, pixels, nodata=nodata, RESAMPLING=resampling, **options)
        assert _deep(path) == []


@given(
    size=st.integers(129, 700),
    dtype=st.sampled_from(["uint8", "int16", "float32"]),
    fill=st.sampled_from([0, 5, 255]),
    has_nodata=st.booleans(),
    count=st.integers(1, 3),
    data=st.data(),
)
def test_a_lost_base_is_an_error(  # noqa: PLR0913, PLR0917 - one draw per property of the file
    size: int, dtype: str, fill: int, has_nodata: bool, count: int, data: st.DataObject
) -> None:
    lost = data.draw(st.sets(st.integers(1, count), min_size=1).map(sorted))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        _write(path, _ramp(size, count=count, dtype=dtype), nodata=fill if has_nodata else None)
        _overwrite(path, fill, bands=tuple(lost))
        ((severity, message),) = _deep(path)
    assert severity is Severity.ERROR
    assert f"band(s) {lost}" in message
    assert ("no valid pixel" in message) is has_nodata
    assert ("one constant value" in message) is not has_nodata


def test_a_base_with_one_pixel_left_is_not_empty(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write(path, _ramp(300), nodata=0)
    _overwrite(path, 0)
    with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
        out.write(np.ones((1, 1), dtype="uint8"), 1, window=Window(299, 299, 1, 1))
    assert _deep(path) == []


@pytest.mark.parametrize(("masked", "errors"), [(True, 1), (False, 0)])
def test_a_lossy_raster_is_compared_by_its_mask_only(
    tmp_path: Path, masked: bool, errors: int
) -> None:
    """A lossy codec can itself empty the base, and the mask has a lossless codec."""
    path = tmp_path / "a.tif"
    flat = tmp_path / "flat.tif"
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            flat, "w", driver="GTiff", height=300, width=300, count=1, dtype="uint8"
        ) as out,
    ):
        out.write(_ramp(300))
        if masked:
            out.write_mask(np.full((300, 300), 255, dtype="uint8"))
    rasterio.shutil.copy(flat, path, driver="COG", COMPRESS="JPEG", BLOCKSIZE=128)
    with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
        if masked:
            out.write_mask(np.zeros((300, 300), dtype="uint8"))
        else:
            out.write(np.zeros((1, 300, 300), dtype="uint8"))
    assert len(_deep(path)) == errors


def test_adjacent_large_integers_are_different_values(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    pixels = np.full((1, 300, 300), 150_000, dtype="int32")
    pixels[:, 150:] = 150_001
    _write(path, pixels)
    _overwrite(path, 0)
    ((severity, _message),) = _deep(path)
    assert severity is Severity.ERROR


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_a_lost_base_under_large_64_bit_integers_is_an_error(tmp_path: Path, dtype: str) -> None:
    path = tmp_path / "a.tif"
    pixels = np.full((1, 300, 300), 2**60, dtype=dtype)
    pixels[:, 150:] = 2**60 + 2**20
    _write(path, pixels)
    _overwrite(path, 0)
    assert len(_deep(path)) == 1


@pytest.mark.parametrize("fill", [2**64 - 1, 2**64 - 2**17])
def test_a_base_lost_to_the_largest_integers_is_an_error(tmp_path: Path, fill: int) -> None:
    """A resampled one can overflow to one other value, but the overviews here hold several."""
    path = tmp_path / "a.tif"
    _write(path, _ramp(700, dtype="uint64"))
    _overwrite(path, fill)
    assert len(_deep(path)) == 1


@pytest.mark.parametrize(
    ("overflow", "errors"), [([0], 0), ([2**63], 0), ([2**63, 0], 1), ([0, 2**63], 1)]
)
def test_the_overflow_of_the_largest_integer_is_one_value_of_any_size(
    tmp_path: Path, overflow: list[int], errors: int
) -> None:
    """GDAL casts 2**64 to uint64, which is undefined in C++: Linux gives 0, and Windows does not."""
    path = tmp_path / "a.tif"
    near = [2**64 - 1, 2**64 - 2048, 2**64 - 4096]
    rows = np.resize(np.array([*near, *overflow], dtype="uint64"), 90)
    pixels = np.broadcast_to(np.repeat(rows, 8)[:, None], (1, 720, 720))
    _write(path, pixels, RESAMPLING="NEAREST")
    _overwrite(path, 2**64 - 1)
    assert len(_deep(path)) == errors


@pytest.mark.parametrize(
    ("dtype", "fill", "shown"),
    [
        ("int64", 0, (2**60, 2**60 + 1)),
        ("uint64", 2**64 - 1, (0, 1)),
        ("float32", 1_000_000, (1_000_001, 1_000_002)),
        ("float32", 1_000_000, (1_000_002, 1_000_001)),
        ("int16", 7, (-7, 7)),
        ("int8", -128, (-127, 127)),
        ("complex64", 0, (1j, 2j)),
        ("complex64", 1_000_000, (1_000_000, 1_000_000 + 1j)),
    ],
)
def test_only_rounding_of_the_base_explains_an_overview(
    tmp_path: Path, dtype: str, fill: int, shown: tuple[complex, complex]
) -> None:
    path = tmp_path / "a.tif"
    pixels = np.full((1, 300, 300), shown[0], dtype=dtype)
    pixels[:, 150:] = shown[1]
    _write(path, pixels, RESAMPLING="NEAREST")
    _overwrite(path, fill)
    assert len(_deep(path)) == 1


def test_the_root_mean_square_of_the_lowest_integer_is_explained() -> None:
    shown = raster._Pixels(np.int8(-128))
    shown.add(np.ma.array([128], dtype="int16"))
    assert shown.anchors == [128.0]
    both = raster._Pixels(np.complex64(-3 - 4j))
    both.add(np.ma.array([3 + 4j], dtype="complex64"))
    assert both.anchors == [3 + 4j]


def test_a_block_too_large_for_memory_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.tif"
    _write(path, np.ones((1, 300, 300), dtype="uint8"))
    with rasterio.open(path) as src:
        size = math.prod(src.block_shapes[0])
    for limit, count in ((size, 0), (size - 1, 1)):
        monkeypatch.setattr(raster, "_MAX_BLOCK_BYTES", limit)
        found = _deep(path)
        assert [severity for severity, _ in found] == [Severity.INFO] * count


@pytest.mark.parametrize("dtype", ["uint8", "uint64"])
def test_an_overview_block_too_large_for_memory_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    path = tmp_path / "a.tif"
    lost = np.iinfo(dtype).max
    _write(path, np.arange(90_000, dtype=dtype).reshape(1, 300, 300))
    _overwrite(path, lost)
    sizes = iter([1, 2])
    monkeypatch.setattr(raster, "_block_bytes", lambda _src: next(sizes, 2))
    monkeypatch.setattr(raster, "_MAX_BLOCK_BYTES", 1)
    ((severity, message),) = _deep(path)
    assert severity is Severity.INFO
    assert "too large" in message


def test_a_raster_that_does_not_decode_hides_the_signature_of_its_url(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write(path, np.ones((1, 64, 64), dtype="uint8"))
    url = "https://data.example.com/a.tif?sig=secret"
    with (
        mock.patch.object(Locator, "gdal_path", return_value=str(path)),
        AssetFiles(Locator(is_remote=True, source=url)) as files,
    ):
        ask = mock.Mock(side_effect=RasterioIOError("a.tif?sig=secret, band 1: 403"))
        (found,) = raster.check_base_pixels("data", files, check_ended=ask)
    assert "403" in found.message
    assert "secret" not in found.message


@pytest.mark.parametrize("tiled", [True, False])
def test_a_large_block_is_compared_in_pieces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiled: bool
) -> None:
    path = tmp_path / "a.tif"
    shape = {"tiled": True, "blockxsize": 256, "blockysize": 256} if tiled else {"blockysize": 200}
    with rasterio.open(path, "w", height=300, width=300, count=1, dtype="uint8", **shape) as out:
        out.write(np.ones((1, 300, 300), dtype="uint8"))
    monkeypatch.setattr(raster, "_PIECE_PIXELS", 1000)
    with rasterio.open(path) as src:
        seen = np.zeros((300, 300), dtype="uint8")
        for window in raster._pieces(src):
            assert window.width * window.height <= 1000
            seen[window.toslices()] += 1
    assert (seen == 1).all()


def test_the_comparison_copies_a_small_part_of_a_large_block(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    shape = {"tiled": True, "blockxsize": 4096, "blockysize": 4096}
    with rasterio.open(
        path, "w", height=4096, width=4096, count=1, dtype="uint8", compress="deflate", **shape
    ) as out:
        out.write(np.ones((1, 4096, 4096), dtype="uint8"))
    _deep(path)  # the imports are done before the measurement
    tracemalloc.start()
    try:
        assert _deep(path) == []
        assert tracemalloc.get_traced_memory()[1] < 4096 * 4096
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize(("size", "count"), [(53_687_091, 0), (53_687_092, 1)])
def test_a_block_of_a_fifth_of_256_mib_is_the_largest_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int, count: int
) -> None:
    path = tmp_path / "a.tif"
    _write(path, np.ones((1, 64, 64), dtype="uint8"))
    monkeypatch.setattr(raster, "_block_bytes", lambda _src: size)
    assert len(_deep(path)) == count


def test_a_block_holds_every_band_that_is_interleaved_by_pixel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.tif"
    for layout, count in (("PIXEL", 1), ("BAND", 0)):
        _write(path, np.ones((3, 300, 300), dtype="uint8"), INTERLEAVE=layout)
        with rasterio.open(path) as src:
            monkeypatch.setattr(raster, "_MAX_BLOCK_BYTES", math.prod(src.block_shapes[0]))
        assert len(_deep(path)) == count


def test_complex_integers_are_read(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    options: dict[str, Any] = {"height": 64, "width": 64, "count": 1, "dtype": "complex_int16"}
    with rasterio.open(path, "w", **options) as out:
        out.write(np.ones((1, 64, 64), dtype="complex64"))
    assert _deep(path) == []


@pytest.mark.parametrize("near", [None, np.uint8(1)])
def test_the_first_proof_ends_the_overview_scan(monkeypatch: pytest.MonkeyPatch, near: Any) -> None:
    """A later block that does not decode cannot hide it."""
    monkeypatch.setattr(raster, "_block_bytes", lambda _src: 1)
    overview = mock.Mock()
    overview.block_windows.return_value = [((0, i), Window(i, 0, 1, 1)) for i in range(2)]
    block = np.ma.array([7, 9], dtype="uint8")
    overview.read.side_effect = [block, RasterioIOError("unreadable")]
    shown = raster._shown(overview, 1, near, lambda: None)
    assert shown.first == 7


def test_the_end_of_the_pass_stops_the_scan_between_two_bands(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write(path, np.ones((3, 64, 64), dtype="uint8"), INTERLEAVE="BAND")
    ended = RuntimeError("ended")
    ask = mock.Mock(side_effect=[None, ended])
    with (
        AssetFiles(Locator(is_remote=False, source=str(path))) as files,
        pytest.raises(RuntimeError, match="ended"),
    ):
        raster.check_base_pixels("data", files, check_ended=ask)
    assert ask.call_count == 2


@pytest.mark.parametrize("fill", [0, -1e20])
def test_a_lost_base_under_large_adjacent_floats_is_an_error(tmp_path: Path, fill: float) -> None:
    """The tolerance grows neither with the overview's values nor with the fill of the base."""
    path = tmp_path / "a.tif"
    pixels = np.full((1, 300, 300), 1_000_000, dtype="float32")
    pixels[:, 150:] = 1_000_001
    _write(path, pixels)
    _overwrite(path, fill)
    assert len(_deep(path)) == 1


def test_a_mask_beside_the_file_gives_no_verdict(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write(path, _ramp(300), COMPRESS="JPEG")
    assert _deep(path) == []
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=False),
        rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out,
    ):
        out.write_mask(np.zeros((300, 300), dtype="uint8"))
    mask = path.with_name("a.tif.msk")
    assert mask.exists()
    assert _deep(path) == []
    mask.write_bytes(mask.read_bytes()[:-20])
    assert _deep(path) == []  # the pixels of the file itself still decode


def test_lossy_overviews_over_a_lossless_base_are_not_compared(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    options: dict[str, Any] = {"count": 1, "height": 300, "width": 300, "dtype": "uint8"}
    options |= {"tiled": True, "blockxsize": 128, "blockysize": 128, "compress": "DEFLATE"}
    with rasterio.open(path, "w", driver="GTiff", **options) as out:
        out.write(_ramp(300))
    with rasterio.Env(COMPRESS_OVERVIEW="JPEG"), rasterio.open(path, "r+") as out:
        out.build_overviews([2, 4])
    _overwrite(path, 0)
    assert _deep(path) == []


def test_an_overview_that_does_not_open_is_an_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.tif"
    _write(path, _ramp(300))
    _overwrite(path, 0)

    def fail(_files: AssetFiles, _level: int) -> None:
        raise RasterioIOError("HTTP 503")

    monkeypatch.setattr(AssetFiles, "overview", fail)
    assert [severity for severity, _ in _deep(path)] == [Severity.INFO]


@pytest.mark.parametrize(("base", "errors"), [([0.0], 1), ([149_999.0, 150_000.0, 150_001.0], 0)])
def test_large_floats_that_differ_by_one_are_different_values(
    tmp_path: Path, base: list[float], errors: int
) -> None:
    path = tmp_path / "a.tif"
    pixels = np.repeat(np.array([149_999.0, 150_000.0, 150_001.0], "float32"), 30_000)
    _write(path, pixels.reshape(1, 300, 300))
    with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as out:
        out.write(np.resize(np.array(base, "float32"), (300, 300)), 1)
    assert len(_deep(path)) == errors


def test_a_virtual_raster_is_never_scanned(tmp_path: Path) -> None:
    """A VRT with a TIFF media type can point at files outside the catalog."""
    source = tmp_path / "source.tif"
    _write(source, _ramp(300))
    virtual = tmp_path / "a.tif"
    rasterio.shutil.copy(source, virtual, driver="VRT")
    scanned = []
    with AssetFiles(Locator(is_remote=False, source=str(virtual))) as files:
        found = raster.check_base_pixels("data", files, check_ended=lambda: scanned.append(1))
    assert found == []
    assert scanned == []


@pytest.mark.parametrize("band", [1, 2])
def test_an_unreadable_overview_keeps_the_error_of_another_band(tmp_path: Path, band: int) -> None:
    path = tmp_path / "a.tif"
    _write(path, _ramp(300, count=2), nodata=0, COMPRESS="DEFLATE", INTERLEAVE="BAND")
    with rasterio.open(path) as src:
        level = len(src.overviews(1)) - 1
        offset, size = (
            int(src.get_tag_item(f"BLOCK_{field}_0_0", "TIFF", bidx=band, ovr=level))
            for field in ("OFFSET", "SIZE")
        )
    _overwrite(path, 0, bands=(1, 2))
    content = bytearray(path.read_bytes())
    content[offset : offset + size] = b"\xff" * size
    path.write_bytes(content)
    assert {severity for severity, _ in _deep(path)} == {Severity.ERROR, Severity.INFO}


@pytest.mark.parametrize("blocks", [2, 25])
def test_the_scan_stops_when_the_pass_ends(tmp_path: Path, blocks: int) -> None:
    """The base has 25 blocks, so the second case stops in the overview."""
    path = tmp_path / "a.tif"
    _write(path, _ramp(600))
    _overwrite(path, 0)
    asked = iter([None] * blocks)
    with (
        AssetFiles(Locator(is_remote=False, source=str(path))) as files,
        pytest.raises(StopIteration),
    ):
        raster.check_base_pixels("data", files, check_ended=lambda: next(asked))


def test_the_rule_enables_the_data_pass_only_with_the_option(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "catalog", [Spec("raster", "a")])
    others = check_ids("data", enables_pass_only=True) - {DAT_RASTER_BASE}
    config = RulesConfig(disabled=others)
    for deep in (False, True):
        report = validate(root, options=ValidationOptions(config=config, deep_raster=deep))
        assert ("data" in report.passes) is deep


def test_a_base_of_nan_without_nodata_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write(path, _ramp(300, dtype="float32"))
    _overwrite(path, float("nan"))
    ((severity, message),) = _deep(path)
    assert severity is Severity.ERROR
    assert "no valid pixel" in message


def _corrupt_last_block(path: Path) -> None:
    with rasterio.open(path) as src:
        offset, size = (
            int(src.get_tag_item(f"BLOCK_{field}_1_1", "TIFF", bidx=1))
            for field in ("OFFSET", "SIZE")
        )
    content = bytearray(path.read_bytes())
    content[offset : offset + size] = b"\xff" * size
    path.write_bytes(content)


@pytest.mark.parametrize(("remote", "severity"), [(False, Severity.ERROR), (True, Severity.INFO)])
def test_a_block_that_does_not_decode(tmp_path: Path, remote: bool, severity: Severity) -> None:
    """A remote read can fail for the network's reasons, so only a local one proves the fault."""
    path = tmp_path / "a.tif"
    _write(path, _ramp(256), COMPRESS="DEFLATE")
    _corrupt_last_block(path)
    ((found, message),) = _deep(path, remote=remote)
    assert found is severity
    assert "column 128, row 128" in message


def test_the_check_runs_only_when_asked(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "catalog", [Spec("raster", "a")])
    path = first_item(root / "raster-a").parent / "data.tif"
    _write(path, _ramp(300))
    _overwrite(path, 0)
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    run = functools.partial(CliRunner().invoke, main)
    assert DAT_RASTER_BASE not in run(["check", str(root), "--json"]).output
    assert DAT_RASTER_BASE in run(["check", str(copy), "--json", "--deep-raster"]).output
    found = {
        f.rule_id for f in validate(root, options=ValidationOptions(deep_raster=True)).findings
    }
    assert DAT_RASTER_BASE in found


def test_deep_raster_without_the_data_pass_is_a_usage_error(tmp_path: Path) -> None:
    result = CliRunner().invoke(main, ["check", str(tmp_path), "--deep-raster", "--no-data"])
    assert result.exit_code == 2
    assert "--deep-raster" in result.output
