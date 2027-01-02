"""Public CLI regressions for the GeoParquet and file-owner checks."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import rasterio
from hypothesis import assume, example, given
from hypothesis import strategies as st
from rasterio.enums import Resampling
from rasterio.transform import from_bounds

from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.raster import check_raster
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_OVERVIEWS
from rashid_core.model import Severity
from tests.integration import _data_assets as assets
from tests.integration._owner_catalog import _catalog, _declare, _findings

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("factors", [[2], [16], [2, 32], [3, 4]])
def test_overview_pyramid_depth_and_reductions(tmp_path: Path, factors: list[int]) -> None:
    """Presence alone does not prove the pyramid reaches a tile at valid steps."""
    directory = _catalog(tmp_path)
    path = directory / "image.tif"
    assets.write_cog(path, size=1024, blocksize=256, overviews=False)
    with rasterio.open(path, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as dst:
        dst.build_overviews(factors, Resampling.nearest)
    _declare(directory, [path.name])
    findings = _findings(tmp_path, "PTL-DAT-011")
    assert len(findings) == 1
    assert findings[0]["severity"] == "error"
    # Actual level sizes, not Rasterio's rounded factors.
    sizes = ", ".join(f"{math.ceil(1024 / f)}x{math.ceil(1024 / f)}" for f in factors)
    assert f"overview levels {sizes} " in findings[0]["message"]
    assets.write_cog(path, size=1024, blocksize=256)
    assert not _findings(tmp_path, "PTL-DAT-011")


@pytest.mark.parametrize("width", [1, 21])
@pytest.mark.parametrize("factors", [[2, 4, 8], [2, 4, 8, 16], [4, 8], [4, 10]])
def test_narrow_raster_uses_actual_overview_dimensions(
    tmp_path: Path, factors: list[int], width: int
) -> None:
    """21x2048 at nominal 8x is 3x256, despite Rasterio reporting factor 7."""

    directory = _catalog(tmp_path)
    path = directory / "narrow.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=2048,
        count=1,
        dtype="uint8",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        crs="EPSG:4326",
        transform=from_bounds(*assets.BBOX, width, 2048),
    ) as dst:
        dst.build_overviews(factors, Resampling.nearest)
    _declare(directory, [path.name])
    with rasterio.open(
        path, overview_level=factors.index(8) if 8 in factors else len(factors) - 1
    ) as overview:
        assert overview.width == (1 if width == 1 else 3)
        assert overview.height <= 256
    assert not _findings(tmp_path, "PTL-DAT-011")


def test_ordinary_cog_overviews_reuse_the_open_dataset(tmp_path: Path) -> None:
    from rashid_core import _trace

    directory = _catalog(tmp_path)
    path = directory / "ordinary.tif"
    assets.write_cog(path, size=1024, blocksize=256)
    _declare(directory, [path.name])
    with rasterio.open(path) as src:
        assert src.overviews(1) == [2, 4]
    with _trace.counting() as counts:
        assert not _findings(tmp_path, "PTL-DAT-011")
    assert counts["raster.opens"] == 1


def test_square_cog_rounded_overview_factors(tmp_path: Path) -> None:
    """A 32px overview of a 1000px raster is reported as factor 31."""
    from rasterio.shutil import copy as copy_raster

    directory = _catalog(tmp_path)
    source = directory / "source.tif"
    path = directory / "image.tif"
    assets.write_cog(source, size=1000, blocksize=256, overviews=False)
    with rasterio.open(source, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as dst:
        dst.build_overviews([2, 4, 8, 16, 32], Resampling.nearest)
    copy_raster(source, path, driver="COG", BLOCKSIZE=256, OVERVIEWS="FORCE_USE_EXISTING")
    _declare(directory, [path.name])
    with rasterio.open(path) as src:
        assert src.overviews(1) == [2, 4, 8, 16, 31]
    assert not _findings(tmp_path, "PTL-DAT-011")


def test_gdal_cog_overviews_rounding_down_pass(tmp_path: Path) -> None:
    """GDAL's COG driver writes 4000x1001 levels as 2000x500 ... 250x62."""
    import numpy as np

    directory = _catalog(tmp_path)
    path = directory / "odd.tif"
    with rasterio.open(
        path,
        "w",
        driver="COG",
        width=4000,
        height=1001,
        count=1,
        dtype="uint8",
        blocksize=256,
        crs="EPSG:4326",
        transform=from_bounds(*assets.BBOX, 4000, 1001),
    ) as dst:
        dst.write(np.ones((1, 1001, 4000), "uint8"))
    _declare(directory, [path.name])
    with rasterio.open(path, overview_level=3) as overview:
        assert (overview.height, overview.width) == (62, 250)
    assert not _findings(tmp_path, "PTL-DAT-011")


def _overview_errors(width: int, height: int, tile: int, factors: list[int]) -> list[str]:
    """The PTL-DAT-011 errors of a raster with these overviews. Its pixels stay unwritten."""
    shape = {"width": width, "height": height, "count": 1, "dtype": "uint8"}
    tiles = {"tiled": True, "blockxsize": tile, "blockysize": tile, "SPARSE_OK": "TRUE"}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        with rasterio.open(path, "w", driver="GTiff", **shape, **tiles) as dst:
            if factors:
                dst.build_overviews(factors, Resampling.nearest)
        located = Locator(is_remote=False, source=str(path))
        with AssetFiles(located) as files:
            found = [d for d in check_raster("a", {}, located, files) if d.rule_id == DAT_OVERVIEWS]
    assert {d.severity for d in found} <= {Severity.ERROR}
    return [d.message for d in found]


_SIDES = st.integers(1, 4000)


@given(width=_SIDES, height=_SIDES, steps=st.lists(st.integers(2, 10), max_size=4))
@example(width=1024, height=128, steps=[2])  # one tile down, eight across
@example(width=128, height=1024, steps=[2])
@example(width=1024, height=130, steps=[2])  # 65 pixels, one more than the tile
@example(width=1024, height=64, steps=[])  # larger than one tile, so it needs an overview
def test_valid_steps_must_reach_one_tile_across_or_down(
    width: int, height: int, steps: list[int]
) -> None:
    """formats.md, Optimized GeoTIFF conformance: until the coarsest level spans one tile."""
    tile = 64
    assume(width != tile)  # rasterio takes a file as wide as its tile for a striped one
    factors = list(itertools.accumulate(steps, lambda one, other: one * other))
    # The factor that GDAL reports for a level is only certain when the level is wider than that.
    factors = [factor for factor in factors if factor * factor < (width if width > 1 else height)]
    coarsest = [math.ceil(side / (factors or [1])[-1]) for side in (width, height)]
    # How one tile counts a level of 64.5 pixels, which GDAL stores as 65, is not stated.
    assume(
        not any(
            side // (factors or [1])[-1] == tile < level
            for side, level in zip((width, height), coarsest, strict=True)
        )
    )
    conforms = max(width, height) <= tile or (bool(factors) and min(coarsest) <= tile)
    found = _overview_errors(width, height, tile, factors)
    assert len(found) == (not conforms)
    assert all(("stop before" if factors else "no internal overviews") in text for text in found)


@given(across=st.integers(10, 20), down=st.integers(10, 20), steps=st.sampled_from([(11,), (2, 3)]))
def test_a_step_outside_2_to_10_is_reported_at_any_shape(
    across: int, down: int, steps: tuple[int, ...]
) -> None:
    """Each side is a multiple of every factor, so no level size is rounded."""
    common = math.prod(steps)
    (message,) = _overview_errors(across * common, down * common, 16, list(steps))
    assert "must reduce each preceding level by 2–10" in message


@pytest.mark.parametrize(("width", "height"), [(4096, 512), (512, 4096), (2048, 2048), (1100, 700)])
def test_the_default_overviews_of_rio_cogeo_conform(
    tmp_path: Path, width: int, height: int
) -> None:
    """rio-cogeo stops once the smaller side of a level fits one tile."""
    import numpy as np
    from rio_cogeo.cogeo import cog_translate
    from rio_cogeo.profiles import cog_profiles

    directory = _catalog(tmp_path)
    source, path = tmp_path / "source.tif", directory / "image.tif"
    with rasterio.open(
        source,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_bounds(*assets.BBOX, width, height),
    ) as dst:
        dst.write(np.ones((1, height, width), "uint8"))
    profile = {**cog_profiles.get("deflate"), "blockxsize": 256, "blockysize": 256}
    cog_translate(str(source), str(path), profile, quiet=True)
    source.unlink()
    with rasterio.open(path) as src:
        assert src.overviews(1)
    _declare(directory, [path.name])
    assert not _findings(tmp_path, "PTL-DAT-011")
