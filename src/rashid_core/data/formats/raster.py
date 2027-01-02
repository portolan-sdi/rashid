"""COG structure, band statistics, and raster spatial metadata."""

from __future__ import annotations

import contextlib
import itertools
import math
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import rasterio
from pyproj import CRS
from rasterio.enums import ColorInterp, MaskFlags
from rasterio.errors import RasterioError
from rasterio.windows import Window
from rio_cogeo.cogeo import cog_validate

from rashid_core import _store, _trace
from rashid_core._media import is_overview_asset
from rashid_core._stac import (
    SENTINEL_MAGNITUDE,
    asset_class_lists,
    band_count,
    is_integer,
    roles_of,
)
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import ALONE, AssetFiles, ForeignOverviewsError, error_text
from rashid_core.data.formats.spatial import Geo
from rashid_core.data.reader import Locator
from rashid_core.data.storage import LFS_POINTER, TIFF_SIGNATURES, read_head
from rashid_core.ids import (
    DAT_CLASS_COLORS,
    DAT_COG,
    DAT_COG_STATS,
    DAT_OVERVIEW_FORMAT,
    DAT_OVERVIEWS,
    DAT_RASTER_BASE,
    DAT_SCENE_MASK,
    DAT_TILE_SIZE,
    DAT_VALID_PERCENT,
)
from rashid_core.model import Severity, json_pointer

# geotiff-stats-headers.md — the embedded per-band statistics a COG MUST carry.
_COG_STAT_KEYS = (
    "STATISTICS_MINIMUM",
    "STATISTICS_MAXIMUM",
    "STATISTICS_MEAN",
    "STATISTICS_STDDEV",
)

# formats.md:121 — SHOULD per band, MUST when the band has a nodata value.
_VALID_PERCENT_KEY = "STATISTICS_VALID_PERCENT"

# STAC best-practice and EO roles for per-pixel masks: their zeros are values,
# not empty pixels, so such an asset is not an imagery scene.
_MASK_ROLES = {"data-mask", "date", "snow-ice", "land-water", "water-mask", "cloud", "cloud-shadow"}


# What GDAL says of a file that no allowed driver knows, and of a remote one that it could not read.
_NOT_A_TIFF = "not recognized as being in a supported file format"
_START_CHUNK = 1 << 12


def _first_bytes(located: Locator) -> bytes | None:
    """The start of the file, or None when the host did not send it."""
    try:
        with located.open_binary() as handle:
            return handle.read(len(LFS_POINTER)) or b""
    except Exception:
        return _streamed_start(located.source) if located.is_remote else None


def _streamed_start(url: str) -> bytes | None:
    """The first bytes that a host sends, for one that gives no length. A compressed answer is None."""
    try:
        read = read_head(_store.stream(url, _START_CHUNK))
    except Exception:
        return None
    return None if read.doubt else read.head


def _invalid_cog(key: str, reason: str) -> DataDefect:
    message = f"asset '{key}' raster is not a valid cloud-optimized COG: {reason}"
    return DataDefect(DAT_COG, Severity.ERROR, message, key, "type")


def check_raster(
    key: str, asset: dict[str, Any], located: Locator, files: AssetFiles
) -> list[DataDefect]:
    """A raster asset MUST be a valid COG (formats.md:91) with embedded band stats.

    ``cog_validate`` opens the path itself; the other checks share the dataset in ``files``.
    """
    defects: list[DataDefect] = []
    try:
        files.raster()  # stops at another format, which cog_validate would open
        _trace.count("raster.cog_validates")
        with rasterio.Env(**ALONE):
            is_valid, errors, _warnings = cog_validate(located.gdal_path(), quiet=True)
    except ForeignOverviewsError as exc:
        return [_invalid_cog(key, str(exc))]
    except Exception as exc:  # a reader failure is not a conformance fault
        reason = error_text(exc, files)
        if _NOT_A_TIFF in str(exc):
            start = _first_bytes(located)
            if start is not None and start.startswith(LFS_POINTER):
                reason = "the file is a Git LFS pointer; run `git lfs pull`"
            elif start is not None and not start.startswith(TIFF_SIGNATURES):
                return [_invalid_cog(key, "The file is not a GeoTIFF")]
        return [
            DataDefect(
                DAT_COG,
                Severity.INFO,
                f"asset '{key}' could not be read as a raster ({reason})",
                key,
            )
        ]
    if not is_valid or errors:
        reason = errors[0] if errors else "not a cloud-optimized GeoTIFF"
        defects.append(_invalid_cog(key, reason))
    # ALONE ignores any .aux.xml sidecar, so only what is
    # embedded in the file counts — as the spec requires.
    with rasterio.Env(**ALONE):
        defects.extend(_check_length(key, files))
        defects.extend(_check_cog_stats(key, files))
        defects.extend(_check_overviews(key, files))
        defects.extend(_check_tile_size(key, files))
        defects.extend(_check_class_placement(key, asset, files))
        defects.extend(_check_class_colors(key, asset, files))
    return defects


def _check_length(key: str, files: AssetFiles) -> list[DataDefect]:
    """A COG MUST hold every block it lists (PORTO-FMT-023); ``cog_validate`` compares no sizes.

    Reads the block index, or its end when remote. Bytes past the image, such as a mask, go unchecked.
    """
    try:
        src = files.raster()
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    try:
        partial = files.located.is_remote and _block_count(src) > _REMOTE_INDEX_ENTRIES
        entries = itertools.islice(_block_ends(src), _REMOTE_INDEX_ENTRIES if partial else None)
        end = _last_block_end(src, entries)
    except Exception as exc:
        return [
            _length_defect(
                key, Severity.INFO, f"block index could not be read ({error_text(exc, files)})"
            )
        ]
    if end is None:  # past the limit, entries remain that may still list a block
        return [] if partial else _check_empty_index(key, src, files)
    try:
        complete = files.reaches(end - 1)
    except OSError as exc:
        detail = f"last image block could not be read ({error_text(exc, files)})"
        return [_length_defect(key, Severity.INFO, detail)]
    detail = f"is cut short: the file ends before its last image block, which ends at byte {end}"
    return [] if complete else [_length_defect(key, Severity.ERROR, detail)]


# GDAL requests 2,048 entries or more at once, and a sparse raster can have millions.
_REMOTE_INDEX_ENTRIES = 4096


def _last_block_end(src: Any, entries: Iterable[int | None]) -> int | None:
    """Where the last block of the full-resolution image ends; None when no entry lists one.

    The GDAL ghost area can state the block order. Without it, every one of ``entries`` is read.
    """
    ends = (end for end in entries if end is not None)
    ghost = src.get_tag_item("GDAL_STRUCTURAL_METADATA", "TIFF") or ""
    return next(ends, None) if "BLOCK_ORDER=ROW_MAJOR" in ghost else max(ends, default=None)


def _block_count(src: Any) -> int:
    height, width = src.block_shapes[0]
    bands = 1 if src.tags(ns="IMAGE_STRUCTURE").get("INTERLEAVE") == "PIXEL" else src.count
    return int(math.ceil(src.height / height) * math.ceil(src.width / width) * bands)


def _block_ends(src: Any) -> Iterator[int | None]:
    """Where each block ends, from the last one in COG order; None for a sparse block."""
    height, width = src.block_shapes[0]
    layout = src.tags(ns="IMAGE_STRUCTURE").get("INTERLEAVE")
    bands = [1] if layout == "PIXEL" else range(src.count, 0, -1)  # one block holds all bands
    rows = range(math.ceil(src.height / height) - 1, -1, -1)
    columns = range(math.ceil(src.width / width) - 1, -1, -1)
    blocks = (
        ((band, row, column) for row in rows for column in columns for band in bands)
        if layout == "TILE"
        else ((band, row, column) for band in bands for row in rows for column in columns)
    )
    for band, row, column in blocks:
        where = f"{column}_{row}"
        offset = src.get_tag_item(f"BLOCK_OFFSET_{where}", "TIFF", bidx=band)
        size = offset and src.get_tag_item(f"BLOCK_SIZE_{where}", "TIFF", bidx=band)
        yield int(offset) + int(size) if size else None


def _block_bytes(src: Any) -> int:
    """The size of the largest decoded block, which holds all bands when they share it."""
    sizes = [
        math.prod(shape) * np.dtype(_COMPLEX_INTEGER.get(dtype, dtype)).itemsize
        for shape, dtype in zip(src.block_shapes, src.dtypes, strict=True)
    ]
    shared = src.tags(ns="IMAGE_STRUCTURE").get("INTERLEAVE") == "PIXEL"
    return sum(sizes) if shared else max(sizes)


# NumPy has no complex integers, and rasterio reads them as complex floats.
_COMPLEX_INTEGER = {"complex_int16": "complex64"}

# One raster takes at most 256 MiB beside GDAL's block cache. GDAL holds a block and a copy of it
# for the bands, of the base and of one overview, and the comparison needs the rest.
_MAX_BLOCK_BYTES = 2**28 // 5
_TOO_LARGE = "blocks too large to decode in 256 MiB of memory"


def _check_empty_index(key: str, src: Any, files: AssetFiles) -> list[DataDefect]:
    """A file that lists no block is wholly sparse, or its index is past the cut.

    GDAL fills a sparse block, and cannot read a block whose index entry it cannot load.
    """
    if _block_bytes(src) > _MAX_BLOCK_BYTES:
        detail = f"block index was not checked, because of {_TOO_LARGE}"
        return [_length_defect(key, Severity.INFO, detail)]
    try:
        src.read(1, window=Window(0, 0, 1, 1))
    except Exception as exc:
        if files.located.is_remote:  # the network can also be the cause
            return [
                _length_defect(
                    key, Severity.INFO, f"block index could not be read ({error_text(exc, files)})"
                )
            ]
        return [_length_defect(key, Severity.ERROR, "is cut short: its block index is incomplete")]
    return []


def _length_defect(key: str, severity: Severity, detail: str) -> DataDefect:
    return DataDefect(DAT_COG, severity, f"asset '{key}' {detail}", key)


_COLOR_HINT = re.compile(r"[0-9A-Fa-f]{6}\Z")


def _hinted_classes(key: str, asset: dict[str, Any]) -> Iterator[tuple[int | None, int, str, str]]:
    """(file band, class value, JSON pointer, hint) for each class with a color_hint.

    An asset-level list has band None; malformed values and hints are left to the metadata rules.
    """
    for found in asset_class_lists(json_pointer("assets", key), asset):
        band = None if found.band_index is None else found.band_index + 1
        for pointer, entry in found.entries():
            value, hint = entry.get("value"), entry.get("color_hint")
            if is_integer(value) and isinstance(hint, str) and _COLOR_HINT.match(hint):
                yield band, value, pointer, hint.upper()


def _color_table(src: Any, band: int) -> dict[int, tuple[int, ...]] | None:
    try:
        table: dict[int, tuple[int, ...]] = src.colormap(band)
    except ValueError:  # the band has no color table
        return None
    return table


def _check_class_colors(key: str, asset: dict[str, Any], files: AssetFiles) -> list[DataDefect]:
    """A class color_hint SHOULD match the band's color table entry (PORTO-FMT-054)."""
    hinted = list(_hinted_classes(key, asset))
    if not hinted:
        return []
    try:
        src = files.raster()
        tables: dict[int, dict[int, tuple[int, ...]] | None] = {}
        defects: list[DataDefect] = []
        for declared, value, pointer, hint in hinted:
            band = declared if declared is not None else 1 if src.count == 1 else None
            if band is None or band > src.count:
                continue  # placement, which _check_class_placement reports
            if band not in tables:
                tables[band] = _color_table(src, band)
            entry = (tables[band] or {}).get(value)
            if entry is None:
                continue
            actual = "{:02X}{:02X}{:02X}".format(*entry[:3])
            if actual != hint:
                defects.append(
                    DataDefect(
                        DAT_CLASS_COLORS,
                        Severity.WARNING,
                        f"asset '{key}' class value {value} has color_hint '{hint}', but band"
                        f" {band}'s embedded color table draws it as '{actual}'",
                        key,
                        json_pointer=json_pointer("color_hint", prefix=pointer),
                        expected=actual,
                        actual=hint,
                    )
                )
    except Exception as exc:
        return [
            DataDefect(
                DAT_CLASS_COLORS,
                Severity.INFO,
                f"asset '{key}' color table could not be read ({error_text(exc, files)})",
                key,
            )
        ]
    return defects


def _check_class_placement(key: str, asset: dict[str, Any], files: AssetFiles) -> list[DataDefect]:
    """A class list MUST be placed for the file's band count (PORTO-FMT-050).

    Where the metadata's band count (``PTL-CLS-005``) disagrees with the file, the file decides.
    """
    every = asset_class_lists(json_pointer("assets", key), asset)
    lists = [found for found in every if found.band_field != "raster:bands"]
    if not every:
        return []
    try:
        count = files.raster().count
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    declared = band_count(asset)
    on_asset = [found for found in lists if found.band_index is None]
    on_band = [found for found in lists if found.band_index is not None]
    # A legacy raster:bands list, too, cannot describe a band the file lacks.
    beyond = [
        found for found in every if found.band_index is not None and found.band_index >= count
    ]
    # Where the metadata agrees with the file, PTL-CLS-005 reports misplacement.
    if count > 1 and on_asset and declared <= 1:
        where, misplaced = "on the asset instead of on the band it describes in bands", on_asset
    elif count == 1 and on_band and declared > 1:
        where, misplaced = "on a band instead of on the asset", on_band
    elif beyond:
        where, misplaced = f"on band {beyond[0].band_index} in bands, which the file lacks", beyond
    else:
        return []
    return [
        DataDefect(
            DAT_CLASS_COLORS,
            Severity.ERROR,
            f"asset '{key}' file has {count} band{'s' if count > 1 else ''},"
            f" but its class list is {where}",
            key,
            json_pointer=misplaced[0].pointer,
        )
    ]


# OGC 21-026 /req/optimized_geotiff/small-sizes: square tiles, 512×512 at most (formats.md:121).
# Also the overview cutoff for untiled rasters, which have no tile size to compare against.
_MAX_TILE = 512
# Each overview level reduces the one before it by a factor in [2, 10].
_MIN_REDUCTION = 2
_MAX_REDUCTION = 10
_RGB_BANDS = 3
_RGBA_BANDS = 4


def _tile_shape(src: Any) -> tuple[int, int] | None:
    """The internal tile's (height, width), or None for a striped file.

    Reads the profile's ``tiled`` flag, since rasterio's ``is_tiled`` is pending deprecation.
    """
    if not src.profile.get("tiled", False):
        return None
    height, width = src.block_shapes[0]
    return height, width


def _check_overviews(key: str, files: AssetFiles) -> list[DataDefect]:
    """A raster larger than one internal tile MUST carry internal overviews (formats.md:133).

    An OGC 21-026 Optimized GeoTIFF SHALL; ``cog_validate`` only warns. Untiled cutoff: 512 px.
    """
    try:
        src = files.raster()
        shape = _tile_shape(src)
        tile_height, tile_width = shape if shape is not None else (_MAX_TILE, _MAX_TILE)
        tile = max(tile_height, tile_width)
        oversized = max(src.width, src.height) > tile
        factors = src.overviews(1)
        shapes = files.overview_shapes() if oversized and factors else []
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    if not oversized:
        return []
    if not factors:
        reason = f"raster exceeds its own {tile}px internal tile but carries no internal overviews"
    elif any(
        not _overview_reduction(previous, shape)
        for previous, shape in zip([(src.height, src.width), *shapes[:-1]], shapes, strict=True)
    ):
        reason = f"overview levels {_sizes(shapes)} must reduce each preceding level by 2–10"
    elif shapes[-1][1] > tile_width and shapes[-1][0] > tile_height:
        reason = (
            f"overview levels {_sizes(shapes)} stop before the coarsest level spans"
            f" one {tile}px internal tile across or down"
        )
    else:
        return []
    return [DataDefect(DAT_OVERVIEWS, Severity.ERROR, f"asset '{key}' {reason}", key)]


def _sizes(shapes: list[tuple[int, int]]) -> str:
    """Level sizes as width x height; Rasterio's factors are rounded (1025 for 2x)."""
    return ", ".join(f"{width}x{height}" for height, width in shapes)


def _overview_reduction(previous: tuple[int, int], current: tuple[int, int]) -> bool:
    """Can one scale in [2, 10] yield both dimensions, rounded down or up?

    GDAL rounds odd overview dimensions down (1001 -> 500), other writers up.
    """
    if previous == current or min(current) < 1:
        return False
    dimensions = list(zip(previous, current, strict=True))
    # after is floor or ceil of before / scale iff after - 1 < before / scale < after + 1.
    low = max(Fraction(before, after + 1) for before, after in dimensions)
    high = min(
        (Fraction(before, after - 1) for before, after in dimensions if after > 1),
        default=Fraction(_MAX_REDUCTION + 1),
    )
    return low < high and low < _MAX_REDUCTION and high > _MIN_REDUCTION


def _check_tile_size(key: str, files: AssetFiles) -> list[DataDefect]:
    """Internal tiles MUST be square and no larger than 512×512 (formats.md:121).

    Checked here because ``rio-cogeo`` enforces no bound; untiled rasters are PTL-DAT-004's.
    """
    try:
        shape = _tile_shape(files.raster())
        if shape is None:
            return []
        tile_height, tile_width = shape
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    if tile_height != tile_width:
        return [
            DataDefect(
                DAT_TILE_SIZE,
                Severity.ERROR,
                f"asset '{key}' internal tiles are {tile_width}x{tile_height}; "
                "tiles must be square",
                key,
            )
        ]
    if tile_width > _MAX_TILE:
        return [
            DataDefect(
                DAT_TILE_SIZE,
                Severity.ERROR,
                f"asset '{key}' internal tiles are {tile_width}x{tile_height}, "
                f"over the {_MAX_TILE}x{_MAX_TILE} limit",
                key,
            )
        ]
    return []


def _never_computed(tags: dict[str, str]) -> bool:
    """Do the statistics hold the start values of an exporter?"""
    bounds = []
    for key, sign in (("STATISTICS_MINIMUM", 1), ("STATISTICS_MAXIMUM", -1)):
        with contextlib.suppress(ValueError):
            bounds.append(sign * float(tags[key]))
    return any(bound >= SENTINEL_MAGNITUDE for bound in bounds)


# How far rounding in single precision can move a mean, as a part of the largest value.
_MEAN_ROUNDING = 1e-5


def _impossible(tags: dict[str, str]) -> str | None:
    """Why no pixels can have these statistics. NaN and text that is no number are left alone."""
    values: dict[str, float] = {}
    for key in _COG_STAT_KEYS:
        with contextlib.suppress(ValueError):
            values[key.removeprefix("STATISTICS_").lower()] = float(tags[key])
    low, high = values.get("minimum", -math.inf), values.get("maximum", math.inf)
    mean, stddev = values.get("mean"), values.get("stddev")
    if low > high:
        return f"its minimum {low} is above its maximum {high}"
    if stddev is not None and stddev < 0:
        return f"its standard deviation {stddev} is negative"
    largest = max((abs(side) for side in (low, high) if math.isfinite(side)), default=0)
    if mean is not None:
        slack = _MEAN_ROUNDING * largest + _half_unit(tags["STATISTICS_MEAN"])
        if mean < low - slack or mean > high + slack:
            return f"its mean {mean} is outside its range from {low} to {high}"
    return None


def _half_unit(text: str) -> float:
    """How far a number can be from its text: 0.12 can stand for 0.123."""
    if math.isinf(float(text)):
        return 0.0
    _, _, decimals = text.lower().partition("e")[0].partition(".")
    exponent = int(text.lower().partition("e")[2] or 0) - len(decimals.strip().replace("_", ""))
    return float(f"5e{exponent - 1}")


def _stat_value_defects(key: str, src: Any) -> list[DataDefect]:
    """The bands that lack a statistic, hold start values, or hold values that no pixels have."""
    missing: list[int] = []
    placeholders: list[int] = []
    impossible: dict[int, str] = {}
    for bidx in range(1, src.count + 1):
        tags = src.tags(bidx)
        if not all(stat in tags for stat in _COG_STAT_KEYS):
            missing.append(bidx)
        elif _never_computed(tags):
            placeholders.append(bidx)
        elif reason := _impossible(tags):
            impossible[bidx] = reason
    defects: list[DataDefect] = []
    if missing:
        defects.append(
            DataDefect(
                DAT_COG_STATS,
                Severity.ERROR,
                f"asset '{key}' band(s) {missing} lack embedded min/max/mean/stddev statistics",
                key,
            )
        )
    if placeholders:
        defects.append(
            DataDefect(
                DAT_COG_STATS,
                Severity.ERROR,
                f"asset '{key}' band(s) {placeholders} embed placeholder statistics: a minimum of"
                " DBL_MAX or a maximum of -DBL_MAX means that no pixel was read",
                key,
            )
        )
    if impossible:
        band, reason = next(iter(impossible.items()))
        defects.append(
            DataDefect(
                DAT_COG_STATS,
                Severity.ERROR,
                f"asset '{key}' band(s) {[*impossible]} embed impossible statistics:"
                f" for band {band}, {reason}",
                key,
            )
        )
    return defects


def _check_cog_stats(key: str, files: AssetFiles) -> list[DataDefect]:
    """Every COG band MUST embed min/max/mean/stddev and SHOULD embed valid percent (formats.md:95, formats.md:121).

    Valid percent is a MUST with nodata. Only GDAL_METADATA stats count, so read with PAM off.
    """
    try:
        src = files.raster()
        defects = _stat_value_defects(key, src)
        vp_should: list[int] = []  # valid percent absent, no nodata: SHOULD
        vp_must: list[int] = []  # valid percent absent with nodata: MUST
        for bidx in range(1, src.count + 1):
            tags = src.tags(bidx)
            if _VALID_PERCENT_KEY not in tags:
                has_nodata = src.nodatavals[bidx - 1] is not None
                (vp_must if has_nodata else vp_should).append(bidx)
    except Exception as exc:  # unreadable raster is advisory here
        return [
            DataDefect(
                DAT_COG_STATS,
                Severity.INFO,
                f"asset '{key}' band statistics could not be read ({error_text(exc, files)})",
                key,
            )
        ]
    if vp_must:
        defects.append(
            DataDefect(
                DAT_VALID_PERCENT,
                Severity.ERROR,
                f"asset '{key}' band(s) {vp_must} have a nodata value but lack the "
                "embedded valid-percent statistic",
                key,
            )
        )
    if vp_should:
        defects.append(
            DataDefect(
                DAT_VALID_PERCENT,
                Severity.WARNING,
                f"asset '{key}' band(s) {vp_should} lack the embedded valid-percent statistic",
                key,
            )
        )
    return defects


def check_base_pixels(
    key: str, files: AssetFiles, *, check_ended: Callable[[], object]
) -> list[DataDefect]:
    """A COG's full-resolution pixels MUST decode, and hold the data that its overviews show.

    Reads every block. ``check_ended`` runs before each read, and raises once the pass has ended.
    """
    try:
        src = files.raster()
        levels = len(src.overviews(1))
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    if _block_bytes(src) > _MAX_BLOCK_BYTES:
        reason = f"was not checked for lost pixels, because of {_TOO_LARGE}"
        return [DataDefect(DAT_RASTER_BASE, Severity.INFO, f"asset '{key}' {reason}", key)]
    base = [_Pixels() for _ in range(src.count)]
    for window in _pieces(src):
        try:
            for band, pixels in enumerate(base, 1):
                check_ended()
                pixels.add(src.read(band, window=window, masked=True))
        except RasterioError as exc:
            where = f"column {window.col_off}, row {window.row_off}"
            # The network can fail a remote read, so only a local one proves the fault.
            severity = Severity.INFO if files.located.is_remote else Severity.ERROR
            reason = f"has a full-resolution block at {where} that could not be decoded"
            return [
                DataDefect(
                    DAT_RASTER_BASE,
                    severity,
                    f"asset '{key}' {reason} ({error_text(exc, files)})",
                    key,
                )
            ]
    if not levels or all(pixels.varied for pixels in base):
        return []
    return _check_coarsest(key, files, src, base, check_ended)


def _pieces(src: Any) -> Iterator[Window]:
    """The blocks of band 1, each in parts of at most ``_PIECE_PIXELS``, in file order.

    NumPy makes several copies of what it compares, so a whole large block would need many times its size.
    """
    for _, block in src.block_windows(1):
        width = min(block.width, _PIECE_PIXELS)
        height = max(1, _PIECE_PIXELS // width)
        for row in range(0, block.height, height):
            for column in range(0, block.width, width):
                yield Window(
                    block.col_off + column,
                    block.row_off + row,
                    min(width, block.width - column),
                    min(height, block.height - row),
                )


def _check_coarsest(
    key: str,
    files: AssetFiles,
    src: Any,
    base: list[_Pixels],
    check_ended: Callable[[], object],
) -> list[DataDefect]:
    """Overviews are made from the base, so an empty or constant base gives only the same."""
    try:
        coarsest = files.overview(len(src.overviews(1)) - 1)
    except RasterioError as exc:
        reason = f"has a coarsest overview that could not be read ({error_text(exc, files)})"
        return [DataDefect(DAT_RASTER_BASE, Severity.INFO, f"asset '{key}' {reason}", key)]
    empty: list[int] = []
    constant: list[int] = []
    unread: dict[int, str] = {}
    with coarsest:
        exact = all(
            level.tags(ns="IMAGE_STRUCTURE").get("COMPRESSION") in _LOSSLESS
            for level in (src, coarsest)
        )
        for band, pixels in enumerate(base, 1):
            flags = src.mask_flag_enums[band - 1]
            if pixels.varied or (pixels.first is not None and MaskFlags.all_valid not in flags):
                continue
            if not exact and flags != [MaskFlags.per_dataset]:
                continue
            try:
                wraps = _can_wrap(pixels.first)
                with files.overview(0) if wraps else contextlib.nullcontext(coarsest) as overview:
                    shown = _shown(overview, band, pixels.first, check_ended)
            except RasterioError as exc:
                unread[band] = error_text(exc, files)
                continue
            if pixels.first is None and shown.first is not None:
                empty.append(band)
            elif shown.varied:
                constant.append(band)
    defects = [
        DataDefect(
            DAT_RASTER_BASE,
            Severity.ERROR,
            f"asset '{key}' band(s) {bands} hold {what} at full resolution, but an"
            f" overview holds {shown_as}",
            key,
        )
        for bands, what, shown_as in (
            (empty, "no valid pixel", "valid pixels"),
            (constant, "one constant value", "several"),
        )
        if bands
    ]
    if unread:
        reason = f"overview of band(s) {list(unread)} could not be read"
        message = f"asset '{key}' {reason} ({next(iter(unread.values()))})"
        defects.append(DataDefect(DAT_RASTER_BASE, Severity.INFO, message, key))
    return defects


def _shown(overview: Any, band: int, near: Any, check_ended: Callable[[], object]) -> _Pixels:
    """What one band of an overview shows."""
    if _block_bytes(overview) > _MAX_BLOCK_BYTES:
        raise RasterioError(_TOO_LARGE)
    shown = _Pixels(near)
    for window in _pieces(overview):
        check_ended()
        shown.add(overview.read(band, window=window, masked=True))
        if shown.varied or (near is None and shown.first is not None):
            break  # a later block that does not decode must not hide the proof
    return shown


# A lossy codec can erase a faint pixel from the base and keep it in an overview. An internal mask
# has its own lossless codec, so it is compared under any codec.
_LOSSLESS = {
    *(None, "LZW", "DEFLATE", "ZSTD", "PACKBITS", "LZMA"),
    *("CCITTRLE", "CCITTFAX3", "CCITTFAX4"),
}

# The largest block that the spec accepts, 512 by 512 pixels, is one piece.
_PIECE_PIXELS = 2**18

# How far resampling can move a constant, in units of the working float type's relative precision.
_RESAMPLING_ROUNDING = 16

# GDAL casts a resampled 2**64 to uint64, and each platform gives its own value for that. The first
# overview then holds the constant and this one value. The ones made from it can hold any value.
_UINT64_WRAPS = 2**64 - 2**17


def _can_wrap(value: Any) -> bool:
    return isinstance(value, np.uint64) and bool(value >= _UINT64_WRAPS)


@dataclass
class _Pixels:
    """What the blocks of one band show so far: no valid pixel, one value, or several.

    ``near`` is the constant that the values were resampled from, for a tolerance to rounding.
    """

    near: Any = None
    first: Any = None
    several: bool = False
    anchors: list[Any] = field(init=False)
    overflow: Any = None

    def __post_init__(self) -> None:
        if self.near is None:
            self.anchors = []
            return
        # Resampling keeps the constant, except that RMS drops the sign of each part.
        near = np.result_type(self.near, np.float64).type(self.near)
        positive = abs(near.real) + 1j * abs(near.imag) if np.iscomplexobj(near) else abs(near)
        self.anchors = [near, positive]

    @property
    def varied(self) -> bool:
        """Whether the band has several values that rounding of one constant does not explain."""
        return self.several and not self.anchors

    def add(self, block: Any) -> None:
        if self.varied:
            return
        values = np.ma.compressed(block)
        values = values[np.isfinite(values)]
        if not values.size:
            return
        if self.first is None:
            self.first = values[0]
        self.several = self.several or bool((values != self.first).any())
        self.anchors = [anchor for anchor in self.anchors if self._explains(anchor, values)]

    def _explains(self, anchor: Any, values: Any) -> bool:
        # GDAL resamples integers as floats, and 64-bit ones do not all fit.
        precision = float(np.finfo(np.result_type(values.dtype, np.float32)).eps)
        wide = np.result_type(values.dtype, np.float64).type
        explained = np.ones(values.shape, dtype=bool)
        for part in (np.real, np.imag):
            slack = _RESAMPLING_ROUNDING * precision * abs(float(part(anchor)))
            explained &= np.abs(part(wide(values)) - part(anchor)) <= slack
        if _can_wrap(self.near) and not explained.all():
            if self.overflow is None:
                self.overflow = values[~explained][0]
            explained |= values == self.overflow
        return bool(explained.all())


def check_display(
    node: Node, key: str, asset: dict[str, Any], files: AssetFiles
) -> list[DataDefect]:
    """formats.md, Raster: an overview is 8-bit RGB(A); a 3+-band item data COG masks empty pixels.

    Color interp goes unchecked: GDAL's COG driver marks RGB undefined unless PHOTOMETRIC=RGB.
    """
    roles = set(roles_of(asset))
    overview = node.kind == "collection" and is_overview_asset(asset)
    scene = node.kind == "item" and "data" in roles and not roles & _MASK_ROLES
    if not (overview or scene):
        return []
    try:
        with rasterio.Env(**ALONE):
            src = files.raster()
            count, dtypes = src.count, sorted(set(src.dtypes))
            alpha = count == _RGBA_BANDS and src.colorinterp[3] == ColorInterp.alpha
            masked = any(flags != [MaskFlags.all_valid] for flags in src.mask_flag_enums)
    except Exception:  # unreadable raster: the COG check owns reporting it
        return []
    if overview and (dtypes != ["uint8"] or not (count == _RGB_BANDS or alpha)):
        return [
            DataDefect(
                DAT_OVERVIEW_FORMAT,
                Severity.WARNING,
                f"overview asset '{key}' has {count} band(s) of {', '.join(dtypes)};"
                " an overview should be 8-bit RGB with an optional alpha band",
                key,
            )
        ]
    if scene and count >= _RGB_BANDS and not masked:
        return [
            DataDefect(
                DAT_SCENE_MASK,
                Severity.WARNING,
                f"imagery asset '{key}' declares no nodata value and has no alpha band or mask,"
                " so clients draw its empty pixels as black",
                key,
            )
        ]
    return []


def geo_from_raster(files: AssetFiles) -> Geo | None:
    # The dataset the COG checks share, read with PAM off as they read it.
    with rasterio.Env(**ALONE):
        src = files.raster()
        bounds = src.bounds
        crs = CRS.from_wkt(src.crs.to_wkt()) if src.crs else None
        return Geo(
            # Without a CRS the bounds have no unit, so they are no footprint.
            bbox=[bounds.left, bounds.bottom, bounds.right, bounds.top] if crs else None,
            epsg=crs.to_epsg() if crs else None,
            crs=crs,
            # the grid extent, which a nodata collar can hold well inside it
            tight=False,
        )
