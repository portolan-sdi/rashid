"""A COG that ends before its last block is not valid, in every block layout that GDAL writes."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import rasterio
from hypothesis import example, given
from hypothesis import strategies as st
from rasterio.errors import RasterioIOError
from rasterio.transform import from_bounds
from rasterio.windows import Window

from rashid_core import _store
from rashid_core.data._results import DataDefect
from rashid_core.data.formats import raster
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.raster import check_raster
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_COG
from rashid_core.model import Severity
from tests._https import HttpsServer, Route

_TILED: dict[str, Any] = {
    "driver": "GTiff",
    "tiled": True,
    "blockxsize": 128,
    "blockysize": 128,
    "compress": "none",
}
#: Creation options for each layout; ``_write`` reads the lowercase flags.
_LAYOUTS: dict[str, dict[str, Any]] = {
    "deflate": {},
    "uncompressed": {"compress": "none"},
    "bigtiff": {"BIGTIFF": "YES"},
    "planar": {"INTERLEAVE": "BAND", "count": 3},
    "tile-interleaved": {"INTERLEAVE": "TILE", "count": 3},
    "sparse": {"SPARSE_OK": "TRUE", "nodata": 0, "holes": True},
    "planar-sparse-last-band": {
        "INTERLEAVE": "BAND",
        "count": 3,
        "SPARSE_OK": "TRUE",
        "nodata": 0,
        "empty_band": True,
    },
    "tile-half-sparse-last-band": {
        "INTERLEAVE": "TILE",
        "count": 3,
        "SPARSE_OK": "TRUE",
        "nodata": 0,
        "half_band": True,
    },
    "tile-sparse-last-band": {
        "INTERLEAVE": "TILE",
        "count": 3,
        "SPARSE_OK": "TRUE",
        "nodata": 0,
        "empty_band": True,
    },
    "mask": {"mask": True, "count": 3},
    "jpeg-mask": {"mask": True, "count": 3, "compress": "jpeg"},
    "no-ghost-area": _TILED,
    "no-ghost-area-planar": {**_TILED, "count": 3, "interleave": "band"},
    "strips": {"driver": "GTiff", "compress": "none"},
}


def _write(path: Path, layout: str, size: int) -> None:
    options = {"driver": "COG", "count": 1, "compress": "deflate", **_LAYOUTS[layout]}
    mask, holes = options.pop("mask", False), options.pop("holes", False)
    empty_band = options.pop("empty_band", False)
    half_band = options.pop("half_band", False)
    if options["driver"] == "COG":
        options["blocksize"] = 128
    pixels = np.random.default_rng(0).integers(1, 200, (options["count"], size, size), "uint8")
    if holes:
        pixels[:, size // 2 :, :] = 0
    if half_band:
        pixels[-1, size // 2 :, :] = 0
    if empty_band:
        pixels[-1] = 0
    with (
        rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True),
        rasterio.open(
            path,
            "w",
            height=size,
            width=size,
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(0, 0, 2, 2, size, size),
            **options,
        ) as out,
    ):
        out.write(pixels)
        if mask:
            out.write_mask(np.full((size, size), 255, dtype="uint8"))


def _truncation(path: Path, *, size: int | None = None) -> list[DataDefect]:
    """The PTL-DAT-004 findings about the length of the file, not about its layout."""
    located = Locator(is_remote=False, source=str(path), size=size)
    with AssetFiles(located) as files:
        found = check_raster("data", {}, located, files)
    return [d for d in found if d.rule_id == DAT_COG and "cut short" in d.message]


def _first_openable(data: bytes) -> int:
    """Past the first IFD, which GDAL must read whole to open the file at all."""
    return min(700, len(data) // 2)


@given(
    layout=st.sampled_from(sorted(_LAYOUTS)),
    size=st.integers(100, 400),
    cut=st.floats(0, 1),
)
@example(layout="deflate", size=300, cut=0.0)
@example(layout="deflate", size=300, cut=1.0)
@example(layout="planar", size=300, cut=1.0)
@example(layout="sparse", size=300, cut=1.0)
@example(layout="mask", size=300, cut=1.0)
@example(layout="planar-sparse-last-band", size=300, cut=1.0)
@example(layout="tile-sparse-last-band", size=300, cut=1.0)
@example(layout="tile-half-sparse-last-band", size=300, cut=1.0)
def test_only_a_file_cut_before_its_last_block_ends_is_cut_short(
    layout: str, size: int, cut: float
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        _write(path, layout, size)
        assert _truncation(path) == []
        data = path.read_bytes()
        # A mask block and the ghost area's trailers can follow the last image block.
        tail = 200 if "mask" in layout else 5
        first = _first_openable(data)
        path.write_bytes(data[: round(first + cut * (len(data) - tail - first))])
        (defect,) = _truncation(path)
    assert defect.severity is Severity.ERROR


def _write_in_order(path: Path, order: list[int]) -> int:
    """Write nine blocks in this order; the byte where the last one ends."""
    block = np.ones((128, 128), dtype="uint8")
    options: dict[str, Any] = {**_TILED, "count": 1, "dtype": "uint8", "SPARSE_OK": "TRUE"}
    for index, tile in enumerate(order):
        row, column = divmod(tile, 3)
        window = Window(column * 128, row * 128, 128, 128)
        how: dict[str, Any] = {"height": 384, "width": 384, **options} if not index else {}
        with rasterio.open(path, "r+" if index else "w", **how) as out:
            out.write(block, 1, window=window)
    with rasterio.open(path) as src:
        return max(
            int(src.get_tag_item(f"BLOCK_OFFSET_{i % 3}_{i // 3}", "TIFF", bidx=1)) + 128 * 128
            for i in range(9)
        )


@given(st.permutations(list(range(9))))
def test_a_file_with_blocks_in_any_order_is_checked_to_its_end(order: list[int]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        last = _write_in_order(path, order)
        assert _truncation(path) == []
        # The file's own index can follow the blocks, so the size alone stands in for the cut.
        size = path.stat().st_size
        assert last <= size
        assert len(_truncation(path, size=last - 1)) == 1
        assert _truncation(path, size=last) == []
        remote = Locator(is_remote=True, source="https://data.example.com/a.tif", size=last - 1)
        with (
            mock.patch.object(Locator, "gdal_path", return_value=str(path)),
            AssetFiles(remote) as files,
        ):
            found = check_raster("data", {}, remote, files)
        assert len([d for d in found if "cut short" in d.message]) == 1


@pytest.mark.parametrize("beyond", [0, 1])
def test_a_remote_index_is_read_up_to_the_limit_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, beyond: int
) -> None:
    path = tmp_path / "a.tif"
    options: dict[str, Any] = {**_TILED, "count": 1, "dtype": "uint8", "SPARSE_OK": "TRUE"}
    with rasterio.open(path, "w", height=128, width=1280, **options) as out:
        out.write(np.ones((128, 128), dtype="uint8"), 1, window=Window(0, 0, 128, 128))
    monkeypatch.setattr(raster, "_REMOTE_INDEX_ENTRIES", 10 - beyond)
    monkeypatch.setattr(Locator, "gdal_path", lambda _self: str(path))
    entries = raster._block_ends
    read: list[int | None] = []

    def record(src: Any) -> Iterator[int | None]:
        for end in entries(src):
            read.append(end)
            yield end

    monkeypatch.setattr(raster, "_block_ends", record)
    located = Locator(is_remote=True, source="https://data.example.com/a.tif", size=1)
    with AssetFiles(located) as files:
        found = check_raster("data", {}, located, files)
    assert len([d for d in found if "cut short" in d.message]) == (beyond == 0)
    assert len(read) == 10 - beyond


def test_an_empty_index_with_huge_blocks_gives_information(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read that tells a sparse file from a cut one needs a whole block in memory."""
    path = tmp_path / "a.tif"
    with rasterio.open(
        path, "w", height=128, width=128, **_TILED, count=1, dtype="uint8", SPARSE_OK="TRUE"
    ):
        pass
    located = Locator(is_remote=False, source=str(path))
    for limit, count in ((128 * 128, 0), (128 * 128 - 1, 1)):
        monkeypatch.setattr(raster, "_MAX_BLOCK_BYTES", limit)
        with AssetFiles(located) as files:
            found = [
                d for d in check_raster("data", {}, located, files) if "too large" in d.message
            ]
        assert [d.severity for d in found] == [Severity.INFO] * count


def test_a_wholly_sparse_file_is_complete(tmp_path: Path) -> None:
    """It names no block at all, as a file whose block index is cut off also seems to."""
    path = tmp_path / "a.tif"
    options: dict[str, Any] = {"driver": "COG", "count": 1, "dtype": "uint8", "nodata": 0}
    with rasterio.open(path, "w", height=300, width=300, SPARSE_OK="TRUE", **options) as out:
        out.write(np.zeros((1, 300, 300), dtype="uint8"))
    assert _truncation(path) == []


@pytest.mark.parametrize("missing", [0, 1])
def test_a_size_the_reader_knows_is_used(tmp_path: Path, missing: int) -> None:
    path = tmp_path / "a.tif"
    _write(path, "strips", 300)
    assert len(_truncation(path, size=path.stat().st_size - missing)) == missing


@pytest.mark.parametrize("missing", [0, 1])
def test_the_length_that_a_head_states_is_not_used(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    https_server: HttpsServer,
    missing: int,
) -> None:
    """A server can compress the answer to a HEAD, and state the compressed length."""
    path = tmp_path / "a.tif"
    _write(path, "strips", 300)
    data = path.read_bytes()
    compressed = Route(body=data[:100], headers={"Content-Encoding": "gzip"})
    https_server.routes["HEAD /a.tif"] = compressed
    https_server.routes["/a.tif"] = Route(body=data[: len(data) - missing])
    monkeypatch.setattr(Locator, "gdal_path", lambda _self: str(path))
    located = Locator(is_remote=True, source=https_server.url("a.tif"))
    with AssetFiles(located) as files:
        found = check_raster("data", {}, located, files)
    assert len([d for d in found if "cut short" in d.message]) == missing


def test_a_server_that_ignores_ranges_does_not_send_the_whole_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, https_server: HttpsServer
) -> None:
    path = tmp_path / "a.tif"
    _write(path, "strips", 300)
    monkeypatch.setattr(Locator, "gdal_path", lambda _self: str(path))
    monkeypatch.setattr(_store, "get", lambda _url: pytest.fail("read the whole file"))
    # obstore cannot request the second path, so urllib does.
    for name in ("a.tif", "b//a.tif"):
        https_server.routes[f"/{name}"] = Route(body=path.read_bytes(), honor_range=False)
        located = Locator(is_remote=True, source=https_server.url(name))
        with AssetFiles(located) as files:
            found = check_raster("data", {}, located, files)
        severities = [d.severity for d in found if "in place of a range" in d.message]
        assert severities == [Severity.INFO]


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (204, {}),
        (206, {}),
        (206, {"Content-Range": "bytes 0-0/9"}),
        (206, {"Content-Range": "bytes 5-8/9"}),
        (206, {"Content-Range": "bytes 5-5/5"}),
        (206, {"Content-Range": "bytes 5-5/x"}),
        (203, {"Content-Range": "bytes 5-5/9"}),
    ],
)
def test_an_answer_for_another_range_proves_nothing(
    https_server: HttpsServer, status: int, headers: dict[str, str]
) -> None:
    """obstore refuses such an answer itself; it cannot request this path, so urllib does."""
    https_server.routes["/b//a.tif"] = Route(status=status, body=b"x", headers=headers)
    with pytest.raises(_store.StoreError, match="in place of"):
        _store.get_range(https_server.url("b//a.tif"), 5, 6, or_whole=False)


def test_an_index_that_cannot_be_read_gives_information(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.tif"
    _write_in_order(path, list(range(9)))
    monkeypatch.setattr(raster, "_block_ends", mock.Mock(side_effect=RasterioIOError("no index")))
    located = Locator(is_remote=False, source=str(path))
    with AssetFiles(located) as files:
        (found,) = [d for d in check_raster("data", {}, located, files) if "no index" in d.message]
    assert (found.rule_id, found.severity) == (DAT_COG, Severity.INFO)


@pytest.mark.parametrize("failing", ["_block_ends", "_block_count"])
@pytest.mark.parametrize("query", ["?sig=secret", "?sig=abc/secret"])
def test_a_block_error_does_not_show_the_signature_of_the_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str, query: str
) -> None:
    """GDAL names only the last part of the URL in these errors."""
    path = tmp_path / "a.tif"
    _write_in_order(path, list(range(9)))
    located = Locator(is_remote=True, source=f"https://data.example.com/a.tif{query}")
    error = RasterioIOError(f"{located.source.rpartition('/')[2]}, band 1: IReadBlock failed")
    monkeypatch.setattr(raster, failing, mock.Mock(side_effect=error))
    with (
        mock.patch.object(Locator, "gdal_path", return_value=str(path)),
        AssetFiles(located) as files,
    ):
        found = [d.message for d in check_raster("data", {}, located, files)]
    assert any("IReadBlock" in message for message in found)
    assert not any("secret" in message for message in found)


def test_a_failed_request_does_not_show_the_signature_of_the_url(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    _write_in_order(path, list(range(9)))
    url = "https://data.example.com/a.tif?sig=secret"
    located = Locator(is_remote=True, source=url)
    with (
        mock.patch.object(Locator, "gdal_path", return_value=str(path)),
        mock.patch.object(_store, "get_range", side_effect=_store.StoreError(f"GET {url}: 405")),
        AssetFiles(located) as files,
    ):
        found = [d.message for d in check_raster("data", {}, located, files)]
    assert any("405" in message for message in found)
    assert not any("secret" in message for message in found)


def test_an_empty_answer_for_the_right_range_proves_nothing(https_server: HttpsServer) -> None:
    route = Route(status=206, headers={"Content-Range": "bytes 5-5/9"})
    https_server.routes["/b//a.tif"] = route
    with pytest.raises(_store.StoreError, match="in place of"):
        _store.get_range(https_server.url("b//a.tif"), 5, 6, or_whole=False)


@given(st.permutations(list(range(9))))
def test_the_sample_of_a_large_remote_index_is_read_in_any_order(order: list[int]) -> None:
    """Without a stated block order, the last block of the grid can come before another one."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        last = _write_in_order(path, order)
        remote = Locator(is_remote=True, source="https://data.example.com/a.tif", size=last - 1)
        with (
            mock.patch.object(Locator, "gdal_path", return_value=str(path)),
            mock.patch.object(raster, "_REMOTE_INDEX_ENTRIES", 8),
            AssetFiles(remote) as files,
        ):
            found = check_raster("data", {}, remote, files)
    # The sample leaves out the first block of the grid.
    assert len([d for d in found if "cut short" in d.message]) == (order[-1] != 0)


def test_a_remote_file_whose_last_block_is_refused_is_an_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "a.tif"
    _write(path, "deflate", 300)

    def refuse(url: str, _start: int, _end: int, **_options: bool) -> bytes:
        raise _store.StoreError(f"GET {url} returned 405", 405)

    monkeypatch.setattr(_store, "get_range", refuse)
    monkeypatch.setattr(Locator, "gdal_path", lambda _self: str(path))
    located = Locator(is_remote=True, source="https://data.example.com/a.tif")
    with AssetFiles(located) as files:
        found = [d for d in check_raster("data", {}, located, files) if d.rule_id == DAT_COG]
    assert [(d.severity, "returned 405" in d.message) for d in found] == [(Severity.INFO, True)]
