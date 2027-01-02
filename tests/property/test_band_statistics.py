"""Statistics computed from pixels are accepted, and values no band can have are reported."""

from __future__ import annotations

import statistics as stats
import sys
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pytest
import rasterio
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.raster import check_raster
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_COG_STATS
from rashid_core.model import Severity
from rashid_core.rules.statistics import PlaceholderStatisticsRule

_MAX = sys.float_info.max
_pixels = st.lists(st.floats(-3.5e38, 3.5e38), max_size=20)


def _computed(pixels: list[float]) -> dict[str, Any]:
    """The running minimum and maximum of a naive exporter."""
    low, high = _MAX, -_MAX
    for pixel in pixels:
        low, high = min(low, pixel), max(high, pixel)
    mean = stats.fmean(pixels) if pixels else 0
    return {"minimum": low, "maximum": high, "mean": mean, "stddev": 0}


@given(bands=st.lists(_pixels, min_size=1, max_size=5))
def test_only_a_band_without_pixels_is_reported(bands: list[list[float]]) -> None:
    path = Path("item.json")
    asset = {"bands": [{"statistics": _computed(pixels)} for pixels in bands]}
    data = {"assets": {"data": asset}}
    node = Node(path=PurePosixPath(path), abs_path=path, kind="item", id="item", data=data)
    graph = CatalogGraph(path, nodes={node.path: node})
    found = [f.json_pointer for f in PlaceholderStatisticsRule().check(node, graph)]
    empty = [index for index, pixels in enumerate(bands) if not pixels]
    assert found == [f"/assets/data/bands/{index}/statistics" for index in empty]


# --- the statistics embedded in a COG (PTL-DAT-009) ---------------------------


def _embedded(*bands: dict[str, str]) -> list[DataDefect]:
    """The PTL-DAT-009 findings of a raster whose bands embed these statistics."""
    shape = {"width": 4, "height": 4, "count": len(bands), "dtype": "uint8"}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.tif"
        with rasterio.open(path, "w", driver="GTiff", **shape) as dst:
            for index, band in enumerate(bands, 1):
                dst.update_tags(index, **{f"STATISTICS_{key}": text for key, text in band.items()})
        located = Locator(is_remote=False, source=str(path))
        with AssetFiles(located) as files:
            found = check_raster("a", {}, located, files)
    return [defect for defect in found if defect.rule_id == DAT_COG_STATS]


def _facts(pixels: Any, working: type = np.float64) -> dict[str, float]:
    """What a writer that adds the pixels one by one, in ``working`` precision, computes."""
    mean = np.cumsum(pixels.astype(working))[-1] / working(pixels.size)
    spread = np.sqrt(np.mean(np.square(pixels.astype(np.float64) - float(mean))))
    values = (pixels.min(), pixels.max(), mean, spread)
    return dict(zip(("MINIMUM", "MAXIMUM", "MEAN", "STDDEV"), map(float, values), strict=True))


def _tags(facts: dict[str, float]) -> dict[str, str]:
    return {key: repr(value) for key, value in facts.items()}


def _arrays() -> st.SearchStrategy[Any]:
    whole = st.sampled_from(["uint8", "int16", "uint16", "int32", "uint32"]).flatmap(
        lambda name: st.tuples(
            st.just(name), st.lists(st.integers(*_limits(name)), min_size=1, max_size=300)
        )
    )
    real = st.tuples(
        st.sampled_from(["float32", "float64"]),
        st.lists(st.floats(-(2.0**100), 2.0**100, width=32), min_size=1, max_size=300),
    )
    return (whole | real).map(lambda drawn: np.array(drawn[1], dtype=drawn[0]))


def _limits(name: str) -> tuple[int, int]:
    info = np.iinfo(name)
    return int(info.min), int(info.max)


@given(pixels=_arrays(), working=st.sampled_from([np.float32, np.float64]))
@example(pixels=np.full(300, 0.1, "float32"), working=np.float32)  # the mean is below the minimum
@example(pixels=np.zeros(1, "uint8"), working=np.float64)
def test_the_statistics_of_any_pixels_are_accepted(pixels: Any, working: type) -> None:
    assert _embedded(_tags(_facts(pixels, working))) == []


def _break(facts: dict[str, float], how: str, by: float) -> dict[str, float]:
    low, high = facts["MINIMUM"], facts["MAXIMUM"]
    beyond = by * max(abs(low), abs(high), 1.0)
    return (
        facts
        | {
            "swapped": {"MINIMUM": high + beyond, "MAXIMUM": low},
            "negative-stddev": {"STDDEV": -by},
            "mean-above": {"MEAN": high + beyond},
            "mean-below": {"MEAN": low - beyond},
            "infinite-mean": {"MEAN": float("inf")},
        }[how]
    )


_FAULTS = ["swapped", "negative-stddev", "mean-above", "mean-below", "infinite-mean"]


@given(
    pixels=_arrays(),
    how=st.sampled_from(_FAULTS),
    by=st.floats(0.01, 10),
    place=st.integers(0, 2),
)
@example(pixels=np.arange(250, dtype="uint8"), how="swapped", by=1, place=0)
@example(pixels=np.arange(250, dtype="uint8"), how="negative-stddev", by=5, place=0)
@example(pixels=np.arange(11, dtype="uint8"), how="mean-above", by=9, place=0)
def test_statistics_that_no_pixels_have_are_reported_on_their_band(
    pixels: Any, how: str, by: float, place: int
) -> None:
    bands = [_tags(_facts(pixels))] * 3
    bands[place] = _tags(_break(_facts(pixels), how, by))
    (defect,) = _embedded(*bands)
    assert defect.severity is Severity.ERROR
    assert f"band(s) [{place + 1}] embed impossible statistics" in defect.message


@pytest.mark.parametrize("key", ["MINIMUM", "MAXIMUM", "MEAN", "STDDEV"])
def test_text_beside_a_fault_hides_it_only_where_it_is_needed(key: str) -> None:
    tags = {"MINIMUM": "0", "MAXIMUM": "10", "MEAN": "20", "STDDEV": "-1"} | {key: "n/a"}
    assert len(_embedded(tags)) == 1


@pytest.mark.parametrize(
    ("mean", "count"),
    [
        ("0.12", 0),
        ("0.1", 0),
        ("1.2e-1", 0),
        ("0.13", 1),
        ("0.120", 1),
        ("1e999999", 1),
        (f"1e-{9**30}", 1),
    ],
)
def test_a_mean_is_as_precise_as_it_is_written(mean: str, count: int) -> None:
    """Every pixel is 0.123, which a writer can give with fewer digits."""
    tags = {"MINIMUM": "0.123", "MAXIMUM": "0.123", "MEAN": mean, "STDDEV": "0"}
    assert len(_embedded(tags)) == count


def test_an_infinite_pixel_gives_true_statistics_without_a_number() -> None:
    assert _embedded({"MINIMUM": "0", "MAXIMUM": "inf", "MEAN": "nan", "STDDEV": "nan"}) == []
