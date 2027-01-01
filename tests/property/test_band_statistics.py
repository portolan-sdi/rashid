"""Computed statistics never look like placeholders, and start values always do (PTL-DAT-028)."""

from __future__ import annotations

import statistics as stats
import sys
from pathlib import Path, PurePosixPath
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node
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
