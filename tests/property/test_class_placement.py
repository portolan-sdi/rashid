"""PTL-CLS-003 judges a class list in its place; PTL-CLS-005 alone reports one elsewhere."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Finding
from rashid_core.catalog import CatalogGraph
from rashid_core.rules.classification import BandPlacementRule, NodataClassRule
from tests.conftest import CatalogBuilder, default_asset

pytestmark = pytest.mark.integration

_CLASSES = "classification:classes"
_NODATA = st.sampled_from([None, 0, 1, 2, 255, 1.0, 0.5, "nan"])
_CLASS_LISTS = st.lists(
    st.fixed_dictionaries(
        {"value": st.integers(0, 2), "name": st.just("a"), "title": st.just("A")},
        optional={"nodata": st.booleans()},
    ),
    min_size=1,
    max_size=3,
)


@st.composite
def _holders(draw: st.DrawFn) -> dict[str, Any]:
    """An asset or a band with an optional class list and an optional nodata."""
    nodata = draw(_NODATA)
    holder: dict[str, Any] = {} if nodata is None else {"nodata": nodata}
    if draw(st.booleans()):
        holder[_CLASSES] = draw(_CLASS_LISTS)
    return holder


@st.composite
def _rasters(draw: st.DrawFn) -> dict[str, Any]:
    """A COG with classes and nodata anywhere: on the asset, and in either bands array."""
    asset = {**default_asset(), **draw(_holders())}
    asset.update(href="./a.tif", type="image/tiff; application=geotiff; profile=cloud-optimized")
    asset["roles"] = draw(st.sampled_from([["data"], ["source"]]))
    for field in draw(st.sets(st.sampled_from(["bands", "raster:bands"]))):
        asset[field] = draw(st.lists(_holders(), min_size=1, max_size=2))
    return asset


def _findings(asset: dict[str, Any], on_object: dict[str, Any]) -> tuple[list[Finding], set[str]]:
    """The nodata findings, and the pointer of each list that placement reports."""
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"data": asset}, **on_object)
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    (node,) = graph.iter("collection")
    placement = {str(f.json_pointer) for f in BandPlacementRule().check(node, graph)}
    return list(NodataClassRule().check(node, graph)), placement


@given(_rasters(), st.just({}) | _holders())
def test_no_list_gets_both_a_placement_and_a_nodata_finding(
    asset: dict[str, Any], on_object: dict[str, Any]
) -> None:
    nodata, misplaced = _findings(asset, on_object)
    for finding in nodata:
        pointer = str(finding.json_pointer)
        assert not any(pointer.startswith(f"{place}/") for place in misplaced)


@given(_CLASS_LISTS, _NODATA, st.sampled_from(["asset", "band", "inherited"]))
def test_a_list_in_place_is_judged_by_the_nodata_beside_it(
    classes: list[dict[str, Any]], nodata: float | str | None, place: str
) -> None:
    """A finding appears for each class whose flag and value disagree, and for no other."""
    beside: dict[str, Any] = {} if nodata is None else {"nodata": nodata}
    asset = default_asset()
    if place == "asset":
        asset.update({_CLASSES: classes, **beside})
    elif place == "band":
        asset["bands"] = [{_CLASSES: classes, **beside}, {}]
    else:
        asset.update(bands=[{_CLASSES: classes}, {}], **beside)
    found, misplaced = _findings(asset, {})
    wrong = [c for c in classes if c.get("nodata", False) != (c["value"] == nodata)]
    assert misplaced == set()
    assert len(found) == len(wrong)
    assert all("formats.md#classified-rasters" in str(f.fix_hint) for f in found)
    # A band whose nodata no class can have must keep it.
    fixed = nodata in ("nan", 0.5)
    assert all(("Expected shape" in str(f.fix_hint)) is not fixed for f in found)
