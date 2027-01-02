"""A Zarr asset's ``proj:shape`` is the [Y, X] shape of a data array at some level."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core._store import StoreError
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import zarr
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import LocalOnlyReader
from rashid_core.data.zarr import check_zarr
from rashid_core.ids import ZAR_AXIS_ORDER, ZAR_SHAPE, ZAR_STORE_VERSION
from rashid_core.model import Severity
from tests.conftest import mutate_json
from tests.property.data_live import Spec, write_catalog

_SIDE = st.integers(1, 9000)
_SHAPES = st.lists(st.tuples(_SIDE, _SIDE), min_size=1, max_size=4, unique=True)
_GROUP = {"zarr_format": 3, "node_type": "group", "attributes": {}}
_ORDERS = st.permutations(["time", "y", "x"])


def _array(shape: tuple[int, int], dimensions: list[str] | None) -> dict[str, Any]:
    lengths = {"time": 3, "y": shape[0], "x": shape[1]}
    order = dimensions or ["time", "y", "x"]
    array: dict[str, Any] = {"zarr_format": 3, "node_type": "array", "data_type": "float32"}
    array["shape"] = [lengths.get(name, 3) for name in order]
    if dimensions is not None:
        array["dimension_names"] = dimensions
    return array


def _defects(
    arrays: dict[str, dict[str, Any]],
    asset: dict[str, Any] | None = None,
    collection: dict[str, Any] | None = None,
    *,
    consolidated: bool | dict[str, Any] = True,
    documents: bool = True,
) -> list[DataDefect]:
    """The defects of a store with these arrays, one level for each array's group."""
    layout = [{"asset": level} for level in sorted({path.split("/")[0] for path in arrays})]
    root: dict[str, Any] = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"multiscales": {"layout": layout}},
    }
    groups = {path.split("/")[0]: _GROUP for path in arrays}
    if isinstance(consolidated, dict):
        root["consolidated_metadata"] = consolidated
    elif consolidated:
        root["consolidated_metadata"] = {"metadata": {**groups, **arrays}}
    with tempfile.TemporaryDirectory() as tmp:
        catalog = write_catalog(Path(tmp) / "catalog", [Spec("zarr", "a")])
        document = catalog / "zarr-a" / "collection.json"
        store = document.parent / "data.zarr"
        (store / "zarr.json").write_text(json.dumps(root), encoding="utf-8")
        for path, member in {**groups, **arrays}.items() if documents else ():
            (store / path).mkdir(exist_ok=True)
            (store / path / "zarr.json").write_text(json.dumps(member), encoding="utf-8")
        mutate_json(
            document,
            lambda d: (d["assets"]["data"].update(asset or {}), d.update(collection or {})),
        )
        graph = CatalogGraph.load(catalog)
        (node,) = graph.iter("collection")
        return check_zarr(
            node, key="data", asset=node.data["assets"]["data"], reader=LocalOnlyReader(graph)
        )


def _check(*args: Any, **kwargs: Any) -> list[tuple[Severity, str]]:
    """The ``proj:shape`` findings alone."""
    found = _defects(*args, **kwargs)
    return [(d.severity, d.message) for d in found if d.rule_id == ZAR_SHAPE]


@given(shapes=_SHAPES, dimensions=_ORDERS, data=st.data())
def test_the_shape_of_any_level_is_accepted(
    shapes: list[tuple[int, int]], dimensions: list[str], data: st.DataObject
) -> None:
    arrays = {f"{i}/temp": _array(shape, dimensions) for i, shape in enumerate(shapes)}
    declared = list(data.draw(st.sampled_from(shapes)))
    assert _check(arrays, {"proj:shape": declared}) == []
    assert _check(arrays, collection={"proj:shape": declared}) == []


@given(shapes=_SHAPES, dimensions=_ORDERS, declared=st.tuples(_SIDE, _SIDE))
@example(shapes=[(400, 300)], dimensions=["time", "y", "x"], declared=(300, 400))
def test_only_a_shape_that_no_level_has_gets_a_warning(
    shapes: list[tuple[int, int]], dimensions: list[str], declared: tuple[int, int]
) -> None:
    arrays = {f"{i}/temp": _array(shape, dimensions) for i, shape in enumerate(shapes)}
    found = _check(arrays, {"proj:shape": list(declared)})
    assert [severity for severity, _ in found] == ([] if declared in shapes else [Severity.WARNING])
    for _, message in found:
        assert str(list(declared)) in message


def test_the_asset_overrides_the_collection() -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    right, wrong = {"proj:shape": [400, 300]}, {"proj:shape": [9, 9]}
    assert _check(arrays, right, wrong) == []
    assert len(_check(arrays, wrong, right)) == 1


@pytest.mark.parametrize("declared", [[], [400], [400, 300, 3], ["400", "300"], None, "400x300"])
def test_a_malformed_shape_belongs_to_the_schema(declared: object) -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    assert _check(arrays, {"proj:shape": declared}) == []


@pytest.mark.parametrize("path", ["0/wind", "1/temp"])
def test_an_array_with_unknown_axes_leaves_the_shape_unjudged(path: str) -> None:
    arrays = {
        "0/temp": _array((400, 300), ["time", "y", "x"]),
        path: _array((200, 150), ["time", "row", "cell"]),
    }
    assert _check(arrays, {"proj:shape": [9, 9]}) == []


def test_a_store_that_does_not_list_its_arrays_is_unjudged() -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    assert _check(arrays, {"proj:shape": [9, 9]}, consolidated=False, documents=False) == []


@pytest.mark.parametrize(("declared", "count"), [([200, 150], 0), ([400, 2], 1)])
def test_every_data_array_of_a_level_counts_and_no_coordinate_does(
    declared: list[int], count: int
) -> None:
    arrays = {
        "0/temp": _array((400, 300), ["time", "y", "x"]),
        "0/wind": _array((200, 150), ["time", "y", "x"]),
        "0/lat": _array((400, 2), ["y", "x"]),
    }
    assert len(_check(arrays, {"proj:shape": declared})) == count


@pytest.mark.parametrize("listing", [{}, {"metadata": {}}, {"metadata": {"0": _GROUP}}])
def test_an_empty_listing_lists_nothing(listing: dict[str, Any]) -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    asset = {"proj:shape": [9, 9], "bands": [{"name": "temp"}, {"name": "wind"}]}
    assert _check(arrays, asset, consolidated=listing) == []


_OLD = _array((400, 300), ["time", "y", "x"])
_NEW = _array((200, 150), ["time", "y", "x"])


@pytest.mark.parametrize(
    "arrays",
    [{"0/temp": _OLD, "0/wind": _NEW}, {"0/temp": _NEW}],
    ids=["an array that the listing lacks", "a shape that the listing has wrong"],
)
def test_a_stale_listing_is_not_evidence(arrays: dict[str, dict[str, Any]]) -> None:
    stale = {"metadata": {"0": _GROUP, "0/temp": _OLD}}
    for declared in ([200, 150], [9, 9]):
        assert _check(arrays, {"proj:shape": declared}, consolidated=stale) == []


@pytest.mark.parametrize("node", ["0", "0/temp"])
def test_a_listing_with_old_axes_is_not_evidence(node: str) -> None:
    """The lengths are right, but the documents give the two axes in the other order."""
    temp = {**_array((400, 300), ["time", "y", "x"]), "dimension_names": ["time", "a", "b"]}
    group = {**_GROUP, "attributes": {"spatial:dimensions": ["a", "b"]}}
    old = {"0": group, "0/temp": temp}
    old[node] = (
        {**group, "attributes": {"spatial:dimensions": ["b", "a"]}}
        if node == "0"
        else {**temp, "dimension_names": ["time", "b", "a"]}
    )
    with mock.patch.dict(_GROUP, group):
        found = _check({"0/temp": temp}, {"proj:shape": [9, 9]}, consolidated={"metadata": old})
        assert found == []
        current = {"metadata": {"0": group, "0/temp": temp}}
        assert len(_check({"0/temp": temp}, {"proj:shape": [9, 9]}, consolidated=current)) == 1


@pytest.mark.parametrize("arrays", [["0/temp"], ["0/temp", "0/wind"]])
def test_an_unlisted_array_in_a_subgroup_counts_without_a_layout(
    monkeypatch: pytest.MonkeyPatch, arrays: list[str]
) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    listing = {"metadata": {"0": _GROUP, "0/temp": _OLD}}
    found = _check(dict.fromkeys(arrays, _OLD), {"proj:shape": [9, 9]}, consolidated=listing)
    assert len(found) == (arrays == ["0/temp"])


@pytest.mark.parametrize(
    "name", ["../other.json#", "0/../../other", "0/wind?x=1", "..\\other", "%2e%2e/other"]
)
def test_a_listed_name_cannot_lead_out_of_the_store(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    read: list[str] = []
    for method in ("stream", "locate"):
        real = getattr(LocalOnlyReader, method)

        def record(self: LocalOnlyReader, node: Node, href: str, real: Any = real) -> Any:
            read.append(href)
            return real(self, node, href)

        monkeypatch.setattr(LocalOnlyReader, method, record)
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    outside = {name: _OLD, f"{name}/group": _GROUP}
    listing = {"metadata": {**outside, "0": _GROUP, "0/temp": _OLD}}
    assert _check({"0/temp": _OLD}, {"proj:shape": [9, 9]}, consolidated=listing) == []
    assert read
    assert not any(part in href for href in read for part in ("..", "%", "?", "#"))


def test_an_ancestor_with_old_axes_is_not_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """``spatial:dimensions`` reaches an array from every group above it."""
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    temp = {**_array((400, 300), ["time", "y", "x"]), "dimension_names": ["time", "a", "b"]}
    old, new = (
        {**_GROUP, "attributes": {"spatial:dimensions": axes}} for axes in (["a", "b"], ["b", "a"])
    )
    nodes = {"0/inner": _GROUP, "0/inner/temp": temp}
    listing = {"metadata": {"0": old, **nodes}}
    for group, count in ((old, 1), (new, 0)):
        found = _check({"0": group, **nodes}, {"proj:shape": [300, 400]}, consolidated=listing)
        assert len(found) == count


def test_a_group_that_lists_another_array_is_not_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """The group's own listing can be newer than the one in the root, also on a host."""
    monkeypatch.setattr(zarr._Store, "holds_unlisted", lambda _self, _path: False)
    old = {"metadata": {"0": _GROUP, "0/temp": _OLD}}
    newer = {**_GROUP, "consolidated_metadata": {"metadata": {"temp": _OLD, "wind": _OLD}}}
    for group, count in ((_GROUP, 1), (newer, 0)):
        arrays = {"0": group, "0/temp": _OLD}
        assert len(_check(arrays, {"proj:shape": [9, 9]}, consolidated=old)) == count


def test_a_group_that_cannot_be_read_leaves_the_shape_unjudged() -> None:
    listing = {"metadata": {"0/temp": _OLD}}
    arrays = {"0": [], "0/temp": _OLD}
    assert _check(arrays, {"proj:shape": [9, 9]}, consolidated=listing) == []


def test_an_array_that_a_group_reveals_later_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """The axes of an array can need a group that the root does not list."""
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    temp = {**_OLD, "dimension_names": ["time", "a", "b"]}
    group = {
        **_GROUP,
        "attributes": {"spatial:dimensions": ["a", "b"]},
        "consolidated_metadata": {"metadata": {"temp": temp, "wind": _NEW}},
    }
    arrays = {"0": group, "0/temp": temp, "0/wind": _NEW}
    listing = {"metadata": {"0/temp": temp}}
    assert _check(arrays, {"proj:shape": [200, 150]}, consolidated=listing) == []


def test_a_listed_group_that_is_now_an_array_counts() -> None:
    listing = {"metadata": {"0": _GROUP, "0/temp": _OLD, "0/wind": _GROUP}}
    for wind, count in ((_NEW, 0), (_GROUP, 1)):
        arrays = {"0/temp": _OLD, "0/wind": wind}
        assert len(_check(arrays, {"proj:shape": [200, 150]}, consolidated=listing)) == count


def test_a_long_path_keeps_no_group_over_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each group path of a long name takes as much memory as the name."""
    stores: list[zarr._Store] = []
    real = zarr._Store.__init__

    def record(self: zarr._Store, *args: Any) -> None:
        stores.append(self)
        real(self, *args)

    monkeypatch.setattr(zarr._Store, "__init__", record)
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    arrays = {f"{i}/{'a/' * 1900}temp": _OLD for i in range(20)}
    assert _check(arrays, {"proj:shape": [9, 9]}, documents=False) == []
    (store,) = stores
    assert len(store._cache) < 2 * len(arrays) + 2 * zarr._MAX_DOCUMENTS


@pytest.mark.parametrize(
    ("answer", "count"),
    [(StoreError("", 404), 1), (StoreError("", 503), 0), (StoreError(""), 0), (b"[]", 0)],
)
def test_a_declared_array_whose_read_fails_leaves_the_shape_unjudged(
    monkeypatch: pytest.MonkeyPatch, answer: StoreError | bytes, count: int
) -> None:
    """An array of the same name in a group does not stand for it."""
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    real = LocalOnlyReader.stream

    def stream(self: LocalOnlyReader, node: Node, href: str) -> Iterator[bytes] | None:
        if href.endswith("data.zarr/wind/zarr.json"):
            if isinstance(answer, bytes):
                return iter([answer])
            raise answer
        return real(self, node, href)

    monkeypatch.setattr(LocalOnlyReader, "stream", stream)
    asset = {"proj:shape": [9, 9], "bands": [{"name": "wind"}]}
    assert len(_check({"other/wind": _OLD, "temp": _OLD}, asset)) == count


def test_an_unlisted_group_that_is_now_an_array_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    own = {**_OLD, "attributes": {"spatial:dimensions": ["y", "x"]}}
    members = {"outer/inner": _GROUP, "outer/inner/temp": own, "temp": _OLD}
    listing = {"metadata": members}
    for outer, count in ((_GROUP, 1), (_NEW, 0)):
        arrays = {"outer": outer, **members}
        found = _check(arrays, {"proj:shape": [200, 150]}, consolidated=listing)
        assert len(found) == count


def test_an_encoded_name_is_found_on_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [{"asset": "0"}])
    asset = {"proj:shape": [9, 9], "bands": [{"name": "temp%231"}]}
    for extra, count in (({}, 1), ({"0/wind": _OLD}, 0)):
        arrays = {"0/temp#1": _OLD, **extra}
        assert len(_check(arrays, asset, consolidated=False)) == count


def test_an_unlisted_array_beside_an_unlisted_group_is_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a layout, the group above a listed group is known only after its own read."""
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    inner = {**_GROUP, "attributes": {"spatial:dimensions": ["y", "x"]}}
    members = {"outer/inner": inner, "outer/inner/temp": _OLD}
    own = {"outer": _GROUP, **members}
    for extra, count in (({}, 1), ({"outer/wind": _OLD}, 0)):
        found = _check({**own, **extra}, {"proj:shape": [9, 9]}, consolidated={"metadata": members})
        assert len(found) == count


def test_a_deep_path_is_not_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    """All the prefixes of one long path can take more memory than the document itself."""
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    expanded: list[str] = []
    real = zarr._ancestors

    def record(path: str) -> Iterator[str]:
        for ancestor in real(path):
            expanded.append(ancestor)
            yield ancestor

    monkeypatch.setattr(zarr, "_ancestors", record)
    for attributes in ({}, {"spatial:dimensions": ["y", "x"]}):
        listing = {"metadata": {"a/" * 3000 + "temp": {**_OLD, "attributes": attributes}}}
        found = _check({}, {"proj:shape": [9, 9]}, consolidated=listing, documents=False)
        assert found == []
    assert len(expanded) < 1000


def test_the_outermost_group_of_a_deep_store_gives_the_axes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [])
    outer = {**_GROUP, "attributes": {"spatial:dimensions": ["a", "b"]}}
    temp = {**_OLD, "dimension_names": ["b", "a", "time"]}
    listing = {"metadata": {"g": outer, "g/" * 12 + "temp": temp}}
    found = _defects({}, consolidated=listing, documents=False)
    assert ZAR_AXIS_ORDER in {d.rule_id for d in found}


def test_an_own_document_that_nests_too_deeply_keeps_the_other_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arrays = {"0/temp": _array((400, 300), ["x", "y", "time"])}
    before = _defects(arrays)
    real = zarr._read_capped

    def nested(stream: Iterator[bytes]) -> bytes:
        raw = real(stream)
        if b"consolidated" in raw:
            return raw
        raise RecursionError

    monkeypatch.setattr(zarr, "_read_capped", nested)
    assert _defects(arrays, {"proj:shape": [9, 9]}) == before


def test_a_layout_can_name_the_current_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    arrays = {"0/temp": _array((400, 300), ["x", "y", "time"])}
    found = []
    for name in ("0", "./0"):
        monkeypatch.setattr(zarr, "_layout", lambda _root, name=name: [{"asset": name}])
        defects = _defects(arrays, {"bands": [{"name": "temp"}]}, consolidated=False)
        found.append([d.rule_id for d in defects])
    assert ZAR_AXIS_ORDER in found[0]
    assert found[0] == found[1]


@pytest.mark.parametrize("level", ["outer/0", "./0"])
def test_a_group_above_the_level_is_read_before_the_warning(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [{"asset": level}])
    own = {**_GROUP, "attributes": {"spatial:dimensions": ["y", "x"]}}
    arrays = {"outer": _GROUP, "outer/0": own, "0": own, "outer/0/temp": _OLD, "0/temp": _OLD}
    for shape, count in (([400, 300], 0), ([9, 9], 1)):
        asset = {"proj:shape": shape, "bands": [{"name": "temp"}]}
        assert len(_check(arrays, asset, consolidated=False)) == count


@pytest.mark.parametrize(
    ("dimensions", "shape"),
    [
        (["latitude", "y", "x"], [3, 400, 300]),
        (["y", "lat", "lon"], [3, 400, 300]),
        (["y", "x", "lon"], [400, 5, 300]),
    ],
)
def test_two_names_for_one_axis_leave_the_shape_unjudged(
    dimensions: list[str], shape: list[int]
) -> None:
    temp = {**_OLD, "dimension_names": dimensions, "shape": shape}
    declared = {"proj:shape": [400, 300]}
    assert _check({"0/temp": temp}, declared) == []
    stated = {**temp, "attributes": {"spatial:dimensions": dimensions[:2]}}
    assert len(_check({"0/temp": stated}, declared)) == 1


@pytest.mark.parametrize("name", ["level%231", "level%3F1"])
def test_a_layout_can_name_an_encoded_delimiter(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(zarr, "_layout", lambda _root: [{"asset": name}])
    real = LocalOnlyReader.stream
    documents = {f"/{name}/zarr.json": _GROUP, f"/{name}/temp/zarr.json": _OLD}

    def stream(self: LocalOnlyReader, node: Node, href: str) -> Iterator[bytes] | None:
        for end, document in documents.items():
            if href.endswith(end):
                return iter([json.dumps(document).encode()])
        return real(self, node, href)

    monkeypatch.setattr(LocalOnlyReader, "stream", stream)
    asset = {"proj:shape": [9, 9], "bands": [{"name": "temp"}]}
    assert len(_check({}, asset, consolidated=False)) == 1


def test_an_axis_name_that_repeats_leaves_the_shape_unjudged() -> None:
    temp = {**_OLD, "dimension_names": ["y", "y", "x"]}
    for attributes in ({}, {"spatial:dimensions": ["y", "x"]}):
        arrays = {"0/temp": {**temp, "attributes": attributes}}
        assert _check(arrays, {"proj:shape": [400, 300]}) == []


@pytest.mark.parametrize(
    ("asset", "collection", "pointer"),
    [
        ({"proj:shape": [9, 9]}, {}, None),
        ({}, {"proj:shape": [9, 9]}, "/proj:shape"),
        ({}, {"properties": {"proj:shape": [9, 9]}}, "/properties/proj:shape"),
    ],
)
def test_the_finding_points_at_the_declared_shape(
    asset: dict[str, Any], collection: dict[str, Any], pointer: str | None
) -> None:
    (found,) = [d for d in _defects({"0/temp": _OLD}, asset, collection) if d.rule_id == ZAR_SHAPE]
    assert (found.json_pointer, found.field) == (pointer, "proj:shape")


@pytest.mark.parametrize("odd", ["wind", "0/wind"])
def test_a_listed_member_that_is_no_object_leaves_the_shape_unjudged(odd: str) -> None:
    listing = {"metadata": {"0": _GROUP, "0/temp": _OLD, odd: None}}
    assert _check({"0/temp": _OLD}, {"proj:shape": [9, 9]}, consolidated=listing) == []


def test_an_own_listing_with_a_member_that_is_no_object_is_not_evidence() -> None:
    newer = {**_GROUP, "consolidated_metadata": {"metadata": {"temp": _OLD, "wind": None}}}
    listing = {"metadata": {"0": _GROUP, "0/temp": _OLD}}
    arrays = {"0": newer, "0/temp": _OLD}
    assert _check(arrays, {"proj:shape": [9, 9]}, consolidated=listing) == []


def test_an_own_document_without_a_usable_shape_is_not_evidence() -> None:
    listed = {**_OLD, "shape": [3, 1, 300]}
    listing = {"metadata": {"0": _GROUP, "0/temp": listed}}
    for shape, count in (([3, 1, 300], 1), ([3, True, 300], 0)):
        arrays = {"0/temp": {**_OLD, "shape": shape}}
        assert len(_check(arrays, {"proj:shape": [9, 9]}, consolidated=listing)) == count


@pytest.mark.parametrize("method", ["locate", "stream"])
def test_a_reader_that_fails_keeps_the_other_findings(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    arrays = {"0/temp": _array((400, 300), ["x", "y", "time"])}
    asset = {"proj:shape": [9, 9]}
    before = [d for d in _defects(arrays, asset) if d.rule_id != ZAR_SHAPE]
    real = getattr(LocalOnlyReader, method)

    def refuse(self: LocalOnlyReader, node: Node, href: str) -> Any:
        if href.endswith("/0/temp/zarr.json" if method == "stream" else "/0/zarr.json"):
            raise OSError("name too long")
        return real(self, node, href)

    monkeypatch.setattr(LocalOnlyReader, method, refuse)
    assert _defects(arrays, asset) == before


def test_a_listing_over_the_limit_is_not_searched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zarr, "_MAX_DOCUMENTS", 2)
    search = mock.Mock(return_value=False)
    monkeypatch.setattr(zarr._Store, "holds_unlisted", search)
    assert _check({"0/temp": _OLD}, {"proj:shape": [9, 9]}) == []
    assert search.call_count == 0


def test_a_declared_array_that_cannot_be_read_leaves_the_shape_unjudged() -> None:
    asset = {"proj:shape": [9, 9], "bands": [{"name": "temp"}, {"name": "wind"}]}
    assert _check({"0/temp": _OLD}, asset) == []


@pytest.mark.parametrize("shape", [None, "200x150", [3, 200, "150"], ["200"], [3, -1, 150]])
@pytest.mark.parametrize("named", [True, False])
def test_an_array_without_a_usable_shape_leaves_the_shape_unjudged(
    shape: object, named: bool
) -> None:
    wind = {**_array((200, 150), ["time", "row", "cell"] if named else None), "shape": shape}
    assert _check({"0/temp": _OLD, "0/wind": wind}, {"proj:shape": [200, 150]}) == []


def test_a_level_without_a_data_array_leaves_the_shape_unjudged() -> None:
    arrays = {"0/temp": _OLD, "1/lat": _array((200, 150), ["y", "x"])}
    assert _check(arrays, {"proj:shape": [9, 9], "bands": []}) == []


def test_a_listing_over_the_document_limit_is_unjudged(monkeypatch: pytest.MonkeyPatch) -> None:
    arrays = {f"{i}/temp": _array((400 + i, 300), ["time", "y", "x"]) for i in range(4)}
    for limit, count in ((9, 1), (8, 0), (2, 0)):
        monkeypatch.setattr(zarr, "_MAX_DOCUMENTS", limit)
        for consolidated in (True, False):
            found = _check(arrays, {"proj:shape": [9, 9]}, consolidated=consolidated)
            assert len(found) == count
            if consolidated:  # the listing gave every other check what it needs
                rules = {d.rule_id for d in _defects(arrays, {"proj:shape": [9, 9]})}
                assert ZAR_STORE_VERSION not in rules
            shape = [400, 300]  # the first level, which a partial read can see
            assert _check(arrays, {"proj:shape": shape}, consolidated=consolidated) == []


@pytest.mark.parametrize(("names", "count"), [(["temp"], 1), (["temp", "wind"], 0)])
def test_without_a_listing_every_declared_array_must_be_read(names: list[str], count: int) -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    asset = {"proj:shape": [9, 9], "bands": [{"name": name} for name in names]}
    assert len(_check(arrays, asset, consolidated=False)) == count


@pytest.mark.parametrize("declared", [[0, 300], [-1, 300], [10**400, 300], [300.0, 400.0]])
def test_an_impossible_shape_gets_a_warning(declared: list[int]) -> None:
    arrays = {"0/temp": _array((400, 300), ["time", "y", "x"])}
    assert len(_check(arrays, {"proj:shape": declared})) == 1
