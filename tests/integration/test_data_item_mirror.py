"""Data pass over an item mirror: it must reproduce the items, and the storage rules bind.

A diverging mirror earns PTL-DAT-016 (PORTO-FMT-042); storage rules bind it (PORTO-FMT-043).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")
pytest.importorskip("rio_cogeo")

import pyarrow as pa

from rashid_core import validate
from rashid_core.catalog import CatalogGraph
from rashid_core.data import validate_data
from rashid_core.ids import DAT_MIRROR, DAT_ORDERING, DAT_ROWGROUP_STATS, DAT_TABULAR
from rashid_core.model import Severity
from tests.conftest import (
    CatalogBuilder,
    mutate_json,
    write_organizing_catalog_layout,
)
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration

_PARQUET_TYPE = "application/vnd.apache.parquet"
_COG_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"
_ITEM_IDS = ["scene-a", "scene-b"]
_MIRROR_KEY = "items-parquet"
# Each item's footprint and instant, mirrored row for row. The points are the
# two ends of the bbox diagonal, so the rows stay spatially ordered.
_ITEM_FIELDS = {
    "scene-a": ((4.0, 50.0), "2024-01-01T00:00:00Z"),
    "scene-b": ((6.0, 52.0), "2024-06-01T12:30:00Z"),
}
_FILLER_DATETIME = "2024-03-01T00:00:00Z"


def _cog_asset(href: str) -> dict[str, Any]:
    return {"href": href, "type": _COG_TYPE, "roles": ["data"]}


def _item_fields(item_id: str) -> dict[str, Any]:
    """The geometry, bbox, and datetime the mirror has to reproduce."""
    (x, y), stamp = _ITEM_FIELDS[item_id]
    return {
        "geometry": {"type": "Point", "coordinates": [x, y]},
        "bbox": [x, y, x, y],
        "properties": {"datetime": stamp},
    }


def _rows_for(ids: list[str], *, ordered: bool = True) -> dict[str, Any]:
    """Mirror columns that agree with every id that names a real item.

    An id with no item takes the ordering source's values, which lets storage tests scatter rows.
    """
    source = assets.ordered_points(max(len(ids), 2)) if ordered else assets.interleaved_points()
    points = []
    datetimes = []
    for index, item_id in enumerate(ids):
        point, stamp = _ITEM_FIELDS.get(item_id, (source[index], _FILLER_DATETIME))
        points.append(point)
        datetimes.append(stamp)
    return {
        "points": points,
        "datetimes": datetimes,
        "bboxes": [(x, y, x, y) for x, y in points],
    }


def _mirror_asset() -> dict[str, Any]:
    return {
        "href": "./items.parquet",
        "type": _PARQUET_TYPE,
        "roles": ["collection-mirror"],
        "title": "STAC items as GeoParquet",
    }


def _patch_checksum(node_json: Path, asset_path: Path, key: str = "data") -> None:
    payload = asset_path.read_bytes()
    mutate_json(
        node_json,
        lambda d: d["assets"][key].update(
            {"file:size": len(payload), "file:checksum": assets.multihash(payload)}
        ),
    )


def _build(root: Path, mirror_ids: list[str] | None) -> Path:
    """A raster scene collection with a mirror over ``mirror_ids``."""
    cat = CatalogBuilder(root)
    col = cat.collection("scenes", assets={_MIRROR_KEY: _mirror_asset()})
    for item_id in _ITEM_IDS:
        col.item(item_id, assets={"data": _cog_asset(f"./{item_id}.tif")}, **_item_fields(item_id))
    cat.write()

    scenes = root / "scenes"
    rows = _rows_for(mirror_ids) if mirror_ids else {}
    assets.write_item_mirror(scenes / "items.parquet", mirror_ids, **rows)
    for item_id in _ITEM_IDS:
        assets.write_cog(scenes / item_id / f"{item_id}.tif", size=256)
        _patch_checksum(scenes / item_id / f"{item_id}.json", scenes / item_id / f"{item_id}.tif")
    _patch_checksum(scenes / "collection.json", scenes / "items.parquet", _MIRROR_KEY)
    return root


@pytest.fixture(scope="module")
def matching(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _build(tmp_path_factory.mktemp("mirror") / "catalog", list(_ITEM_IDS))


@pytest.fixture
def catalog_root(matching: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "catalog"
    shutil.copytree(matching, dst)
    return dst


def _mirror_findings(root: Path) -> list:
    return [f for f in validate_data(CatalogGraph.load(root)) if f.rule_id == DAT_MIRROR]


def _rewrite_mirror(root: Path, ids: list[str] | None, **kwargs: Any) -> None:
    """Rewrite the mirror, agreeing with the items except where told otherwise."""
    path = root / "scenes" / "items.parquet"
    if ids is not None:
        for field, value in _rows_for(ids, ordered=kwargs.get("ordered", True)).items():
            kwargs.setdefault(field, value)
    assets.write_item_mirror(path, ids, **kwargs)
    _patch_checksum(root / "scenes" / "collection.json", path, _MIRROR_KEY)


def test_matching_mirror_is_clean(catalog_root: Path) -> None:
    """Two rows: no ordering check can run, and the one finding says so."""
    findings = validate_data(CatalogGraph.load(catalog_root))
    assert [(f.rule_id, f.severity) for f in findings] == [(DAT_ORDERING, Severity.INFO)], [
        f"{f.rule_id} {f.message}" for f in findings
    ]


def test_matching_mirror_in_fresh_interpreter(catalog_root: Path, tmp_path: Path) -> None:
    """Windows needs the runtime tzdata dependency to decode mirror timestamps.

    Hides the system database on Windows; on Linux, PYTHONTZPATH=/nonexistent does the same.
    """
    env = os.environ.copy()
    if sys.platform == "win32":
        env["PYTHONTZPATH"] = str(tmp_path / "no-timezone-database")
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from rashid_core.catalog import CatalogGraph\n"
        "from rashid_core.data import validate_data\n"
        "findings = validate_data(CatalogGraph.load(Path(sys.argv[1])))\n"
        # The two-row mirror has too few rows for the row check (PORTO-FMT-052):
        # the one INFO saying so is the expected clean outcome.
        "findings = [f for f in findings if 'too few rows to judge' not in f.message]\n"
        "assert findings == [], [(f.rule_id, f.message) for f in findings]\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(catalog_root)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_unordered_mirror_is_flagged(catalog_root: Path) -> None:
    """PORTO-FMT-043: an item index is queried by extent like any other table.

    Sixteen interleaved rows in eight row groups; PTL-DAT-016's row-count finding is ignored here.
    """
    scattered = [f"scene-{n}" for n in range(16)]
    _rewrite_mirror(catalog_root, scattered, ordered=False, row_group_size=2)
    ids = {f.rule_id for f in validate_data(CatalogGraph.load(catalog_root))}
    assert DAT_ORDERING in ids


def test_mirror_without_row_group_statistics_is_flagged(catalog_root: Path) -> None:
    """The other half of PORTO-FMT-043: readers prune a mirror from metadata."""
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), covering=False)
    ids = {f.rule_id for f in validate_data(CatalogGraph.load(catalog_root))}
    assert DAT_ROWGROUP_STATS in ids


def test_mirror_is_not_held_to_the_tabular_shoulds(catalog_root: Path) -> None:
    """Those bind plain-Parquet assets with the 'data' role; a mirror has neither."""
    ids = {f.rule_id for f in validate_data(CatalogGraph.load(catalog_root))}
    assert DAT_TABULAR not in ids


def test_mirror_missing_an_item_is_flagged(catalog_root: Path) -> None:
    _rewrite_mirror(catalog_root, ["scene-a"])
    findings = _mirror_findings(catalog_root)
    assert all(f.severity is Severity.ERROR for f in findings)
    assert all(f.path == "scenes/collection.json" for f in findings)
    messages = [f.message for f in findings]
    assert any("1 item(s) absent" in m and "scene-b" in m for m in messages)
    assert any("holds 1 row(s) for 2 item(s)" in m for m in messages)


def test_mirror_row_without_an_item_is_flagged(catalog_root: Path) -> None:
    _rewrite_mirror(catalog_root, [*_ITEM_IDS, "scene-c"])
    messages = [f.message for f in _mirror_findings(catalog_root)]
    assert any("1 mirror row(s) with no item" in m and "scene-c" in m for m in messages)


@pytest.mark.parametrize("lost", [False, True])
def test_rows_are_not_counted_against_a_partial_crawl(catalog_root: Path, lost: bool) -> None:
    graph = CatalogGraph.load(catalog_root)
    item = PurePosixPath("scenes/scene-b/scene-b.json")
    del graph.nodes[item]
    graph.unread = frozenset({item} if lost else ())
    assert (DAT_MIRROR in {f.rule_id for f in validate_data(graph)}) is not lost


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (["scene-b"], "1 item(s) absent from the mirror"),
        (["scene-a", "scene-a", "scene-b"], "holds 2 row(s) for 1 item(s)"),
        (["scene-a", "", "scene-b"], "holds 2 row(s) for 1 item(s)"),
        (["scene-a", "scene-b", "scene-b"], "holds 2 row(s) for 1 item(s)"),
    ],
)
def test_a_known_item_is_compared_in_a_partial_crawl(
    catalog_root: Path, rows: list[str], message: str
) -> None:
    _rewrite_mirror(catalog_root, rows)
    graph = CatalogGraph.load(catalog_root)
    item = PurePosixPath("scenes/scene-b/scene-b.json")
    del graph.nodes[item]
    graph.unread = frozenset({item})
    assert any(message in f.message for f in validate_data(graph) if f.rule_id == DAT_MIRROR)


def test_duplicate_rows_for_one_item_are_flagged(catalog_root: Path) -> None:
    """The id sets still match, so only the row count catches this."""
    _rewrite_mirror(catalog_root, ["scene-a", *_ITEM_IDS])
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "holds 3 row(s) for 2 item(s)" in findings[0].message
    assert "one row per item" in findings[0].message


def test_mirror_geometry_drift_is_flagged(catalog_root: Path) -> None:
    """One row's footprint moves; its id, bbox, and datetime stay put."""
    moved = [_ITEM_FIELDS["scene-a"][0], (5.5, 51.5)]
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), points=moved)
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "geometry disagrees with the item it names for 1 item(s)" in findings[0].message
    assert "scene-b" in findings[0].message


def test_geometry_drift_below_the_tolerance_is_clean(catalog_root: Path) -> None:
    """A coordinate written to six decimals rounds by less than the tolerance."""
    (x, y) = _ITEM_FIELDS["scene-b"][0]
    nudged = [_ITEM_FIELDS["scene-a"][0], (x + 4e-7, y - 4e-7)]
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), points=nudged)
    assert _mirror_findings(catalog_root) == []


def test_mirror_datetime_drift_is_flagged(catalog_root: Path) -> None:
    stamps = [_ITEM_FIELDS["scene-a"][1], "2024-06-02T12:30:00Z"]
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), datetimes=stamps)
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "datetime disagrees with the item it names for 1 item(s)" in findings[0].message
    assert "scene-b" in findings[0].message


def test_datetime_written_in_another_offset_is_clean(catalog_root: Path) -> None:
    """Same instant, different offset: the comparison normalizes to UTC."""
    stamps = [_ITEM_FIELDS["scene-a"][1], "2024-06-01T14:30:00+02:00"]
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), datetimes=stamps)
    assert _mirror_findings(catalog_root) == []


def test_mirror_without_a_datetime_column_is_flagged(catalog_root: Path) -> None:
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), datetimes=None)
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "no 'datetime' column" in findings[0].message


def test_mirror_bbox_drift_is_flagged(catalog_root: Path) -> None:
    """The covering box moves while the geometry it covers does not."""
    (ax, ay), (bx, by) = (_ITEM_FIELDS[item_id][0] for item_id in _ITEM_IDS)
    drifted = [(ax, ay, ax, ay), (bx - 0.5, by - 0.5, bx, by)]
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), bboxes=drifted)
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "bbox disagrees with the item it names for 1 item(s)" in findings[0].message
    assert "scene-b" in findings[0].message


def test_mirror_without_an_id_column_is_flagged(catalog_root: Path) -> None:
    _rewrite_mirror(catalog_root, None)
    findings = _mirror_findings(catalog_root)
    assert len(findings) == 1
    assert "no 'id' column" in findings[0].message


def _nested_layout(catalog: CatalogBuilder, stamp: str) -> Path:
    """The catalog-under-collection tree, with a mirror over its one item.

    The item sits two levels under its collection, at builder defaults that the mirror reproduces.
    """
    root = write_organizing_catalog_layout(catalog)
    mutate_json(
        root / "roads" / "collection.json",
        lambda d: d["assets"].__setitem__(_MIRROR_KEY, _mirror_asset()),
    )
    path = root / "roads" / "items.parquet"
    assets.write_item_mirror(
        path,
        ["roads-2024"],
        points=[(5.0, 51.0)],
        datetimes=[stamp],
        bboxes=[(4.0, 50.0, 6.0, 52.0)],
    )
    _patch_checksum(root / "roads" / "collection.json", path, _MIRROR_KEY)
    return root


def test_items_under_an_organizing_catalog_are_compared(catalog: CatalogBuilder) -> None:
    """A mirror over nested items is verified, not skipped for want of children."""
    root = _nested_layout(catalog, "2024-01-01T00:00:00Z")
    assert _mirror_findings(root) == []


def test_drift_under_an_organizing_catalog_is_flagged(catalog: CatalogBuilder) -> None:
    """The same tree with one field moved: the check has something to say."""
    root = _nested_layout(catalog, "2024-05-05T00:00:00Z")
    findings = _mirror_findings(root)
    assert len(findings) == 1
    assert "datetime disagrees with the item it names" in findings[0].message
    assert "roads-2024" in findings[0].message


def test_itemless_collection_is_left_to_the_metadata_pass(tmp_path: Path) -> None:
    """A mirror over zero items is a structural defect, so PTL-COL-005 owns it.

    The data pass stands down; PTL-COL-005 reports it from metadata, so it works without ``data``.
    """
    root = _build(tmp_path / "catalog", list(_ITEM_IDS))
    for item_id in _ITEM_IDS:
        shutil.rmtree(root / "scenes" / item_id)
    mutate_json(
        root / "scenes" / "collection.json",
        lambda d: d.__setitem__("links", [link for link in d["links"] if link["rel"] != "item"]),
    )
    assert _mirror_findings(root) == []
    structural = [f for f in validate(root).findings if f.rule_id == "PTL-COL-005"]
    assert len(structural) == 1
    assert "publishes no items" in structural[0].message


# --- the stac-geoparquet column layout (PTL-MIR-004) ------------------------


def _layout_findings(root: Path) -> list[Any]:
    return [f for f in validate_data(CatalogGraph.load(root)) if f.rule_id == "PTL-MIR-004"]


def test_a_mirror_with_flat_asset_columns_is_flagged(catalog_root: Path) -> None:
    """Its rows agree with the items, so PTL-DAT-016 has nothing to say."""
    hrefs = pa.array(["./a.tif", "./b.tif"])
    _rewrite_mirror(
        catalog_root, list(_ITEM_IDS), layout={"assets": None, "B02_href": hrefs, "links": None}
    )
    assert _mirror_findings(catalog_root) == []
    (finding,) = _layout_findings(catalog_root)
    assert finding.severity is Severity.WARNING
    assert finding.path == "scenes/collection.json"
    assert finding.json_pointer == f"/assets/{_MIRROR_KEY}"
    assert "no 'links' column; it has no 'assets' column" in finding.message


def test_a_mirror_with_nested_fields_as_json_text_is_flagged(catalog_root: Path) -> None:
    text = pa.array(["{}", "{}"])
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), layout={"assets": text, "links": text})
    (finding,) = _layout_findings(catalog_root)
    assert "'links' has type string" in finding.message
    assert "'assets' has type string" in finding.message


def test_a_mirror_without_a_bbox_struct_is_flagged(catalog_root: Path) -> None:
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), covering=False)
    (finding,) = _layout_findings(catalog_root)
    assert finding.message.endswith("column layout: it has no 'bbox' column")


def test_the_layout_is_checked_without_items(catalog_root: Path) -> None:
    """PTL-DAT-016 needs the items to compare rows; the layout does not."""
    _rewrite_mirror(catalog_root, list(_ITEM_IDS), layout={"links": None})
    graph = CatalogGraph.load(catalog_root)
    for path in [path for path, node in graph.nodes.items() if node.kind == "item"]:
        del graph.nodes[path]
    rules = {f.rule_id for f in validate_data(graph)}
    assert "PTL-MIR-004" in rules
    assert DAT_MIRROR not in rules


@pytest.mark.parametrize(("roles", "count"), [(["collection-mirror"], 1), (["data"], 0)])
def test_only_a_mirror_needs_the_layout(catalog_root: Path, roles: list[str], count: int) -> None:
    """Ordinary GeoParquet has no item columns, and a mirror is found by role or filename."""
    scenes = catalog_root / "scenes"
    assets.write_geoparquet(scenes / "roads.parquet")
    mutate_json(
        scenes / "collection.json",
        lambda d: d["assets"].update(
            roads={"href": "./roads.parquet", "type": _PARQUET_TYPE, "roles": roles}
        ),
    )
    assert len(_layout_findings(catalog_root)) == count


def test_an_unreadable_mirror_has_no_layout_finding(catalog_root: Path) -> None:
    """PTL-DAT-003 reports that the file is not Parquet."""
    (catalog_root / "scenes" / "items.parquet").write_bytes(b"not parquet")
    assert _layout_findings(catalog_root) == []
