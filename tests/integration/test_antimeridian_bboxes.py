"""PTL-DAT-005 on assets and collections whose longitudes cross or pass the antimeridian."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import rasterio
from pyproj import CRS, Transformer
from rasterio.transform import from_bounds

from rashid_core import validate
from rashid_core.catalog import Node
from rashid_core.data.formats import geoparquet, spatial
from tests.conftest import mutate_json
from tests.integration import _data_assets as assets
from tests.integration._owner_catalog import _catalog, _declare, _findings

pytestmark = pytest.mark.integration

_COG = "image/tiff; application=geotiff; profile=cloud-optimized"


def _raster(path: Path, bbox: list[float], crs: str) -> None:
    width, height = 128, 64
    with rasterio.open(
        path,
        "w",
        driver="COG",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=from_bounds(*bbox, width, height),
    ) as dst:
        dst.write(np.ones((1, height, width), "uint8"))


def _item_messages(root: Path, asset: str, media_type: str, declared: list[float]) -> list[str]:
    """PTL-DAT-005 messages for an item with one asset and a declared bbox."""
    item = {
        "type": "Feature",
        "stac_version": "1.1.0",
        "id": "a",
        "links": [],
        "bbox": declared,
        "geometry": None,
        "properties": {"datetime": "2020-01-01T00:00:00Z"},
        "assets": {"data": {"href": f"./{asset}", "roles": ["data"], "type": media_type}},
    }
    catalog = {
        "type": "Catalog",
        "stac_version": "1.1.0",
        "id": "c",
        "description": "c",
        "links": [{"rel": "item", "href": "./a.json"}],
    }
    (root / "a.json").write_text(json.dumps(item))
    (root / "catalog.json").write_text(json.dumps(catalog))
    return [f.message for f in validate(root).findings if f.rule_id == "PTL-DAT-005"]


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:4269"])
@pytest.mark.parametrize(
    ("file_box", "declared", "wrong"),
    [
        ([200, -10, 300, 10], [-160, -10, -60, 10], [20, -10, 60, 10]),
        ([170, -10, 190, 10], [170, -10, -170, 10], [160, -10, -170, 10]),
        ([0, -60, 360, 60], [-180, -60, 180, 60], [-180, -70, 180, 60]),
        ([-180, -60, 180, 60], [170, -60, -170, 60], [170, -60, -170, 70]),
    ],
)
def test_a_raster_past_180_matches_its_wrapped_bbox(
    tmp_path: Path, crs: str, file_box: list[float], declared: list[float], wrong: list[float]
) -> None:
    _raster(tmp_path / "a.tif", file_box, crs)
    assert _item_messages(tmp_path, "a.tif", _COG, declared) == []
    assert len(_item_messages(tmp_path, "a.tif", _COG, wrong)) == 1


def test_a_datum_shift_keeps_longitudes_past_180_together() -> None:
    """PROJ wraps the shifted WGS 72 longitudes past 180 and leaves the others."""
    geo = spatial.Geo(bbox=[170.0, 10.0, 190.0, 20.0], epsg=4322, crs=CRS.from_epsg(4322))
    bounds = spatial.wgs84_bounds(geo)
    assert bounds is not None
    assert bounds.outer == pytest.approx([170, 10, 190, 20], abs=0.05)
    assert bounds.inner == pytest.approx([170, 10, 190, 20], abs=0.05)


def test_a_polar_raster_matches_the_latitude_nearest_the_pole(tmp_path: Path) -> None:
    """The nearest point to the pole lies between two samples of the western edge."""
    _raster(tmp_path / "a.tif", [724_000, -1_973_000, 2_102_000, 2_137_000], "EPSG:3413")
    exact = [-24.8492, 62.8293, 116.2840, 83.3238]
    assert _item_messages(tmp_path, "a.tif", _COG, exact) == []
    assert len(_item_messages(tmp_path, "a.tif", _COG, [*exact[:3], 83.35])) == 1


def _rewrite_geo_bbox(path: Path, bbox: list[float]) -> None:
    table = pq.read_table(path)
    assert table.schema.metadata is not None
    geo = json.loads(table.schema.metadata[b"geo"])
    geo["columns"]["geometry"]["bbox"] = bbox
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)


@pytest.mark.parametrize(
    ("declared", "matches"),
    [
        ([170, -20, -170, -10], True),
        ([-170, -20, 170, -10], False),  # the edges are swapped
        ([175, -20, -170, -10], False),  # misses the western edge
        ([170, -20, 180, -10], False),  # misses the part past 180
        ([160, -20, -170, -10], False),  # claims more than the file holds
    ],
)
def test_a_geoparquet_bbox_across_the_antimeridian(
    tmp_path: Path, declared: list[float], matches: bool
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=[(170, -20), (-170, -10)])
    _rewrite_geo_bbox(path, [170, -20, -170, -10])
    found = _item_messages(tmp_path, path.name, "application/vnd.apache.parquet", declared)
    assert bool(found) is not matches, found


@pytest.mark.parametrize(
    ("declared", "matches"),
    [
        ([-175, -20, 175, -10], True),
        ([170, -20, -170, -10], True),  # data on both sides, split at the antimeridian
        ([175, -20, -175, -10], True),
        ([178, -20, -170, -10], False),  # misses the point at 175
        ([170, -20, 180, -10], False),
        ([-10, -20, 10, -10], False),
    ],
)
def test_a_geoparquet_min_max_bbox_may_hide_a_split(
    tmp_path: Path, declared: list[float], matches: bool
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=[(175, -20), (-175, -10)])
    found = _item_messages(tmp_path, path.name, "application/vnd.apache.parquet", declared)
    assert bool(found) is not matches, found


@pytest.mark.parametrize("covering", [True, False])
@pytest.mark.parametrize(("middle", "matches"), [((-178, -15), True), ((0, -15), False)])
def test_a_geoparquet_split_must_reach_every_row_group(
    tmp_path: Path, covering: bool, middle: tuple[float, float], matches: bool
) -> None:
    """The row-group statistics show data that a declared bbox around the globe misses."""
    path = tmp_path / "a.parquet"
    points = [(-175, -20), (-175, -20), middle, middle, (175, -10), (175, -10)]
    assets.write_geoparquet(path, points=points, covering=covering)
    if not covering:
        table = pq.read_table(path)
        geometry = pa.ExtensionArray.from_storage(
            assets._wkb_geometry_type(), table.column("geometry").combine_chunks()
        )
        pq.write_table(table.set_column(0, "geometry", geometry), path, row_group_size=2)
    parquet = "application/vnd.apache.parquet"
    west = min(-175, middle[0])
    assert _item_messages(tmp_path, path.name, parquet, [west, -20, 175, -10]) == []
    found = _item_messages(tmp_path, path.name, parquet, [175, -20, -175, -10])
    assert bool(found) is not matches, found
    assert len(_item_messages(tmp_path, path.name, parquet, [170, -20, -170, -10])) == 1


def test_projected_row_groups_limit_a_split() -> None:
    def x(longitude: float) -> float:
        return longitude * 20037508.342789244 / 180

    def bounds(middle: float) -> spatial.Wgs84Bounds:
        groups = [(x(lon - 1), 0.0, x(lon + 1), 1.0e6) for lon in (-174, middle, 174)]
        found = spatial.wgs84_bounds(
            spatial.Geo(
                bbox=[x(-175), 0.0, x(175), 1.0e6],
                epsg=3857,
                crs=CRS.from_epsg(3857),
                parts=lambda: groups,
            )
        )
        assert found is not None
        return found

    assert spatial.bbox_within([173.0, 0.0, -173.0, 8.947], bounds(-178))
    assert not spatial.bbox_within([173.0, 0.0, -173.0, 8.947], bounds(0))


def test_a_wide_bbox_that_crosses_ignores_min_max_statistics(tmp_path: Path) -> None:
    """A west > east footprint is exact, so row groups cannot excuse its swapped edges."""
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, points=[(-80, -20), (80, -10)])
    _rewrite_geo_bbox(path, [80, -20, -80, -10])
    parquet = "application/vnd.apache.parquet"
    assert _item_messages(tmp_path, path.name, parquet, [80, -20, -80, -10]) == []
    assert len(_item_messages(tmp_path, path.name, parquet, [-80, -20, 80, -10])) == 1


def test_a_collection_extent_in_the_gap_between_its_rasters(tmp_path: Path) -> None:
    directory = _catalog(tmp_path)
    for name, west in (("a.tif", 170), ("b.tif", -175)):
        _raster(directory / name, [west, -5, west + 5, 5], "EPSG:4326")
    _declare(directory, ["a.tif", "b.tif"])
    for declared, count in (([171, -5, -171, 5], 0), ([178, -5, -178, 5], 1)):

        def extend(data: dict[str, Any], box: object = declared) -> None:
            data["extent"]["spatial"]["bbox"] = [box]

        mutate_json(directory / "collection.json", extend)
        assert len(_findings(tmp_path, "PTL-DAT-005")) == count


def _collection_matches(longitudes: Sequence[float], bounds: list[spatial.Wgs84Bounds]) -> bool:
    west, east = longitudes
    data = {"extent": {"spatial": {"bbox": [[west, -20, east, -10]]}}}
    node = Node(PurePosixPath("c.json"), Path("c.json"), "collection", "c", data)
    return not spatial.check_collection_extent(node, bounds)


def test_a_collection_extent_in_the_latitude_gap_between_its_rasters() -> None:
    boxes = ([170.0, -40.0, 175.0, -30.0], [-175.0, 0.0, -170.0, 10.0])
    rasters = [spatial.Wgs84Bounds(outer=box, inner=None) for box in boxes]
    assert not _collection_matches([171, -171], rasters)
    boxes[0][3] = -15.0
    assert _collection_matches([171, -171], rasters)
    assert not _collection_matches([0, 1], rasters)


def test_adjacent_rasters_hide_no_split() -> None:
    boxes = [
        [-150.0, -20.0, -50.0, -10.0],
        [-50.0, -20.0, 50.0, -10.0],
        [50.0, -20.0, 150.0, -10.0],
    ]
    rasters = [spatial.Wgs84Bounds(outer=box, inner=None) for box in boxes]
    assert _collection_matches([-140, 140], rasters)
    assert not _collection_matches([140, -140], rasters)


def test_row_groups_cannot_hide_an_edge_of_the_footprint() -> None:
    """A covering minimum and maximum loses a row that crosses beside one that does not."""
    world = spatial.Geo(
        [-180.0, -20.0, 180.0, -10.0],
        4326,
        CRS.from_epsg(4326),
        parts=lambda: [(-10.0, -20.0, 10.0, -10.0)],
    )
    bounds = spatial.wgs84_bounds(world)
    assert bounds is not None
    assert spatial.bbox_within([-180, -20, 180, -10], bounds)
    assert not spatial.bbox_within([-10, -20, 10, -10], bounds)


def test_row_groups_cannot_hide_the_latitudes_of_the_file() -> None:
    geo = spatial.Geo(
        [-175.0, -20.0, 175.0, 20.0],
        4326,
        CRS.from_epsg(4326),
        parts=lambda: [(-175.0, -10.0, 175.0, 10.0)],
    )
    bounds = spatial.wgs84_bounds(geo)
    assert bounds is not None
    assert not spatial.bbox_within([-175, -10, 175, 10], bounds)
    assert spatial.bbox_within([-175, -20, 175, 20], bounds)


def test_a_crossing_raster_does_not_excuse_an_extent_past_it() -> None:
    raster = spatial.Wgs84Bounds(outer=[170.0, -20.0, 190.0, -10.0], inner=None)
    assert not _collection_matches([0, 175], [raster])
    assert _collection_matches([170, 175], [raster])
    assert _collection_matches([-180, 180], [raster])


def test_the_min_max_of_a_raster_past_180_uses_its_wrapped_edges() -> None:
    boxes = ([200.0, -20.0, 300.0, -10.0], [100.0, -20.0, 110.0, -10.0])
    rasters = [spatial.Wgs84Bounds(outer=box, inner=None) for box in boxes]
    assert _collection_matches([-160, 110], rasters)


def test_an_extent_past_both_of_two_rasters_does_not_match() -> None:
    boxes = ([0.0, -20.0, 150.0, -10.0], [100.0, -20.0, 170.0, -10.0])
    rasters = [spatial.Wgs84Bounds(outer=box, inner=None) for box in boxes]
    assert _collection_matches([10, 120], rasters)
    assert not _collection_matches([-10, 120], rasters)


def test_a_raster_does_not_hide_where_row_groups_end() -> None:
    world = spatial.Geo(
        [-180.0, -20.0, 180.0, -10.0],
        4326,
        CRS.from_epsg(4326),
        parts=lambda: [(-180.0, -20.0, -170.0, -10.0), (170.0, -20.0, 180.0, -10.0)],
    )
    vector = spatial.wgs84_bounds(world)
    assert vector is not None
    raster = spatial.Wgs84Bounds(outer=[175.0, -20.0, 179.0, -10.0], inner=None)
    assert _collection_matches([170, -170], [vector, raster])
    assert not _collection_matches([150, -150], [vector, raster])


def test_a_split_on_a_shifted_prime_meridian() -> None:
    crs = CRS.from_proj4("+proj=longlat +datum=WGS84 +pm=2")
    world = spatial.Geo([-180.0, -20.0, 180.0, -10.0], None, crs)
    bounds = spatial.wgs84_bounds(world)
    assert bounds is not None
    assert spatial.bbox_within([172.0, -20.0, -168.0, -10.0], bounds)
    assert not spatial.bbox_within([172.0, -20.0, -178.0, -10.0], bounds)


def test_a_crossing_file_beside_another_hides_no_split() -> None:
    crossing = [80.0, -20.0, 280.0, -10.0]
    plain = [-80.0, -20.0, 80.0, -10.0]
    bounds = [
        spatial.Wgs84Bounds(outer=crossing, inner=crossing, min_max=False),
        spatial.Wgs84Bounds(outer=plain, inner=plain),
    ]
    assert not _collection_matches([-80, 80], bounds)
    assert _collection_matches([-180, 180], bounds)


def test_a_collar_beside_row_groups_keeps_its_latitudes() -> None:
    groups = ((-175.0, -20.0, -170.0, -10.0), (170.0, -20.0, 175.0, -10.0))
    vector = spatial.wgs84_bounds(
        spatial.Geo([-175.0, -20.0, 175.0, -10.0], 4326, CRS.from_epsg(4326), parts=lambda: groups)
    )
    assert vector is not None
    raster = spatial.Wgs84Bounds(outer=[0.0, -30.0, 10.0, 0.0], inner=None)
    assert _collection_matches([-175, 175], [vector, raster])
    collar = spatial.Wgs84Bounds(outer=[-179.0, -20.0, -170.0, -10.0], inner=None)
    assert _collection_matches([-177, 175], [vector, collar])
    crossing = spatial.Wgs84Bounds(outer=[178.0, -30.0, 181.0, 0.0], inner=None)
    assert _collection_matches([-175, -179], [vector, crossing])


def test_row_groups_limit_a_collection_split_at_greenwich() -> None:
    groups = ((0.0, -20.0, 10.0, -10.0), (350.0, -20.0, 360.0, -10.0))
    bounds = spatial.wgs84_bounds(
        spatial.Geo([0.0, -20.0, 360.0, -10.0], 4326, CRS.from_epsg(4326), parts=lambda: groups)
    )
    assert bounds is not None
    for declared, matches in (([-10, 10], True), ([-180, 180], True)):
        assert _collection_matches(declared, [bounds]) is matches


def test_row_groups_limit_a_collection_as_they_limit_an_item() -> None:
    groups = ((-180.0, -20.0, -170.0, -10.0), (170.0, -20.0, 180.0, -10.0))
    bounds = spatial.wgs84_bounds(
        spatial.Geo([-180.0, -20.0, 180.0, -10.0], 4326, CRS.from_epsg(4326), parts=lambda: groups)
    )
    assert bounds is not None
    for declared, matches in (([170, -170], True), ([-180, 180], True), ([150, -150], False)):
        assert _collection_matches(declared, [bounds]) is matches
        assert spatial.bbox_within([declared[0], -20, declared[1], -10], bounds) is matches


def test_row_groups_are_compared_in_wgs84() -> None:
    """A prime meridian east of Greenwich moves each row group with the footprint."""
    shifted = CRS.from_proj4("+proj=longlat +a=6378137 +b=6356752.3 +pm=2 +no_defs")
    groups = ((-172.0, -20.0, -171.0, -10.0), (167.0, -20.0, 168.0, -10.0))
    bounds = spatial.wgs84_bounds(
        spatial.Geo(
            bbox=[-172.0, -20.0, 168.0, -10.0], epsg=None, crs=shifted, parts=lambda: groups
        )
    )
    assert bounds is not None
    assert spatial.bbox_within([169.0, -20.0, -169.0, -10.0], bounds)
    assert not spatial.bbox_within([167.0, -20.0, -171.0, -10.0], bounds)


_FIJI = [[2132564.7, 3617076.4, 2297059.7, 4433965.4], [1835779.2, 3778859.6, 2121805.3, 4109305.3]]


@pytest.mark.parametrize(
    ("epsg", "files", "edges", "matches"),
    [
        # Fiji: one file on each side of the antimeridian, and the min/max of their points.
        (3460, _FIJI, None, True),
        (3460, _FIJI, (-170.0, 170.0), False),
        # New Zealand: one file with points on both sides, for which the CLI states every longitude.
        (4167, [[-179.96, -47.0, 179.99, -34.2]], (-180.0, 180.0), True),
        (4167, [[-179.96, -47.0, 179.99, -34.2]], (-150.0, 150.0), False),
    ],
)
def test_an_extent_that_the_cli_writes(
    tmp_path: Path,
    epsg: int,
    files: list[list[float]],
    edges: tuple[float, float] | None,
    matches: bool,
) -> None:
    to_wgs84 = Transformer.from_crs(epsg, 4326, always_xy=True)
    directory = _catalog(tmp_path)
    found = []
    for index, (minx, miny, maxx, maxy) in enumerate(files):
        corners = [(x, y) for x in (minx, maxx) for y in (miny, maxy)]
        assets.write_geoparquet(directory / f"{index}.parquet", points=corners, epsg=epsg)
        found += [to_wgs84.transform(x, y) for x, y in corners]
    _declare(directory, [f"{index}.parquet" for index in range(len(files))])
    lons, lats = [lon for lon, _ in found], [lat for _, lat in found]
    west, east = edges or (min(lons), max(lons))

    def extend(data: dict[str, Any]) -> None:
        data["extent"]["spatial"]["bbox"] = [[west, min(lats), east, max(lats)]]

    mutate_json(directory / "collection.json", extend)
    assert bool(_findings(tmp_path, "PTL-DAT-005")) is not matches


@pytest.mark.parametrize(
    ("boxes", "declared", "matches"),
    [
        # Two files on either side of the antimeridian: the arc and the min/max both state them.
        ([[170, 175], [-175, -170]], [170, -170], True),
        ([[170, 175], [-175, -170]], [-175, 175], True),
        ([[170, 175], [-175, -170]], [160, -170], False),
        ([[170, 175], [-175, -170]], [170, 180], False),
        ([[170, 175], [-175, -170]], [-180, 180], False),
        # One file crosses: the CLI writes every longitude.
        ([[170, -170], [175, 178]], [170, -170], True),
        ([[170, -170], [175, 178]], [-180, 180], True),
        ([[170, -170], [175, 178]], [170, 178], False),
        ([[170, -170], [175, 178]], [-170, 170], False),
        ([[170, -170], [175, 178]], [0, -170], False),
        # Two gaps are equally wide, so two arcs are equally short.
        ([[170, -170], [-10, 10]], [170, 10], True),
        ([[170, -170], [-10, 10]], [-10, -170], True),
        ([[170, -170], [-10, 10]], [10, -10], False),
        # A min/max file with data at both edges, beside a file that says it crosses.
        ([[-175, 175], [178, -179]], [175, -175], True),
        ([[-175, 175], [178, -179]], [179, -175], False),
        ([[170, -179.995], [150, 160]], [-180, 180], True),
        # The reported union of the files is accepted too, whatever the row groups show.
        ([[-175, 175], [178, -179]], [-175, -179], True),
    ],
)
def test_a_collection_extent_across_the_antimeridian(
    tmp_path: Path, boxes: list[list[float]], declared: list[float], matches: bool
) -> None:
    directory = _catalog(tmp_path)
    names = []
    for index, (west, east) in enumerate(boxes):
        names.append(f"{index}.parquet")
        path = directory / names[-1]
        assets.write_geoparquet(path, points=[(west, -20), (east, -10)])
        _rewrite_geo_bbox(path, [west, -20, east, -10])
    _declare(directory, names)

    def extend(data: dict[str, Any]) -> None:
        data["extent"]["spatial"]["bbox"] = [[declared[0], -20, declared[1], -10]]

    mutate_json(directory / "collection.json", extend)
    found = _findings(tmp_path, "PTL-DAT-005")
    assert bool(found) is not matches, found


_Groups = list[tuple[float, float, float, float]]


def _native_bounds(monkeypatch: pytest.MonkeyPatch, groups: _Groups) -> spatial.Wgs84Bounds:
    """The bounds of a native file: no covering, and no geo key to state its footprint."""
    monkeypatch.setattr(geoparquet, "_primary_geometry_column", lambda *_: "geometry")
    monkeypatch.setattr(geoparquet, "_native_bboxes", lambda *_: (groups, list(range(len(groups)))))
    monkeypatch.setattr(geoparquet, "_resolve_native_crs", lambda *_: CRS("OGC:CRS84"))
    geo = geoparquet._geo_from_native_parquet(None)
    assert geo is not None
    bounds = spatial.wgs84_bounds(geo)
    assert bounds is not None
    return bounds


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        ([(170.0, -20.0, -170.0, -10.0), (175.0, -18.0, 178.0, -15.0)], [170, -20, 190, -10]),
        ([(170.0, -20.0, 175.0, -10.0), (-175.0, -18.0, -170.0, -15.0)], [-175, -20, 175, -10]),
        ([(170.0, -20.0, -170.0, -10.0), (-170.0, -20.0, 170.0, -10.0)], [-180, -20, 180, -10]),
    ],
)
def test_native_statistics_union_across_the_antimeridian(
    monkeypatch: pytest.MonkeyPatch, groups: _Groups, expected: list[float]
) -> None:
    """Only a row group that crosses makes the footprint cross."""
    bounds = _native_bounds(monkeypatch, groups)
    assert bounds.outer == pytest.approx(expected)
    assert spatial.bbox_within(spatial.wrapped_bbox(bounds.outer), bounds)
    assert not spatial.bbox_within([176.0, -20.0, -176.0, -10.0], bounds)


def test_native_row_groups_with_two_shortest_arcs(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = [(170.0, -20.0, -170.0, -10.0), (-10.0, -20.0, 10.0, -10.0)]
    bounds = _native_bounds(monkeypatch, groups)
    assert spatial.bbox_within([170.0, -20.0, 10.0, -10.0], bounds)
    assert spatial.bbox_within([-10.0, -20.0, -170.0, -10.0], bounds)
    assert not spatial.bbox_within([10.0, -20.0, -10.0, -10.0], bounds)


@pytest.mark.parametrize(
    ("middle", "matches"),
    [((-178.0, -18.0, -176.0, -15.0), True), ((-1.0, -18.0, 1.0, -15.0), False)],
)
def test_a_native_split_must_reach_every_row_group(
    monkeypatch: pytest.MonkeyPatch, middle: tuple[float, float, float, float], matches: bool
) -> None:
    groups = [(-175.0, -20.0, -170.0, -10.0), middle, (170.0, -20.0, 175.0, -10.0)]
    bounds = _native_bounds(monkeypatch, groups)
    assert spatial.bbox_within([170.0, -20.0, -170.0, -10.0], bounds) is matches
