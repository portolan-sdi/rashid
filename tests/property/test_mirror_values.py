"""PTL-DAT-016 accepts a mirror built from its items, and reports each cell that differs."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from unittest import mock

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats.mirror import check_mirror
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_MIRROR

_CORNERS = ("xmin", "ymin", "xmax", "ymax")
_TICKS = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass
class _Scene:
    """An item, in the form that its document and its mirror row are both written from."""

    west: float = 103.123456
    south: float = 50.654321
    east: float = 103.987654
    north: float = 51.123457
    second: datetime = datetime(2024, 1, 1, 12, 30, 1)
    fraction: str = ""
    offset: int = 0  # minutes
    height: float | None = None

    @property
    def geometry(self) -> Any:
        box = shapely.box(self.west, self.south, self.east, self.north)
        return box if self.height is None else shapely.force_3d(box, self.height)

    def document(self) -> dict[str, Any]:
        stamp = self.second.isoformat() + (f".{self.fraction}" if self.fraction else "")
        sign, (hours, minutes) = "-" if self.offset < 0 else "+", divmod(abs(self.offset), 60)
        zone = f"{sign}{hours:02}:{minutes:02}" if self.offset else "Z"
        low, high = [self.west, self.south], [self.east, self.north]
        if self.height is not None:
            low, high = [*low, self.height], [*high, self.height]
        data = {
            "geometry": json.loads(shapely.to_geojson(self.geometry)),
            "bbox": low + high,
            "properties": {"datetime": stamp + zone},
        }
        loaded: dict[str, Any] = json.loads(json.dumps(data))
        return loaded

    def ticks(self, unit: str) -> int:
        """The instant as a count of ``unit``, without a float or a parse of the text."""
        local = self.second.replace(tzinfo=timezone(timedelta(minutes=self.offset)))
        seconds = (local - _EPOCH) // timedelta(seconds=1)
        return seconds * _TICKS[unit] + int(self.fraction.ljust(9, "0")) * _TICKS[unit] // 10**9


@dataclass
class _Mirror:
    """How a writer stores the rows, and the cells that it gets wrong."""

    unit: Any = "us"  # a key of ``_TICKS``
    reverse: bool = False
    wrong: dict[tuple[int, str], Any] = field(default_factory=dict)

    def write(self, path: Path, scenes: list[_Scene]) -> None:
        rows = [self._row(n, scene) for n, scene in enumerate(scenes)]
        rows = rows[::-1] if self.reverse else rows
        kinds = {
            "id": pa.string(),
            "geometry": pa.binary(),
            "bbox": pa.struct([(name, pa.float64()) for name in _CORNERS]),
            "datetime": pa.timestamp(self.unit, tz="UTC"),
        }
        covering = {"bbox": {name: ["bbox", name] for name in _CORNERS}}
        entry = {"encoding": "WKB", "geometry_types": [], "covering": covering}
        geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": entry}}
        table = pa.table({k: pa.array([r[k] for r in rows], kind) for k, kind in kinds.items()})
        pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)

    def _row(self, number: int, scene: _Scene) -> dict[str, Any]:
        box = (scene.west, scene.south, scene.east, scene.north)
        row = {
            "id": f"scene-{number}",
            "geometry": shapely.to_wkb(scene.geometry),
            "bbox": dict(zip(_CORNERS, box, strict=True)),
            "datetime": scene.ticks(self.unit),
        }
        for (wrong, name), change in self.wrong.items():
            if wrong == number:
                row[name] = change(row[name]) if callable(change) else change
        return row


def _check(scenes: list[_Scene], mirror: _Mirror) -> list[DataDefect]:
    path = PurePosixPath("scenes/collection.json")
    collection = Node(path, Path(path), "collection", "scenes", {})
    graph = mock.Mock(spec=CatalogGraph)
    graph.is_incomplete.return_value = False
    graph.items_of.return_value = [
        Node(PurePosixPath(f"{n}.json"), Path(f"{n}.json"), "item", f"scene-{n}", scene.document())
        for n, scene in enumerate(scenes)
    ]
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "items.parquet"
        mirror.write(file, scenes)
        with AssetFiles(Locator(is_remote=False, source=str(file))) as files:
            return check_mirror(collection, "items", files, graph)


@st.composite
def _scenes(draw: st.DrawFn) -> _Scene:
    digits = draw(st.sampled_from([0, 6, 9, 15]))
    west, east = sorted(round(draw(st.floats(-180, 180)), digits) for _ in range(2))
    south, north = sorted(round(draw(st.floats(-90, 90)), digits) for _ in range(2))
    return _Scene(
        west=west,
        south=south,
        east=east + 0.5,
        north=north + 0.5,
        # Each unit can hold these years, with any offset.
        second=draw(st.datetimes(datetime(1700, 1, 1), datetime(2200, 1, 1))).replace(
            microsecond=0
        ),
        fraction=draw(st.text("0123456789", max_size=9)),
        offset=draw(st.sampled_from([0, 330, -210, 1439, -1439])),
        height=draw(st.none() | st.integers(-100, 9000).map(float)),
    )


_MIRRORS = st.builds(
    _Mirror,
    unit=st.sampled_from(sorted(_TICKS)),
    reverse=st.booleans(),
)


@given(st.lists(_scenes(), min_size=1, max_size=4), _MIRRORS)
@example([_Scene(fraction="000000001")], _Mirror(unit="ns"))
def test_a_mirror_built_from_its_items_is_clean(scenes: list[_Scene], mirror: _Mirror) -> None:
    assert _check(scenes, mirror) == []


def _moved(degrees: float) -> Any:
    return lambda blob: shapely.to_wkb(shapely.transform(shapely.from_wkb(blob), _by(degrees)))


def _by(degrees: float) -> Any:
    return lambda points: points + degrees


def _with_corner(corner: str, degrees: float) -> Any:
    return lambda box: {**box, corner: box[corner] + degrees}


#: Years that ``datetime`` cannot hold, as a count of seconds or of milliseconds.
_FAR = st.sampled_from([10**15, -(10**15)])


def _changes(unit: str) -> st.SearchStrategy[tuple[str, Any]]:
    """A cell of one row, and a value that is wrong for it in each storage type."""
    off = st.sampled_from([-3.0, -1e-4, 1e-4, 3.0])
    late = st.sampled_from([-3600, -3, 3, 3600]).map(lambda s: lambda n: n + s * _TICKS[unit])
    return st.one_of(
        st.tuples(st.just("geometry"), off.map(_moved) | st.none()),
        st.tuples(
            st.just("bbox"),
            st.builds(_with_corner, st.sampled_from(_CORNERS), off) | st.none(),
        ),
        st.tuples(st.just("datetime"), late | st.none() | (_FAR if unit in {"s", "ms"} else late)),
        st.tuples(st.just("id"), st.sampled_from(["another", "", None])),
    )


@given(st.lists(_scenes(), min_size=1, max_size=4), _MIRRORS, st.data())
def test_one_wrong_cell_is_one_finding_about_its_item(
    scenes: list[_Scene], mirror: _Mirror, data: st.DataObject
) -> None:
    row = data.draw(st.integers(0, len(scenes) - 1))
    name, change = data.draw(_changes(mirror.unit))
    mirror.wrong = {(row, name): change}
    (defect,) = _check(scenes, mirror)
    assert defect.rule_id == DAT_MIRROR
    assert f"scene-{row}" in defect.message
    if name != "id":
        assert f"{name} disagrees with the item it names for 1 item(s)" in defect.message
