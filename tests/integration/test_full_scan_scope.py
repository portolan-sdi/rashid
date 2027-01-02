"""``--full-scan`` with the options and the files that leave a part of the catalog out."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from click.testing import CliRunner

from rashid_core import ValidationOptions, _store, validate
from rashid_core.cli import main
from rashid_core.ids import DAT_GEOMETRY_TYPES
from tests.conftest import findings_for, mutate_json
from tests.integration import _data_assets as assets
from tests.property.data_live import Spec, write_catalog

pytestmark = pytest.mark.integration

_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 5\n"
_PARQUET = "application/vnd.apache.parquet"
_COG = "image/tiff; application=geotiff; profile=cloud-optimized"


def _add(root: Path, name: str, href: str, media_type: str = _PARQUET) -> None:
    asset = {"href": href, "type": media_type, "roles": ["data"]}
    mutate_json(root / name / "collection.json", lambda data: data["assets"].update(extra=asset))


def _with_wrong_types(root: Path) -> Path:
    """Two collections with a point in a file of polygons."""
    write_catalog(root, [Spec("vector", "a"), Spec("vector", "b")])
    for name in ("vector-a", "vector-b"):
        path = root / name / "extra.parquet"
        assets.write_geoparquet(path)
        table = pq.read_table(path)
        points = pa.array([shapely.to_wkb(shapely.Point(5, 51))] * table.num_rows)
        place = table.schema.get_field_index("geometry")
        pq.write_table(table.set_column(place, "geometry", points), path)
        assets.edit_geo(
            path, lambda geo: geo["columns"]["geometry"].update(geometry_types=["Polygon"])
        )
        _add(root, name, "./extra.parquet")
    return root


def test_a_full_scan_reads_only_the_chosen_collections(tmp_path: Path) -> None:
    root = _with_wrong_types(tmp_path)
    both = validate(root, options=ValidationOptions(full_scan=True))
    assert len(findings_for(both, DAT_GEOMETRY_TYPES)) == 2
    chosen = ["check", str(root), "--full-scan", "--collection", "vector-b", "--json"]
    report = json.loads(CliRunner().invoke(main, chosen).stdout)
    found = [f for f in report["findings"] if f["rule_id"] == DAT_GEOMETRY_TYPES]
    assert [f["path"] for f in found] == ["vector-b/collection.json"]
    left_out = [entry for entry in report["not_checked"] if entry["what"] == "collections"]
    assert [(entry["count"], entry["total"]) for entry in left_out] == [(1, 2)]


def test_an_offline_full_scan_reads_local_files_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("head", "stream", "get_range", "list_objects"):
        monkeypatch.setattr(_store, name, partial(pytest.fail, "a request"))
    root = _with_wrong_types(tmp_path)
    _add(root, "vector-a", "https://data.example.com/a.parquet")
    glob = {"partition:glob": "s3://bucket/parts/*.parquet"}
    mutate_json(root / "vector-a" / "collection.json", lambda data: data.update(glob))
    result = CliRunner().invoke(main, ["check", str(root), "--full-scan", "--offline", "--all"])
    assert result.stdout.count(DAT_GEOMETRY_TYPES) == 1
    assert (
        "Not checked: 1 remote asset and the files of 1 remote partition:glob, because --offline"
        " allows no requests."
    ) in result.stdout


@pytest.mark.parametrize("place", ["absent", "ignored", "pointer", "raster", "partition"])
def test_a_file_that_is_not_there_gives_the_scan_nothing_to_say(tmp_path: Path, place: str) -> None:
    """The default run already says what it has to say of an absent file or a Git LFS pointer."""
    root = write_catalog(tmp_path, [Spec("vector", "a")])
    directory = root / "vector-a"
    if place == "raster":
        _add(root, "vector-a", "./extra.tif", _COG)
        (directory / "extra.tif").write_text(_POINTER, encoding="utf-8")
    elif place == "partition":
        for part in "ab":
            (directory / "parts").mkdir(exist_ok=True)
            (directory / "parts" / f"{part}.parquet").write_text(_POINTER, encoding="utf-8")
        glob = {"partition:glob": "./parts/*.parquet"}
        mutate_json(directory / "collection.json", lambda data: data.update(glob))
    else:
        _add(root, "vector-a", "./extra.parquet")
    if place == "pointer":
        (directory / "extra.parquet").write_text(_POINTER, encoding="utf-8")
    if place == "ignored":
        (root / ".git").mkdir(exist_ok=True)
        (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (root / ".gitignore").write_text("*.parquet\n", encoding="utf-8")

    def count(*, full_scan: bool) -> dict[str, int]:
        report = validate(root, options=ValidationOptions(full_scan=full_scan))
        rules = [f.rule_id for f in report.findings]
        return {rule: rules.count(rule) for rule in rules}

    assert count(full_scan=True) == count(full_scan=False)
