"""Malformed spatial metadata is visible for assets and glob-only partitions."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from rashid_core import validate
from rashid_core.cli import main
from rashid_core.ids import DAT_GEO_KEYS, DAT_GEOPARQUET_VERSION, DAT_ROWGROUP_STATS
from rashid_core.model import Severity
from tests.conftest import findings_for
from tests.integration import _data_assets as assets
from tests.integration._owner_catalog import _catalog, _declare
from tests.integration.test_native_geoparquet import _WKB

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("raw", [b"not JSON", b"[]"])
@pytest.mark.parametrize("native", [False, True])
def test_malformed_geo_reports_once(tmp_path: Path, raw: bytes, native: bool) -> None:
    directory = _catalog(tmp_path, **{"partition:glob": "./*.parquet"})
    path = directory / "malformed.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path).replace_schema_metadata({b"geo": raw})
    if native:
        geometry = pa.ExtensionArray.from_storage(_WKB(), table.column("geometry").combine_chunks())
        table = table.set_column(0, "geometry", geometry)
    pq.write_table(table, path)
    for declared in (False, True):
        if declared:
            _declare(directory, [path.name])
        result = CliRunner().invoke(
            main, ["check", "--json", "--data-scope", "local", str(tmp_path)]
        )
        assert result.exit_code in (0, 1), result.output
        findings = [
            finding
            for finding in json.loads(result.output)["findings"]
            if finding["rule_id"].startswith("PTL-DAT-")
        ]
        assert {finding["rule_id"] for finding in findings} == {"PTL-DAT-005"}
        assert len(findings) == 1
        assert findings[0]["severity"] == "info"
        assert "spatial metadata could not be read" in findings[0]["message"]
        assert "malformed.parquet" in findings[0]["message"]


def test_a_file_bbox_past_the_largest_float_is_reported(tmp_path: Path) -> None:
    directory = _catalog(tmp_path)
    path = directory / "huge.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    geo = json.loads((table.schema.metadata or {})[b"geo"])
    geo["columns"][geo["primary_column"]]["bbox"][2] = 10**400
    pq.write_table(table.replace_schema_metadata({b"geo": json.dumps(geo).encode()}), path)
    _declare(directory, [path.name])
    unreadable = [
        finding.severity
        for finding in validate(tmp_path).findings
        if "spatial metadata could not be read" in finding.message
    ]
    assert unreadable == [Severity.INFO]


@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_a_second_geo_key_is_reported(tmp_path: Path, same: bool, declared: bool) -> None:
    """pyarrow shows one of them, so each reader can use another one."""
    directory = _catalog(tmp_path, **{"partition:glob": "./*.parquet"})
    path = directory / "twice.parquet"
    assets.write_geoparquet(path)
    geo = (pq.read_schema(path).metadata or {})[b"geo"]
    assets.repeat_geo(path, geo if same else geo.replace(b'"Point"', b'"Polygon"'))
    if declared:
        _declare(directory, [path.name])
    (finding,) = findings_for(validate(tmp_path), DAT_GEO_KEYS)
    assert finding.severity is Severity.WARNING
    values = "the same value" if same else "different values"
    assert f"2 'geo' keys in its Parquet footer, with {values}" in finding.message


def test_a_geo_key_only_in_the_arrow_schema_is_used_and_reported(tmp_path: Path) -> None:
    """Another tool can rename or drop the key of the footer, and leave the copy that Arrow has."""
    directory = _catalog(tmp_path)
    path = directory / "hidden.parquet"
    assets.write_geoparquet(path, version="1.0.0", covering=False)
    path.write_bytes(path.read_bytes().replace(b"\x03geo", b"\x03gex"))
    _declare(directory, [path.name])
    report = validate(tmp_path)
    assert len(findings_for(report, DAT_GEOPARQUET_VERSION)) == 1
    assert len(findings_for(report, DAT_ROWGROUP_STATS)) == 1
    (finding,) = findings_for(report, DAT_GEO_KEYS)
    assert finding.severity is Severity.WARNING
    assert "only inside the Arrow schema" in finding.message


@pytest.mark.parametrize(("keep", "advice"), [("geometry", "write"), ("name", "remove")])
def test_the_advice_for_a_geo_key_only_in_the_arrow_schema(
    tmp_path: Path, keep: str, advice: str
) -> None:
    """A tool can drop the geometry column and keep the key, which is then stale."""
    directory = _catalog(tmp_path)
    path = directory / "hidden.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    table = table.append_column("name", pa.array(["a"] * table.num_rows)).select([keep])
    pq.write_table(table, path)
    path.write_bytes(path.read_bytes().replace(b"\x03geo", b"\x03gex"))
    _declare(directory, [path.name])
    (finding,) = findings_for(validate(tmp_path), DAT_GEO_KEYS)
    assert (finding.fix_hint or "").startswith(f"{advice} the geo key")


@pytest.mark.parametrize(("change", "count"), [({"version": "1.0.0"}, 1), ({}, 0)])
def test_the_geo_key_of_the_footer_counts_and_not_the_one_of_the_arrow_schema(
    tmp_path: Path, change: dict[str, str], count: int
) -> None:
    """A writer can change the footer after it stored the Arrow schema with an older key."""
    directory = _catalog(tmp_path)
    path = directory / "edited.parquet"
    assets.write_geoparquet(path)
    table = pq.read_table(path)
    geo = json.loads((table.schema.metadata or {})[b"geo"])
    with pq.ParquetWriter(path, table.schema) as writer:
        writer.write_table(table)
        writer.add_key_value_metadata({"geo": json.dumps({**geo, **change}, indent=3)})
    _declare(directory, [path.name])
    report = validate(tmp_path)
    versions = findings_for(report, DAT_GEOPARQUET_VERSION)
    assert ["'1.0.0'" in f.message for f in versions] == [True] * count
    keys = findings_for(report, DAT_GEO_KEYS)
    assert ["a different one inside the Arrow" in f.message for f in keys] == [True] * count


def test_an_arrow_key_without_a_primary_column_is_not_called_stale(tmp_path: Path) -> None:
    directory = _catalog(tmp_path)
    path = directory / "hidden.parquet"
    assets.write_geoparquet(path)
    assets.edit_geo(path, lambda geo: geo.pop("primary_column"))
    path.write_bytes(path.read_bytes().replace(b"\x03geo", b"\x03gex"))
    _declare(directory, [path.name])
    (finding,) = findings_for(validate(tmp_path), DAT_GEO_KEYS)
    assert (finding.fix_hint or "").startswith("write the geo key")
