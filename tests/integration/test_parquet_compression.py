"""Parquet files that no column compresses (PTL-DAT-030)."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq

from rashid_core import _trace, validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats._footer import is_uncompressed
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_COMPRESSION, DAT_GEOPARQUET_VERSION
from rashid_core.model import Finding, Severity
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder, findings_for
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def _found(root: Path) -> list[Finding]:
    return findings_for(validate(root), DAT_COMPRESSION)


def _collection(root: Path, *roles: str) -> Path:
    """The path of the one Parquet asset of a collection, for the test to write."""
    catalog = CatalogBuilder(root)
    asset = {"href": "./data.parquet", "type": PARQUET_MEDIA_TYPE, "roles": [*roles]}
    catalog.collection("roads", assets={"data": asset})
    return catalog.write() / "roads" / "data.parquet"


def _partitions(root: Path, codecs: list[str]) -> None:
    catalog = CatalogBuilder(root)
    catalog.collection("roads", assets={}, **{"partition:glob": "parts/*.parquet"})
    parts = catalog.write() / "roads" / "parts"
    parts.mkdir()
    for index, codec in enumerate(codecs):
        assets.write_geoparquet(parts / f"{index}.parquet", compression=codec)


@pytest.mark.parametrize("geo", [True, False])
def test_an_uncompressed_file_is_a_warning(tmp_path: Path, geo: bool) -> None:
    path = _collection(tmp_path, "data")
    assets.write_geoparquet(path, compression="none", geo=geo)
    (finding,) = _found(tmp_path)
    assert finding.severity is Severity.WARNING
    assert (finding.path, finding.json_pointer) == ("roads/collection.json", "/assets/data")
    assert finding.message == (
        "asset 'data' is not compressed: the codec of every column is UNCOMPRESSED"
    )
    assert "zstd" in str(finding.fix_hint)


@pytest.mark.parametrize("codec", ["zstd", "snappy", "gzip", "brotli", "lz4"])
def test_every_codec_passes(tmp_path: Path, codec: str) -> None:
    assets.write_geoparquet(_collection(tmp_path, "data"), compression=codec)
    assert _found(tmp_path) == []


def test_one_compressed_column_is_enough(tmp_path: Path) -> None:
    """A writer can leave a column as it is when a codec does not make it smaller."""
    codecs = {"geometry": "none", "value": "zstd"}
    path = _collection(tmp_path, "data")
    assets.write_geoparquet(path, covering=False, compression=codecs)
    assert _found(tmp_path) == []


def _footer(meta: Any) -> tuple[bytes, Any]:
    """The footer without the magic bytes and the length, and what pyarrow reads from it."""
    stream = io.BytesIO()
    meta.write_metadata_file(stream)
    return stream.getvalue()[4:-8], pq.read_metadata(stream)


def test_a_codec_in_a_later_row_group_is_enough(tmp_path: Path) -> None:
    footers = []
    for codec in ("none", "zstd"):
        path = tmp_path / f"{codec}.parquet"
        pq.write_table(pa.table({"value": [1]}), path, compression=codec)
        footers.append(pq.read_metadata(path))
    merged, compressed = footers
    assert is_uncompressed(*_footer(merged))
    merged.append_row_groups(compressed)
    assert merged.num_row_groups == 2
    assert not is_uncompressed(*_footer(merged))


@pytest.mark.parametrize("groups", [0, 1])
def test_a_file_without_rows_has_nothing_to_compress(tmp_path: Path, groups: int) -> None:
    path = _collection(tmp_path, "data")
    table = pa.table({"value": pa.array([], pa.int64())})
    with pq.ParquetWriter(path, table.schema, compression="none") as writer:
        for _ in range(groups):
            writer.write_table(table)
    assert pq.read_metadata(path).num_row_groups == groups
    assert _found(tmp_path) == []


def test_a_file_without_columns_has_nothing_to_compress(tmp_path: Path) -> None:
    path = _collection(tmp_path, "data")
    rows = pa.table({"value": [1, 2]}).select([])
    pq.write_table(rows, path, compression="none")
    assert _found(tmp_path) == []


def test_a_source_file_is_exempt(tmp_path: Path) -> None:
    assets.write_geoparquet(_collection(tmp_path, "source"), compression="none")
    assert _found(tmp_path) == []


def test_an_item_mirror_is_checked(tmp_path: Path) -> None:
    path = _collection(tmp_path, "collection-mirror")
    assets.write_geoparquet(path, compression="none")
    assert len(_found(tmp_path)) == 1


def test_partition_files_give_one_finding(tmp_path: Path) -> None:
    _partitions(tmp_path, ["zstd", "none", "none"])
    (finding,) = _found(tmp_path)
    assert finding.severity is Severity.WARNING
    assert finding.json_pointer == "/partition:glob"
    assert finding.message.startswith(
        "2 of 3 partition files fail this check; e.g. partition file 'parts/1.parquet' is not"
    )


def test_an_unreadable_geo_key_does_not_hide_it(tmp_path: Path) -> None:
    path = _collection(tmp_path, "data")
    table = pa.table({"value": [1]}).replace_schema_metadata({b"geo": b"{"})
    pq.write_table(table, path, compression="none")
    assert len(_found(tmp_path)) == 1


def test_the_other_checks_of_the_file_still_run(tmp_path: Path) -> None:
    path = _collection(tmp_path, "data")
    assets.write_geoparquet(path, compression="none", version="1.0.0")
    with _trace.counting() as counts:
        report = validate(tmp_path)
    assert findings_for(report, DAT_COMPRESSION)
    assert findings_for(report, DAT_GEOPARQUET_VERSION)
    assert counts["parquet.opens"] == 1


@pytest.mark.parametrize(("columns", "requests"), [(1, 2), (1500, 3)])
def test_a_remote_footer_is_not_fetched_again(
    https_server: HttpsServer, columns: int, requests: int
) -> None:
    """One HEAD and one GET; a footer longer than the first block has a second GET."""
    stream = io.BytesIO()
    table = pa.table({f"column{i}": [1] for i in range(columns)})
    pq.write_table(table, stream, compression="none")
    data = stream.getvalue()
    https_server.routes["/data.parquet"] = Route(body=data)
    located = Locator(is_remote=True, source=https_server.url("data.parquet"))
    with AssetFiles(located) as files:
        length = int.from_bytes(data[-8:-4], "little")
        assert files.footer() == data[-8 - length : -8]
        assert len(https_server.seen) == requests


def test_a_replaced_path_does_not_change_the_footer(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"v": [1]}), path, compression="none")
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        footer = files.footer()
        files.located = Locator(is_remote=False, source=str(tmp_path / "gone.parquet"))
        assert files.footer() == footer


def _set_codec(path: Path, codec: int) -> None:
    """Write ``codec`` in the one ColumnMetaData of a file whose one column is ``v``."""
    data = bytearray(path.read_bytes())
    footer = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    # path_in_schema ["v"], then the codec field as a zigzag number.
    at = data.index(b"\x19\x18\x01v\x15", footer) + 5
    data[at] = codec * 2
    path.write_bytes(data)


@pytest.mark.parametrize("codec", [0, 3, 8, 20])
def test_an_unknown_codec_does_not_end_the_process(tmp_path: Path, codec: int) -> None:
    """pyarrow aborts when it names such a codec, so the check runs in a child process."""
    path = _collection(tmp_path, "data")
    table = pa.table({"v": [1, 2]})
    pq.write_table(table, path, compression="none", write_statistics=False, use_dictionary=False)
    _set_codec(path, codec)
    command = [sys.executable, "-m", "rashid_core", "check", "--json", str(tmp_path)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode in {0, 1}, run.stderr
    found = {finding["rule_id"] for finding in json.loads(run.stdout)["findings"]}
    assert (DAT_COMPRESSION in found) is (codec == 0)


@pytest.mark.parametrize("codec", ["snappy", "zstd", "gzip", "brotli", "lz4"])
@pytest.mark.parametrize("values", [[1], [None] * 50, [bytes(range(256)) * 4]])
def test_a_codec_that_saves_nothing_still_passes(
    tmp_path: Path, codec: Any, values: list[object]
) -> None:
    """Data pages of version 2 stay as they are when a codec does not help, so the sizes agree."""
    path = _collection(tmp_path, "data")
    pq.write_table(pa.table({"v": values}), path, compression=codec, data_page_version="2.0")
    assert _found(tmp_path) == []
