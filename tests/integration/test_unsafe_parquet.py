"""Parquet files whose footer makes pyarrow end the process (PTL-DAT-000)."""

from __future__ import annotations

import base64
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
import pyarrow.parquet.encryption as pe

from rashid_core import validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.ids import DAT_COMPRESSION, DAT_UNAVAILABLE
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, findings_for

pytestmark = pytest.mark.integration

# The start of the ColumnMetaData of an INT64 column: its type and two encodings.
_TYPE = b"\x1c\x15\x04\x19\x25"
# The size statistics: no repetition levels, then the definition levels [0, 2].
_SIZES = b"\x3c\x29\x06\x19\x26\x00\x04\x00\x00\x00"
# The statistics fields that hold the smallest value, 1.
_MINIMUM = b"\x18\x08\x01" + bytes(7)
_FAULTS = {
    "has a statistic that is too short for the type INT64": (_MINIMUM, b"\x18\x07\x01" + bytes(6)),
    "has a data type that is not the INT64 of the schema": (_TYPE, b"\x1c\x15\x0a\x19\x25"),
    "has a level histogram of the wrong size": (
        _SIZES,
        b"\x3c\x29\x06\x19\x36\x00\x04\x00\x00\x00\x00",
    ),
    "has a byte array size for the type INT64": (
        _SIZES,
        b"\x3c\x16\x02\x19\x06\x19\x26\x00\x04\x00\x00\x00",
    ),
}
_ENCRYPTED = "is encrypted"


class _Keys(pe.KmsClient):
    """A key service that keeps no secret."""

    def wrap_key(self, key_bytes: bytes, master_key_identifier: str) -> bytes:
        del master_key_identifier
        return base64.b64encode(key_bytes)

    def unwrap_key(self, wrapped_key: str, master_key_identifier: str) -> bytes:
        del master_key_identifier
        return base64.b64decode(wrapped_key)


def _encryption() -> Any:
    """Encrypt the column ``value``. The footer stays readable and has a signature at its end."""
    factory = pe.CryptoFactory(lambda _config: _Keys())
    return factory.file_encryption_properties(
        pe.KmsConnectionConfig(),
        pe.EncryptionConfiguration(
            footer_key="footer", column_keys={"column": ["value"]}, plaintext_footer=True
        ),
    )


def _write(path: Path, problem: str = "") -> None:
    """An uncompressed GeoParquet file with the one column ``value``, and one problem."""
    old, new = _FAULTS.get(problem, (b"", b""))
    covering = {"bbox": {key: ["value"] for key in ("xmin", "ymin", "xmax", "ymax")}}
    column = {"encoding": "WKB", "covering": covering}
    geo = {"version": "1.1.0", "primary_column": "value", "columns": {"value": column}}
    table = pa.table({"value": pa.array([1, 2], pa.int64())})
    table = table.replace_schema_metadata({"geo": json.dumps(geo)})  # its checks read the columns
    pq.write_table(
        table,
        path,
        compression="none",
        use_dictionary=False,
        encryption_properties=_encryption() if problem == _ENCRYPTED else None,
    )
    data = path.read_bytes()
    start = len(data) - 8 - int.from_bytes(data[-8:-4], "little")
    footer = data[start:-8]
    assert old in footer
    footer = footer.replace(old, new) if old else footer
    path.write_bytes(data[:start] + footer + len(footer).to_bytes(4, "little") + b"PAR1")


@pytest.mark.parametrize("problem", [*_FAULTS, _ENCRYPTED])
def test_a_file_that_pyarrow_cannot_read_hides_no_other_file(tmp_path: Path, problem: str) -> None:
    """The check runs in a child process, which pyarrow would end."""
    catalog = CatalogBuilder(tmp_path)
    for name in ("bad", "good"):
        asset = {"href": "./data.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
        # The glob also matches the asset, which gets one finding.
        catalog.collection(name, assets={"data": asset}, **{"partition:glob": "*.parquet"})
    catalog.collection("parts", assets={}, **{"partition:glob": "*.parquet"})
    catalog.write()
    _write(tmp_path / "bad" / "data.parquet", problem)
    _write(tmp_path / "good" / "data.parquet")
    _write(tmp_path / "parts" / "1.parquet", problem)
    _write(tmp_path / "parts" / "2.parquet")

    command = [sys.executable, "-m", "rashid_core", "check", "--json", str(tmp_path)]
    run = subprocess.run(command, capture_output=True, text=True, check=False)

    assert run.returncode in {0, 1}, run.stderr
    findings = json.loads(run.stdout)["findings"]
    stopped = {f["path"]: f for f in findings if f["rule_id"] == DAT_UNAVAILABLE}
    assert len(stopped) == sum(f["rule_id"] == DAT_UNAVAILABLE for f in findings)
    assert {path: f["message"] for path, f in stopped.items()} == {
        "bad/collection.json": f"asset 'data' data validation could not run: column 'value' {problem}",
        "parts/collection.json": "partition file '1.parquet' data validation could not run:"
        f" column 'value' {problem}",
    }
    assert {f["severity"] for f in stopped.values()} == {"warning"}
    checked = {f["path"] for f in findings if f["rule_id"] == DAT_COMPRESSION}
    assert checked == {"good/collection.json", "parts/collection.json"}


@pytest.mark.parametrize(
    "fields",
    [{"roles": ["source"]}, {"type": "application/octet-stream"}, {"type": [PARQUET_MEDIA_TYPE]}],
    ids=["source", "type", "type-list"],
)
def test_a_partition_that_is_an_asset_without_checks_is_reported(
    tmp_path: Path, fields: dict[str, Any]
) -> None:
    catalog = CatalogBuilder(tmp_path)
    asset = {"href": "./1.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"], **fields}
    catalog.collection("parts", assets={"data": asset}, **{"partition:glob": "*.parquet"})
    catalog.write()
    _write(tmp_path / "parts" / "1.parquet", _ENCRYPTED)
    (finding,) = findings_for(validate(tmp_path), DAT_UNAVAILABLE)
    assert finding.json_pointer == "/partition:glob"


def test_a_mirror_without_a_parquet_type_is_reported(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    asset = {
        "href": "./items.parquet",
        "type": "application/octet-stream",
        "roles": ["collection-mirror"],
    }
    catalog.collection("roads", assets={"items": asset}).item("one")
    catalog.write()
    _write(tmp_path / "roads" / "items.parquet", _ENCRYPTED)
    found = findings_for(validate(tmp_path), DAT_UNAVAILABLE)
    assert [f.json_pointer for f in found if f.severity is Severity.WARNING] == ["/assets/items"]
