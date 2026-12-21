"""Data pass over a real remote ``https`` asset, the only networked data test.

Hashes a pinned README commit on GitHub: a correct checksum passes and a corrupt one fails.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

import pytest

from rashid_core.catalog import CatalogGraph
from rashid_core.data import validate_data
from rashid_core.ids import DAT_CHECKSUM, DAT_SIZE
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder, skip_if_network_flaked

pytestmark = [pytest.mark.integration, pytest.mark.network]

# An immutable blob: this repo's README at a merged commit. Public, range-capable.
_URL = "https://raw.githubusercontent.com/portolan-sdi/rashid/312ff6e/README.md"


def _fetch(url: str) -> bytes:
    try:
        with urlopen(url, timeout=30) as response:  # literal https URL
            if response.status != 200:
                pytest.skip(f"{url} returned {response.status}")
            return bytes(response.read())
    except OSError as exc:  # pragma: no cover - network dependent; URLError is an OSError
        pytest.skip(f"cannot reach {url}: {exc}")


def _multihash(payload: bytes) -> str:
    return "1220" + hashlib.sha256(payload).hexdigest()


def _catalog_with_remote_asset(root: Path, checksum: str, size: int) -> Path:
    cat = CatalogBuilder(root)
    cat.collection("docs").item(
        "readme",
        assets={
            "data": {
                "href": _URL,
                "type": "text/markdown",
                "roles": ["data"],
                "file:size": size,
                "file:checksum": checksum,
            }
        },
    )
    return cat.write()


def test_remote_checksum_and_size_verify(tmp_path: Path) -> None:
    payload = _fetch(_URL)
    root = _catalog_with_remote_asset(tmp_path / "catalog", _multihash(payload), len(payload))

    findings = validate_data(CatalogGraph.load(root))
    skip_if_network_flaked(f.message for f in findings)

    assert not any(f.rule_id in {DAT_CHECKSUM, DAT_SIZE} for f in findings), [
        f.message for f in findings
    ]


def test_remote_wrong_checksum_flags_dat_001(tmp_path: Path) -> None:
    payload = _fetch(_URL)
    wrong = _multihash(payload + b"tamper")
    root = _catalog_with_remote_asset(tmp_path / "catalog", wrong, len(payload))

    findings = validate_data(CatalogGraph.load(root))
    skip_if_network_flaked(f.message for f in findings)

    # An unread asset also reports DAT_CHECKSUM, at INFO; the mismatch is an error.
    assert [f.rule_id for f in findings if f.severity is Severity.ERROR] == [DAT_CHECKSUM]
