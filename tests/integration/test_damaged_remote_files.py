"""Only the bytes of a host prove that a file is damaged; a failed or doubtful answer does not."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

from rashid_core import Severity, validate_data
from rashid_core._media import PARQUET_MEDIA_TYPE, PMTILES_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import DAT_FORMAT
from rashid_core.model import Finding
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder
from tests.integration import _data_assets as assets

pytestmark = pytest.mark.integration


def _run(root: Path, url: str, media_type: str, **fields: object) -> list[Finding]:
    asset = {"href": url, "type": media_type, "roles": ["visual"], **fields}
    builder = CatalogBuilder(root / "catalog")
    builder.collection("t", assets={"x": asset})
    return validate_data(CatalogGraph.load(builder.write()))


def _formats(found: list[Finding]) -> list[Severity]:
    return [f.severity for f in found if f.rule_id == DAT_FORMAT]


@pytest.fixture
def tiles(tmp_path: Path) -> bytes:
    assets.write_pmtiles(tmp_path / "a.pmtiles", tile=bytes(100))
    return (tmp_path / "a.pmtiles").read_bytes()


@pytest.mark.parametrize("query", ["", "?q=1"], ids=["obstore", "urllib"])
@pytest.mark.parametrize("cut", [0, 1, 60])
def test_a_host_is_asked_for_the_last_byte_of_a_pmtiles_file(
    https_server: HttpsServer, tmp_path: Path, tiles: bytes, cut: int, query: str
) -> None:
    path = f"/a.pmtiles{query}"
    https_server.routes[path] = Route(body=tiles[: len(tiles) - cut])
    found = _run(tmp_path, https_server.url(path), PMTILES_MEDIA_TYPE)
    assert _formats(found) == ([Severity.ERROR] if cut else [])


@pytest.mark.parametrize("honor_range", [True, False])
def test_a_host_that_sends_no_range_gives_information(
    https_server: HttpsServer, tmp_path: Path, tiles: bytes, honor_range: bool
) -> None:
    https_server.routes["/a.pmtiles"] = Route(body=tiles, honor_range=honor_range)
    found = _run(tmp_path, https_server.url("a.pmtiles"), PMTILES_MEDIA_TYPE)
    assert _formats(found) == ([] if honor_range else [Severity.INFO])


@pytest.mark.parametrize("media_type", [PMTILES_MEDIA_TYPE, PARQUET_MEDIA_TYPE, "image/png"])
@pytest.mark.parametrize("size", [None, 9])
def test_an_error_page_is_an_error_and_a_compressed_one_is_not(
    https_server: HttpsServer, tmp_path: Path, media_type: str, size: int | None
) -> None:
    fields = {} if size is None else {"file:size": size}
    https_server.routes["/page"] = Route(body=b"<html>404</html>")
    https_server.routes["/packed"] = Route(body=b"\x1f\x8b", headers={"Content-Encoding": "gzip"})
    page = _run(tmp_path / "a", https_server.url("page"), media_type, **fields)
    packed = _run(tmp_path / "b", https_server.url("packed"), media_type, **fields)
    assert _formats(page) == [Severity.ERROR]
    assert _formats(packed) == [Severity.INFO]
    assert Severity.ERROR not in {f.severity for f in packed}


@pytest.mark.parametrize("declared", [True, False])
def test_a_cut_remote_parquet_file_is_an_error_once_it_is_read_whole(
    https_server: HttpsServer, tmp_path: Path, declared: bool
) -> None:
    assets.write_geoparquet(tmp_path / "a.parquet")
    body = (tmp_path / "a.parquet").read_bytes()[:-1]
    https_server.routes["/a.parquet"] = Route(body=body)
    fields = {"file:size": len(body)} if declared else {}
    found = _run(tmp_path, https_server.url("a.parquet"), PARQUET_MEDIA_TYPE, **fields)
    assert _formats(found) == ([Severity.ERROR] if declared else [])
    assert any("could not be read" in f.message for f in found)  # the spatial check opens it


def test_a_failed_request_for_the_last_byte_gives_information(
    https_server: HttpsServer, tmp_path: Path, tiles: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rashid_core import _store

    def fail(*_args: object, **_kwargs: object) -> bytes:
        raise _store.StoreError("GET https://data.example.com/a.pmtiles?sig=secret: 503", 503)

    monkeypatch.setattr(_store, "get_range", fail)
    https_server.routes["/a.pmtiles?sig=secret"] = Route(body=tiles)
    found = _run(tmp_path, https_server.url("a.pmtiles?sig=secret"), PMTILES_MEDIA_TYPE)
    (finding,) = (f for f in found if f.rule_id == DAT_FORMAT)
    assert finding.severity is Severity.INFO
    assert "secret" not in finding.message
