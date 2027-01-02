"""``--offline`` sends no request, and the report lists what it left out."""

from __future__ import annotations

import json
import os
import platform
import signal
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from rashid_core import NotChecked, ValidationOptions, _store, validate
from rashid_core.cli import main
from rashid_core.data.reader import FilesystemHttpReader
from rashid_core.schema import DEFAULT_SCHEMA_URI
from tests._no_network import MACHINES
from tests.conftest import CatalogBuilder, findings_for, mutate_json
from tests.property.data_live import Spec, write_catalog

pytestmark = pytest.mark.integration

_OLD = "https://stac-extensions.github.io/projection/v1.1.0/schema.json"
_UNLISTED = "https://stac-extensions.github.io/timestamps/v1.1.0/schema.json"
_ROOT = Path(__file__).parents[2]
_COG = "image/tiff; application=geotiff; profile=cloud-optimized"
_ELSEWHERE = "/vsicurl/https://data.example.com/a.tif"
_VRT = f"""<VRTDataset rasterXSize="10" rasterYSize="10">
  <VRTRasterBand dataType="Byte" band="1"><SimpleSource>
    <SourceFilename relativeToVRT="0">{_ELSEWHERE}</SourceFilename>
    <SourceBand>1</SourceBand>
  </SimpleSource></VRTRasterBand>
</VRTDataset>"""


def _catalog(root: Path) -> Path:
    """Each way that a directory can lead to a request, except the data pass of a virtual raster."""
    write_catalog(root, [Spec("vector", "a"), Spec("raster", "b")])

    def edit(data: dict[str, Any]) -> None:
        data["stac_extensions"] += [_OLD, _UNLISTED]
        remote = {"href": "https://data.example.com/a.parquet", "file:size": 3, "roles": ["data"]}
        data["assets"]["hosted"] = {**remote, "type": "application/vnd.apache.parquet"}
        data["assets"]["bucket"] = {"href": "s3://bucket/a.csv", "roles": ["data"]}
        data["links"].append({"rel": "via", "href": "https://data.example.com/"})

    mutate_json(root / "vector-a" / "collection.json", edit)
    return root


def _add_virtual_raster(root: Path) -> None:
    """Rasters that lead GDAL to a URL, and one whose datum needs a grid that PROJ can fetch."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_bounds

    directory = root / "raster-b"
    for name in ("virtual.tif", "sidecar.tif.ovr", "sidecar.tif.msk"):
        (directory / name).write_text(_VRT, encoding="utf-8")
    place = from_bounds(530000, 180000, 540000, 190000, 64, 64)
    shape = {"width": 64, "height": 64, "count": 1, "dtype": "uint8", "crs": "EPSG:27700"}
    for name, tags in (("osgb", {}), ("sidecar", {}), ("named", {"Overview_File": _ELSEWHERE})):
        with rasterio.open(
            directory / f"{name}.tif", "w", driver="GTiff", transform=place, **shape
        ) as target:
            target.write(np.ones((1, 64, 64), "uint8"))
            target.update_tags(ns="OVERVIEWS", **tags)
    data = (directory / "named.tif").read_bytes()
    (directory / "bytes.tif").write_bytes(data.replace(b"/a.tif", b"/a.ti\xff"))
    added = {
        name: {"href": f"./{name}.tif", "type": _COG, "roles": ["data"]}
        for name in ("virtual", "osgb", "sidecar", "named", "bytes")
    }
    mutate_json(directory / "collection.json", lambda data: data["assets"].update(added))


def _run_without_sockets(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tests._no_network", "check", *arguments],
        cwd=_ROOT,
        env={**os.environ, "PROJ_NETWORK": "ON"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


_needs_filter = pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() not in MACHINES,
    reason="the filter is for Linux on x86-64 and arm64",
)


@_needs_filter
@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["--no-data"],
        ["--data-scope", "local"],
        ["--collection", "raster-b", "--deep-raster"],
        ["--json", "--schema"],
        ["--no-data", "--schema", "--schema-map"],
    ],
    ids=" ".join,
)
def test_no_run_opens_a_socket(tmp_path: Path, arguments: list[str]) -> None:
    root = _catalog(tmp_path / "catalog")
    _add_virtual_raster(root)
    if "--schema-map" in arguments:
        elsewhere = {"allOf": [{"$ref": "https://data.example.com/part.json"}]}
        (tmp_path / "map.json").write_text(json.dumps(elsewhere), encoding="utf-8")
        arguments = [*arguments, f"{DEFAULT_SCHEMA_URI}={tmp_path / 'map.json'}"]
    done = _run_without_sockets(str(root), "--offline", *arguments)
    assert done.returncode == 1, done.stderr  # the virtual raster, or its absent checksum
    assert "offline" in done.stdout


@_needs_filter
@pytest.mark.parametrize("arguments", [["--no-data"], ["--no-extensions"]], ids=" ".join)
def test_the_filter_ends_a_run_that_opens_a_socket(tmp_path: Path, arguments: list[str]) -> None:
    done = _run_without_sockets(str(_catalog(tmp_path / "catalog")), *arguments)
    assert done.returncode == -signal.SIGSYS


@pytest.mark.parametrize("data", [True, False])
def test_what_needs_a_request_is_listed_and_changes_no_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bool
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a request")

    for name in ("get", "get_range", "head", "stream", "list_objects"):
        monkeypatch.setattr(_store, name, refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    root = _catalog(tmp_path / "catalog")
    reader = FilesystemHttpReader if data else None
    options = ValidationOptions(offline=True, rules=(), data=data, data_reader_factory=reader)
    report = validate(root, options=options)
    assert report.passed
    assert report.data is not None
    assert report.data.scope == ("local" if data else "none")
    assert NotChecked("extension_schemas", 1, "offline", (_OLD,)) in report.not_checked
    remote = [entry for entry in report.not_checked if entry.what == "remote_assets"]
    assert remote == ([NotChecked("remote_assets", 1, "offline")] if data else [])
    # No warning says that the schema could not be loaded; an unlisted extension is as before.
    assert findings_for(report, "PTL-EXT-000") == []
    assert [finding.actual for finding in findings_for(report, "PTL-EXT-002")] == [_UNLISTED]


def test_the_text_report_lists_what_offline_leaves_out(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "catalog")
    result = CliRunner().invoke(main, ["check", str(root), "--offline", "--collection", "vector-a"])
    assert (
        "Not checked: the files of 1 of 2 collections, because --collection names 1.\n"
        f"Not checked: 1 remote asset and 1 extension schema ({_OLD}),"
        " because --offline allows no requests.\n"
    ) in result.output


def test_offline_suggests_no_option_that_it_forbids(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "catalog")
    result = CliRunner().invoke(main, ["check", str(root), "--offline", "--no-data"])
    assert "because --no-data skips them.\n" in result.output
    assert "--live" not in result.output
    assert "--schema-allow-network" not in result.output


@pytest.mark.parametrize(
    ("ref", "advised"),
    [("https://data.example.com/part.json", True), ("#/definitions/a", False), ("#a", False)],
)
def test_a_part_that_a_schema_lacks(tmp_path: Path, ref: str, advised: bool) -> None:
    """The network can give only a part on a host."""
    root = _catalog(tmp_path / "catalog")
    (tmp_path / "map.json").write_text(json.dumps({"$ref": ref}), encoding="utf-8")
    mapped = ["--schema-map", f"{DEFAULT_SCHEMA_URI}={tmp_path / 'map.json'}"]
    result = CliRunner().invoke(main, ["check", str(root), "--offline", "--schema", *mapped])
    assert "schema validation could not run" in result.output
    assert ("only schema_allow_network fetches it" in result.output) is advised


def test_the_option_that_skips_the_schemas_is_the_reason(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "catalog")
    result = CliRunner().invoke(
        main, ["check", str(root), "--offline", "--no-extensions", "--no-data", "--json"]
    )
    reasons = {entry["what"]: entry["reason"] for entry in json.loads(result.output)["not_checked"]}
    assert reasons == {"assets": "no_data", "extension_schemas": "no_extensions"}


@pytest.mark.parametrize(
    ("catalog", "arguments", "message"),
    [
        ("https://data.example.com/", [], "a catalog URL needs them"),
        (None, ["--live"], "--live needs them"),
        (None, ["--schema-allow-network"], "--schema-allow-network needs them"),
    ],
)
def test_an_option_that_needs_the_network_is_a_usage_error(
    tmp_path: Path, catalog: str | None, arguments: list[str], message: str
) -> None:
    target = catalog or str(CatalogBuilder(tmp_path / "catalog").write())
    result = CliRunner().invoke(main, ["check", target, "--offline", *arguments])
    assert result.exit_code == 2
    assert f"--offline allows no requests, and {message}" in " ".join(result.output.split())


@pytest.mark.parametrize("options", [{"live": True}, {"schema_allow_network": True}])
def test_the_api_refuses_the_same_options(tmp_path: Path, options: dict[str, bool]) -> None:
    root = CatalogBuilder(tmp_path / "catalog").write()
    with pytest.raises(ValueError, match="offline allows no catalog URL"):
        validate(root, options=ValidationOptions(offline=True, **options))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="offline allows no catalog URL"):
        validate("https://data.example.com/", options=ValidationOptions(offline=True))


def test_the_network_of_proj_is_as_before_after_an_offline_run(tmp_path: Path) -> None:
    from pyproj.network import (  # type: ignore[attr-defined]
        is_network_enabled,
        set_network_enabled,
    )

    allowed = is_network_enabled()
    set_network_enabled(active=True)
    try:
        root = CatalogBuilder(tmp_path / "catalog").write()
        validate(root, options=ValidationOptions(offline=True))
        assert is_network_enabled()
    finally:
        set_network_enabled(active=allowed)
