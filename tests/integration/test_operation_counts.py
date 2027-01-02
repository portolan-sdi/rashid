"""Exact operation counts, and a memory ceiling, over the seeded scenarios.

Each run follows a warm-up run, so one-time schema parsing cannot make counts depend on test order.
"""

from __future__ import annotations

import shutil
import sys
import tracemalloc
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import rashid_core
from rashid_core import _trace
from rashid_core.model import Finding, Severity
from tests import scenarios
from tests._https import DOCUMENT_SUFFIXES, Seen, ServedTree

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("scenarios")


def _steady_counts(name: str, size: str, cache_dir: Path) -> dict[str, int]:
    with scenarios.target(name, size, cache_dir=cache_dir) as target:
        rashid_core.validate(target.location, options=target.options)
        with _trace.counting() as delta:
            rashid_core.validate(target.location, options=target.options)
    return delta


def test_metadata_small_counts(cache_dir: Path) -> None:
    # 1 root + 2 collections + 100 items = 103 STAC documents.
    assert _steady_counts("metadata", "small", cache_dir) == {
        "json.parses": 103,
        "rules.checks": 2752,
        "schema.rust_compiles": 3,
        "schema.rust_passes": 103,
    }


def test_metadata_large_counts(cache_dir: Path) -> None:
    # 1 root + 20 collections + 2000 items = 2021. The schema compiles stay
    # at 3: they depend on the schemas in use, not on the object count.
    assert _steady_counts("metadata", "large", cache_dir) == {
        "json.parses": 2021,
        "rules.checks": 53286,
        "schema.rust_compiles": 3,
        "schema.rust_passes": 2021,
    }


def test_data_small_counts(cache_dir: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    counts = _steady_counts("data", "small", cache_dir)
    # 2 GeoParquet items + 2 COG items + the collection's thumbnail.
    assert counts["data.assets"] == 5
    # The checks on one asset share one open: one footer read per GeoParquet, and per COG one
    # open plus one cog_validate.
    assert counts["parquet.opens"] == 2
    assert counts["raster.opens"] == 2
    assert counts["raster.cog_validates"] == 2
    root = scenarios.cached("data", "small", cache_dir=cache_dir)
    on_disk = sum(p.stat().st_size for p in root.rglob("data.*"))
    assert counts["data.bytes_read"] == on_disk
    assert "http.gets" not in counts


def test_data_large_counts(cache_dir: Path) -> None:
    """One open per asset holds at 20 assets of each kind, not only at 2."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    counts = _steady_counts("data", "large", cache_dir)
    assert counts["data.assets"] == 20 + 20 + 1
    assert counts["parquet.opens"] == 20
    assert counts["raster.opens"] == 20
    assert counts["raster.cog_validates"] == 20


def _remote_data_run(
    cache_dir: Path, prepare: Callable[[ServedTree], None] | None = None
) -> tuple[list[Seen], int, list[Finding]]:
    """One run of ``remote-data/small``, on a fresh server.

    GDAL caches reads per URL, so each call serves on a new port; ``prepare`` gets the server.
    """
    with scenarios.target("remote-data", "small", cache_dir=cache_dir) as target:
        if prepare is not None:
            prepare(target.server)
        report = rashid_core.validate(target.location, options=target.options)
        return target.server.seen(), target.server.peak_in_flight(), report.findings


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)
def test_remote_data_requests_per_asset(cache_dir: Path) -> None:
    """Each remote asset costs a fixed number of requests, whatever GDAL defaults to.

    Without ``EMPTY_DIR`` each raster open lists its directory and HEADs 7 sidecars under the GIL.
    """
    pytest.importorskip("pyarrow")
    rasterio = pytest.importorskip("rasterio")
    seen, _peak, _findings = _remote_data_run(cache_dir)
    # The crawl's documents and the AGENTS.md and README.md beside them are
    # not assets.
    per_request = Counter(
        (s.method, s.path) for s in seen if not s.path.endswith(DOCUMENT_SUFFIXES)
    )
    expected: Counter[tuple[str, str]] = Counter({("GET", "/layers/thumbnail.png"): 1})
    for i in range(2):
        for name in (f"points-{i:03d}/data.parquet", f"raster-{i:03d}/data.tif"):
            # One HEAD for the size, one GET for the checksum, one for the footer or the header, and
            # for a raster, one for the last byte of its last block.
            expected[("HEAD", f"/layers/{name}")] = 1
            expected[("GET", f"/layers/{name}")] = 3 if name.endswith(".tif") else 2
        # GDAL 3.11 reads an ArcGIS raster attribute table from a .vat.dbf
        # sidecar, and offers no option to skip the lookup.
        if tuple(int(n) for n in rasterio.__gdal_version__.split(".")[:2]) >= (3, 11):
            expected[("HEAD", f"/layers/raster-{i:03d}/data.tif.vat.dbf")] = 1
    assert per_request == expected


def _asset_requests(target: scenarios.Target, budget: int | None) -> Counter[tuple[str, str, str]]:
    """The requests of rashid's own transports, without GDAL's, by kind, path, and range."""
    target.server.reset()
    options = replace(target.options, download_budget=budget)
    rashid_core.validate(target.location, options=options)
    return Counter(
        (s.method, s.path, s.headers.get("range", ""))
        for s in target.server.seen()
        if not s.path.endswith(DOCUMENT_SUFFIXES) and "GDAL" not in s.headers["user-agent"]
    )


def test_a_download_budget_costs_one_head_for_each_full_read(cache_dir: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    with scenarios.target("remote-data", "small", cache_dir=cache_dir) as target:
        plain = _asset_requests(target, None)
        within = _asset_requests(target, 10**9)
    full_reads = [path for method, path, byte_range in plain if method == "GET" and not byte_range]
    assert len(full_reads) == 5
    assert within - plain == Counter({("HEAD", path, ""): 1 for path in full_reads})
    assert plain - within == Counter()


def test_an_asset_past_the_budget_costs_a_head_and_a_small_range(cache_dir: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    with scenarios.target("remote-data", "small", cache_dir=cache_dir) as target:
        plain = _asset_requests(target, None)
        past = _asset_requests(target, 0)
    full_reads = {path for method, path, byte_range in plain if method == "GET" and not byte_range}
    empty = "/layers/thumbnail.png"  # a budget of 0 covers an empty file
    assert plain - past == Counter({("GET", path, ""): 1 for path in full_reads - {empty}})
    assert past - plain == Counter(
        {
            **{("HEAD", path, ""): 1 for path in full_reads},
            **{("GET", path, "bytes=0-15"): 1 for path in full_reads - {empty}},
        }
    )


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)
def test_a_remote_cog_cut_off_part_way_is_an_error(cache_dir: Path, tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    root = tmp_path / "catalog"
    shutil.copytree(scenarios.cached("data", "small", cache_dir=cache_dir), root)
    raster = root / "layers" / "raster-000" / "data.tif"
    raster.write_bytes(raster.read_bytes()[:-1024])
    with scenarios._remote_data(root) as target:
        findings = rashid_core.validate(target.location, options=target.options).findings
    cut = [f for f in findings if f.rule_id == "PTL-DAT-004"]
    assert [(f.object_id, f.severity) for f in cut] == [("raster-000", Severity.ERROR)]
    assert "cut short" in cut[0].message


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)
def test_a_huge_sparse_remote_raster_costs_few_requests(tmp_path: Path) -> None:
    """Its block index has 152,881 entries, and only the first lists a block."""
    pytest.importorskip("pyarrow")
    np, rasterio = pytest.importorskip("numpy"), pytest.importorskip("rasterio")
    from rashid_core.data.formats import checks, raster
    from rashid_core.data.formats._files import AssetFiles
    from rashid_core.data.reader import Locator

    shape: dict[str, Any] = {"height": 200_000, "width": 200_000, "count": 1, "dtype": "uint8"}
    tiles = {"tiled": True, "blockxsize": 512, "blockysize": 512, "SPARSE_OK": True}
    with rasterio.open(tmp_path / "a.tif", "w", **shape, **tiles) as out:
        out.write(np.ones((1, 512, 512), "uint8"), window=((0, 512), (0, 512)))
    with scenarios._remote_data(tmp_path) as target:
        located = Locator(is_remote=True, source=target.server.url("a.tif"))
        with rasterio.Env(**checks._REMOTE_GDAL), AssetFiles(located) as files:
            found = raster.check_raster("data", {}, located, files)
        gets = [seen for seen in target.server.seen() if seen.method == "GET"]
    assert not [d for d in found if "cut short" in d.message or "index" in d.message]
    assert not [d for d in found if "could not" in d.message]
    assert 1 <= len(gets) <= 4
    ranges = [seen.headers["range"].removeprefix("bytes=").split("-") for seen in gets]
    assert sum(int(last) - int(first) for first, last in ranges) < 512 * 512  # no image block


def test_remote_data_reads_in_parallel(cache_dir: Path) -> None:
    """The data pass holds several asset requests open at once.

    Only asset requests count; a serial loop over objects holds at most one. No timing to flake.
    """
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    _seen, peak, _findings = _remote_data_run(cache_dir)
    assert peak >= 2


def _data_findings(findings: list[Finding]) -> list[tuple[object, ...]]:
    return [
        (f.rule_id, f.severity, f.path, f.json_pointer, f.message)
        for f in findings
        if f.rule_id.startswith("PTL-DAT-")
    ]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)
def test_remote_data_raster_open_retries_a_throttled_request(cache_dir: Path) -> None:
    """GDAL retries a 503, so a throttling host does not make a valid COG broken.

    GDAL does not retry by default; here its first two requests per COG answer 503.
    """
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    tif = "/layers/raster-000/data.tif"
    seen, _peak, remote = _remote_data_run(cache_dir, lambda server: server.fail(tif, 2, "GDAL"))
    local = rashid_core.validate(scenarios.cached("data", "small", cache_dir=cache_dir)).findings

    assert _data_findings(remote) == _data_findings(local)
    gdal = [s for s in seen if s.path == tif and "GDAL" in s.headers.get("user-agent", "")]
    assert len(gdal) >= 3  # two refused, then the one that succeeded


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="GDAL's Schannel backend cannot check revocation for the local trustme CA certificates",
)
def test_remote_data_findings_match_local(cache_dir: Path) -> None:
    """Serving the assets over HTTPS changes no data-pass finding."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("rasterio")
    _seen, _peak, remote = _remote_data_run(cache_dir)
    local = rashid_core.validate(scenarios.cached("data", "small", cache_dir=cache_dir)).findings

    assert _data_findings(remote) == _data_findings(local)
    assert _data_findings(local)  # the scenario reports something to compare


def test_remote_small_counts(cache_dir: Path) -> None:
    counts = _steady_counts("remote", "small", cache_dir)
    assert counts["crawl.documents"] == 103
    # The crawl also GETs the 6 AGENTS.md and README.md files it follows.
    assert counts["http.gets"] == 103 + 6
    # One HEAD per asset: 2 per collection and 1 per item. The link check
    # reads the crawl's statuses and sends no HEAD of its own.
    assert counts["live.heads"] == counts["http.heads"] == 2 * 2 + 100
    assert counts["live.known_statuses"] == 109
    assert counts["live.range_probes"] == counts["live.preflights"] == 1
    assert "http.retries" not in counts
    assert "http.urllib_fallbacks" not in counts


def test_metadata_large_traced_memory_ceiling(cache_dir: Path) -> None:
    """The metadata pass over 2021 objects stays under a fixed traced peak.

    tracemalloc sees Python only; limits leave ~40% headroom; the per-object limit guards the slope.
    """
    peaks: dict[str, int] = {}
    for size in scenarios.SIZES:
        root = scenarios.cached("metadata", size, cache_dir=cache_dir)
        rashid_core.validate(root, options=rashid_core.ValidationOptions(data=False))
        # Holding pathlib's interned parts keeps the intern table, sized by earlier tests, from
        # growing in the traced window (a 3.7 MiB block unrelated to rashid).
        _parts = [path.parts for path in root.rglob("*")]
        tracemalloc.start()
        try:
            rashid_core.validate(root, options=rashid_core.ValidationOptions(data=False))
            peaks[size] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    assert peaks["large"] < 23 * 2**20
    per_object = (peaks["large"] - peaks["small"]) / (2021 - 103)
    assert per_object < 11.5 * 1024


def test_timings_cover_every_stage_of_a_url_run(cache_dir: Path) -> None:
    _trace.enable("on")
    with scenarios.target("remote", "small", cache_dir=cache_dir) as target:
        rashid_core.validate(target.location, options=target.options)
    names = [node["name"] for node in _trace.timings()]
    assert names == ["crawl", "load", "rules", "structural", "extensions", "live"]
    crawl = _trace.timings()[0]
    # The crawl's GETs ran on pool threads and still nest under the crawl.
    assert [child["name"] for child in crawl["children"]] == ["http.get"]
    assert crawl["children"][0]["calls"] == 109
