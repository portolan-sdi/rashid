"""Live-hosting pass tests, each with a fake ``Prober`` because the default one reaches the network.

``tests/integration/test_live_remote.py`` covers the real-HTTP path under the ``network`` marker.
"""

from __future__ import annotations

import re
import socket
import threading
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from urllib.request import Request

import pytest

from rashid_core import RulesConfig, ValidationOptions, _store, validate, validate_live
from rashid_core import live as live_mod
from rashid_core._href import resolve_live_base
from rashid_core._media import is_partial_read_media_type
from rashid_core._profile import profile_uri
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_CORS_EXPOSE,
    LIV_CORS_ORIGIN,
    LIV_CORS_PREFLIGHT,
    LIV_HEAD_LENGTH,
    LIV_HTTP_VERSION,
    LIV_LINK_TARGET,
    LIV_NOT_SERVED,
    LIV_OFF_HTTPS,
    LIV_RANGE,
    LIV_SELF_BASE,
    LIV_UNAVAILABLE,
    ZAR_CORS,
)
from rashid_core.live import _MAX_ZARR_PROBES, ProbeResponse, _DefaultProber
from rashid_core.model import Severity
from tests._https import HttpsServer, Route
from tests.conftest import VALID_MULTIHASH, CatalogBuilder, default_asset, mutate_json

pytestmark = pytest.mark.unit

_URL = "https://data.example.com/roads.parquet"


def _good_range(**overrides: str) -> ProbeResponse:
    headers = {
        "accept-ranges": "bytes",
        "content-length": "1",
        "access-control-allow-origin": "*",
        "access-control-expose-headers": (
            "Content-Type, Content-Length, Content-Range, Accept-Ranges, ETag"
        ),
    }
    headers.update(overrides)
    return ProbeResponse(status=206, headers=headers)


def _good_head(length: str = "1234") -> ProbeResponse:
    return ProbeResponse(status=200, headers={"content-length": length})


def _good_preflight(**overrides: str) -> ProbeResponse:
    headers = {
        "access-control-allow-origin": "*",
        "access-control-allow-methods": "GET, HEAD",
        "access-control-allow-headers": (
            "Range, If-Match, If-Modified-Since, If-None-Match, If-Unmodified-Since"
        ),
    }
    headers.update(overrides)
    return ProbeResponse(status=204, headers=headers)


class FakeProber:
    """Canned responses per probe kind, recording every call."""

    def __init__(
        self,
        range_response: ProbeResponse | None = None,
        head_response: ProbeResponse | None = None,
        preflight_response: ProbeResponse | None = None,
    ) -> None:
        self.range_response = range_response or _good_range()
        self.head_response = head_response or _good_head()
        self.preflight_response = preflight_response or _good_preflight()
        self.range_calls: list[str] = []
        self.head_calls: list[str] = []
        self.preflight_calls: list[str] = []

    def get_range(self, url: str) -> ProbeResponse:
        self.range_calls.append(url)
        return self.range_response

    def head(self, url: str) -> ProbeResponse:
        self.head_calls.append(url)
        return self.head_response

    def preflight(self, url: str) -> ProbeResponse:
        self.preflight_calls.append(url)
        return self.preflight_response


def _remote_asset(url: str = _URL, size: int = 1234) -> dict[str, object]:
    return {
        "href": url,
        "type": "application/vnd.apache.parquet",
        "roles": ["data"],
        "file:size": size,
        "file:checksum": VALID_MULTIHASH,
    }


def _graph_with_remote(catalog: CatalogBuilder, **asset_kwargs: object) -> CatalogGraph:
    catalog.collection("roads", assets={"data": _remote_asset(**asset_kwargs)})  # type: ignore[arg-type]
    return CatalogGraph.load(catalog.write())


def _ids(findings: list) -> list[str]:
    """Rule IDs, without the notes that explain a run (tested on their own)."""
    return [f.rule_id for f in findings if f.severity is not Severity.INFO]


def test_all_good_yields_no_findings(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    assert validate_live(graph, FakeProber()) == []


def test_no_remote_assets_is_single_warning(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")  # builder defaults: relative hrefs only
    findings = validate_live(CatalogGraph.load(catalog.write()), FakeProber())
    assert _ids(findings) == [LIV_UNAVAILABLE]
    assert findings[0].severity is Severity.WARNING
    assert "no absolute https asset hrefs" in findings[0].message


def test_non_206_is_range_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    prober = FakeProber(range_response=ProbeResponse(status=200, headers=_good_range().headers))
    findings = validate_live(graph, prober)
    assert LIV_RANGE in _ids(findings)
    finding = next(f for f in findings if f.rule_id == LIV_RANGE)
    # No publish base: the host may be upstream (PORTO-CORE-073), so it warns.
    assert finding.severity is Severity.WARNING
    assert "206" in finding.message
    assert "data.example.com" in finding.message


def test_missing_accept_ranges_is_range_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    prober = FakeProber(range_response=_good_range(**{"accept-ranges": ""}))
    findings = validate_live(graph, prober)
    assert LIV_RANGE in _ids(findings)
    assert "Accept-Ranges" in next(f.message for f in findings if f.rule_id == LIV_RANGE)


def test_missing_allow_origin_is_cors_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_range()
    del response.headers["access-control-allow-origin"]
    findings = validate_live(graph, FakeProber(range_response=response))
    assert LIV_CORS_ORIGIN in _ids(findings)
    finding = next(f for f in findings if f.rule_id == LIV_CORS_ORIGIN)
    assert finding.severity is Severity.WARNING


def test_any_allow_origin_value_passes(catalog: CatalogBuilder) -> None:
    # A server that echoes the probe origin permitted an arbitrary origin: pass.
    graph = _graph_with_remote(catalog)
    response = _good_range(**{"access-control-allow-origin": "https://rashid-live-probe.invalid"})
    findings = validate_live(graph, FakeProber(range_response=response))
    assert LIV_CORS_ORIGIN not in _ids(findings)


def test_missing_expose_headers_lists_the_missing(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_range(
        **{"access-control-expose-headers": "Content-Type, Content-Range, Content-Length"}
    )
    findings = validate_live(graph, FakeProber(range_response=response))
    assert LIV_CORS_EXPOSE in _ids(findings)
    message = next(f.message for f in findings if f.rule_id == LIV_CORS_EXPOSE)
    assert "ETag" in message
    assert "Accept-Ranges" in message
    assert "Content-Range" not in message  # present ones are not reported


def test_content_type_and_length_need_no_exposure(catalog: CatalogBuilder) -> None:
    # Browsers read both across origins already (PORTO-CORE-045).
    graph = _graph_with_remote(catalog)
    response = _good_range(
        **{"access-control-expose-headers": "Content-Range, Accept-Ranges, ETag"}
    )
    findings = validate_live(graph, FakeProber(range_response=response))
    assert LIV_CORS_EXPOSE not in _ids(findings)


def test_wildcard_expose_headers_passes(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_range(**{"access-control-expose-headers": "*"})
    findings = validate_live(graph, FakeProber(range_response=response))
    assert LIV_CORS_EXPOSE not in _ids(findings)


def test_preflight_allowed_methods_are_not_checked(catalog: CatalogBuilder) -> None:
    # GET and HEAD are CORS-safelisted: a browser allows them whatever the list says.
    graph = _graph_with_remote(catalog)
    prober = FakeProber(
        preflight_response=_good_preflight(**{"access-control-allow-methods": "GET, OPTIONS"})
    )
    assert validate_live(graph, prober) == []


def test_preflight_missing_range_header_is_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_preflight()
    del response.headers["access-control-allow-headers"]
    findings = validate_live(graph, FakeProber(preflight_response=response))
    assert LIV_CORS_PREFLIGHT in _ids(findings)
    assert "Range" in next(f.message for f in findings if f.rule_id == LIV_CORS_PREFLIGHT)


@pytest.mark.parametrize(
    "absent",
    ["If-Match", "If-Modified-Since", "If-None-Match", "If-Unmodified-Since"],
)
def test_preflight_missing_a_conditional_header_is_error(
    catalog: CatalogBuilder, absent: str
) -> None:
    graph = _graph_with_remote(catalog)
    kept = [
        h
        for h in ("Range", "If-Match", "If-Modified-Since", "If-None-Match", "If-Unmodified-Since")
        if h != absent
    ]
    response = _good_preflight(**{"access-control-allow-headers": ", ".join(kept)})
    findings = validate_live(graph, FakeProber(preflight_response=response))
    assert LIV_CORS_PREFLIGHT in _ids(findings)
    message = next(f.message for f in findings if f.rule_id == LIV_CORS_PREFLIGHT)
    assert absent in message
    assert "Range" not in message  # present ones are not reported


def test_wildcard_preflight_passes(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_preflight(
        **{"access-control-allow-methods": "*", "access-control-allow-headers": "*"}
    )
    findings = validate_live(graph, FakeProber(preflight_response=response))
    assert LIV_CORS_PREFLIGHT not in _ids(findings)


def test_rejected_preflight_is_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    prober = FakeProber(preflight_response=ProbeResponse(status=403, headers={}))
    findings = validate_live(graph, prober)
    assert LIV_CORS_PREFLIGHT in _ids(findings)


def test_head_missing_content_length_is_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    prober = FakeProber(head_response=ProbeResponse(status=200, headers={}))
    findings = validate_live(graph, prober)
    assert LIV_HEAD_LENGTH in _ids(findings)
    finding = next(f for f in findings if f.rule_id == LIV_HEAD_LENGTH)
    assert finding.json_pointer == "/assets/data"
    assert finding.path == "roads/collection.json"


@pytest.mark.parametrize(
    ("declared", "found"),
    [(1234.0, False), (999.0, True), (True, False), (-1.0, False)],
)
def test_a_whole_float_is_a_declared_size_and_a_boolean_is_not(
    catalog: CatalogBuilder, declared: Any, found: bool
) -> None:
    graph = _graph_with_remote(catalog, size=declared)
    findings = validate_live(graph, FakeProber(head_response=_good_head("1234")))
    assert (LIV_HEAD_LENGTH in _ids(findings)) is found


def test_head_length_mismatching_declared_size_is_error(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog, size=999)
    findings = validate_live(graph, FakeProber(head_response=_good_head("1234")))
    assert LIV_HEAD_LENGTH in _ids(findings)
    finding = next(f for f in findings if f.rule_id == LIV_HEAD_LENGTH)
    assert "999" in finding.message
    assert "1234" in finding.message
    # structured mirror of the prose, data-pass convention: expected is the
    # authoritative value (the served bytes), actual is what the object declares
    assert finding.expected == 1234
    assert finding.actual == 999


def test_head_without_declared_size_only_requires_presence(catalog: CatalogBuilder) -> None:
    asset = _remote_asset()
    del asset["file:size"]
    catalog.collection("roads", assets={"data": asset})
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, FakeProber(head_response=_good_head("777")))
    assert LIV_HEAD_LENGTH not in _ids(findings)


def test_same_host_probed_once_heads_per_asset(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={
            "data": _remote_asset("https://data.example.com/roads.parquet"),
            "pmtiles": _remote_asset("https://data.example.com/roads.pmtiles"),
        },
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    assert validate_live(graph, prober) == []
    assert len(prober.range_calls) == 1
    assert len(prober.preflight_calls) == 1
    assert len(prober.head_calls) == 2


def test_distinct_hosts_each_probed(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={
            "a": _remote_asset("https://a.example.com/x.parquet"),
            "b": _remote_asset("https://b.example.com/y.parquet"),
        },
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    assert validate_live(graph, prober) == []
    assert len(prober.range_calls) == 2
    assert len(prober.preflight_calls) == 2


def test_duplicate_url_headed_once(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={"a": _remote_asset(_URL), "b": _remote_asset(_URL)},
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    validate_live(graph, prober)
    assert len(prober.head_calls) == 1


def test_duplicate_url_still_checks_every_declared_size(catalog: CatalogBuilder) -> None:
    # Two assets share one URL but disagree on file:size, so at most one is right.
    # The HEAD is deduplicated; the check is not.
    catalog.collection(
        "roads",
        assets={
            "right": _remote_asset(_URL, size=1234),
            "wrong": _remote_asset(_URL, size=42),
        },
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber(head_response=_good_head("1234"))
    findings = validate_live(graph, prober)
    assert len(prober.head_calls) == 1
    assert _ids(findings) == [LIV_HEAD_LENGTH]
    assert findings[0].json_pointer == "/assets/wrong"


def test_upstream_hosts_are_not_probed(catalog: CatalogBuilder) -> None:
    # PORTO-CORE-073: the Data Storage MUSTs reach only the publish host, whatever the role,
    # so neither the census.gov original nor the api.example.gov export is probed.
    source = _remote_asset("https://www2.census.gov/geo/tiger/counties.zip")
    source["roles"] = ["source"]
    unroled = _remote_asset("https://api.example.gov/export.geojson")
    catalog.collection("roads", assets={"source": source, "upstream": unroled})
    catalog.self_base = "https://data.example.org/cat"
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    findings = validate_live(graph, prober, base_url="https://data.example.org/cat")
    # the remaining probes are the link-target HEADs and the metadata CORS
    # GET, all on the publish host
    calls = prober.head_calls + prober.range_calls
    assert all(u.startswith("https://data.example.org/cat/") for u in calls)
    assert prober.preflight_calls == []
    assert _ids(findings) == [LIV_UNAVAILABLE]  # no asset is probeable


def test_absolute_href_on_the_publish_host_is_probed(catalog: CatalogBuilder) -> None:
    # The mirror image of the test above: writing the catalog's own asset as an
    # absolute URL rather than a relative path does not put it out of scope.
    own = _remote_asset("https://data.example.org/cat/roads/data.parquet")
    catalog.collection("roads", assets={"data": own})
    catalog.self_base = "https://data.example.org/cat"
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    findings = validate_live(graph, prober, base_url="https://data.example.org/cat")
    assert prober.range_calls == ["https://data.example.org/cat/roads/data.parquet"]
    assert "https://data.example.org/cat/roads/data.parquet" in prober.head_calls
    assert findings == []


def test_source_role_alone_does_not_exempt_from_probing(catalog: CatalogBuilder) -> None:
    # Without base_url there is no publish host to compare against, so an absolute href
    # is probed whatever its role: the documented limit of the carve-out.
    source = _remote_asset()
    source["roles"] = ["source"]
    catalog.collection("roads", assets={"data": source})
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    validate_live(graph, prober)
    assert prober.head_calls == [_URL]


def test_probe_failure_is_warning_and_other_hosts_continue(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={
            "bad": _remote_asset("https://down.example.com/x.parquet"),
            "good": _remote_asset("https://up.example.com/y.parquet"),
        },
    )
    graph = CatalogGraph.load(catalog.write())

    class FlakyProber(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            if "down.example.com" in url:
                raise OSError("connection refused")
            return super().get_range(url)

    findings = validate_live(graph, FlakyProber())
    assert _ids(findings) == [LIV_UNAVAILABLE]
    assert findings[0].severity is Severity.WARNING
    assert "down.example.com" in findings[0].message


def test_head_failure_is_warning(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)

    class HeadlessProber(FakeProber):
        def head(self, url: str) -> ProbeResponse:
            raise OSError("timed out")

    findings = validate_live(graph, HeadlessProber())
    assert LIV_UNAVAILABLE in _ids(findings)


def test_non_https_and_relative_hrefs_are_skipped(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={
            "s3": _remote_asset("s3://bucket/x.parquet"),  # PTL-AST-002's domain
            "rel": _remote_asset("./data.parquet"),
        },
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert prober.range_calls == []
    assert _ids(findings) == [LIV_UNAVAILABLE]  # nothing probeable


def test_malformed_objects_are_skipped(catalog: CatalogBuilder) -> None:
    catalog.collection("no-assets", assets="not-a-dict")
    catalog.collection("bad-asset", assets={"data": "not-a-dict"})
    catalog.collection("bad-href", assets={"data": {"href": 12345}})
    catalog.collection("broken")
    root = catalog.write()
    (root / "broken" / "collection.json").write_text("{ broken", encoding="utf-8")
    graph = CatalogGraph.load(root)
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert prober.range_calls == []  # none of it is probeable
    assert _ids(findings) == [LIV_UNAVAILABLE]


def test_runner_wires_live_pass(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset()})
    root = catalog.write()
    prober = FakeProber(range_response=ProbeResponse(status=200, headers={}))
    report = validate(root, options=ValidationOptions(live=True, live_prober=prober))
    assert any(f.rule_id == LIV_RANGE for f in report.findings)


def test_live_off_by_default(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset()})
    root = catalog.write()
    prober = FakeProber()
    validate(root, options=ValidationOptions(live_prober=prober))
    assert prober.range_calls == []


def test_disabling_every_live_check_skips_pass(catalog: CatalogBuilder) -> None:
    """The pass is skipped only when every check it can emit is disabled.

    ``PTL-ZAR-003`` probes a Zarr store's cross-origin policy from this pass, so it is in the set.
    """
    catalog.collection("roads", assets={"data": _remote_asset()})
    root = catalog.write()
    prober = FakeProber()
    config = RulesConfig(
        disabled=frozenset(
            {
                LIV_RANGE,
                LIV_HEAD_LENGTH,
                LIV_HTTP_VERSION,
                LIV_CORS_ORIGIN,
                LIV_CORS_EXPOSE,
                LIV_CORS_PREFLIGHT,
                LIV_LINK_TARGET,
                LIV_SELF_BASE,
                LIV_OFF_HTTPS,
                LIV_NOT_SERVED,
                ZAR_CORS,
            }
        )
    )
    report = validate(root, options=ValidationOptions(config=config, live=True, live_prober=prober))
    assert prober.range_calls == []
    assert all(not f.rule_id.startswith("PTL-LIV") for f in report.findings)


def test_disabling_one_liv_rule_silences_only_it(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset()})
    root = catalog.write()
    prober = FakeProber(
        range_response=ProbeResponse(status=200, headers={}),
        preflight_response=ProbeResponse(status=403, headers={}),
    )
    report = validate(
        root,
        options=ValidationOptions(
            config=RulesConfig(disabled=frozenset({LIV_RANGE})), live=True, live_prober=prober
        ),
    )
    ids = {f.rule_id for f in report.findings}
    assert LIV_RANGE not in ids
    assert LIV_CORS_PREFLIGHT in ids


# --- base_url: probing relative hrefs against the publish URL ----------------


def _graph_with_relative(catalog: CatalogBuilder) -> CatalogGraph:
    """The builder's default collection asset href is relative (./data.parquet)."""
    catalog.collection("roads")
    return CatalogGraph.load(catalog.write())


def test_base_url_makes_relative_hrefs_probeable(catalog: CatalogBuilder) -> None:
    graph = _graph_with_relative(catalog)
    prober = FakeProber()
    findings = validate_live(graph, prober, base_url="https://data.example.org/cat")
    assert LIV_UNAVAILABLE not in _ids(findings)
    # every relative asset (data + thumbnail) resolves under the publish base
    assert "https://data.example.org/cat/roads/data.parquet" in prober.head_calls
    assert all(u.startswith("https://data.example.org/cat/") for u in prober.head_calls)


def test_base_url_trailing_slash_is_normalized(catalog: CatalogBuilder) -> None:
    graph = _graph_with_relative(catalog)
    prober = FakeProber()
    validate_live(graph, prober, base_url="https://data.example.org/cat/")
    assert "https://data.example.org/cat/roads/data.parquet" in prober.head_calls
    assert not any("//cat//" in u or u.endswith("//") for u in prober.head_calls)


def test_base_url_probes_nested_items(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads")
    collection.item("seg1")
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    validate_live(graph, prober, base_url="https://data.example.org/cat")
    assert any(
        url.startswith("https://data.example.org/cat/roads/seg1/") for url in prober.head_calls
    )


def test_base_url_skips_hrefs_escaping_the_tree(catalog: CatalogBuilder) -> None:
    asset = {
        "href": "../../outside.parquet",
        "type": "application/vnd.apache.parquet",
        "roles": ["data"],
    }
    catalog.collection("roads", assets={"data": asset})
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    findings = validate_live(graph, prober, base_url="https://data.example.org/cat")
    assert not any(u.endswith("outside.parquet") for u in prober.range_calls)
    assert not any(u.endswith("outside.parquet") for u in prober.head_calls)
    assert LIV_UNAVAILABLE in _ids(findings)  # no asset probeable after the skip


def test_non_https_base_url_is_rejected(catalog: CatalogBuilder) -> None:
    graph = _graph_with_relative(catalog)
    with pytest.raises(ValueError, match="https"):
        validate_live(graph, FakeProber(), base_url="http://data.example.org/cat")


def test_without_base_url_relative_hrefs_stay_skipped(catalog: CatalogBuilder) -> None:
    """Regression guard: no base_url means byte-identical legacy behavior."""
    graph = _graph_with_relative(catalog)
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert prober.head_calls == []
    assert _ids(findings) == [LIV_UNAVAILABLE]


def test_relative_hrefs_probe_the_publish_host_only(catalog: CatalogBuilder) -> None:
    # data.example.com is a second host the catalog cites but does not publish
    # under, so the probe set is the publish host alone (PORTO-CORE-073).
    catalog.collection("roads")  # relative ./data.parquet
    catalog.collection("rails", assets={"data": _remote_asset()})  # absolute _URL
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    validate_live(graph, prober, base_url="https://data.example.org/cat")
    hosts = {u.split("/")[2] for u in prober.range_calls}
    assert hosts == {"data.example.org"}


def test_the_metadata_rules_know_the_live_base_url(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={"me": {**default_asset(), "href": "https://pub.example/c/roads/collection.json"}},
    )
    options = ValidationOptions(data=False, live_base_url="https://pub.example/c")
    report = validate(catalog.write(), options=options)
    assert "self-referencing" in " ".join(f.message for f in report.findings)


def test_runner_threads_live_base_url(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    prober = FakeProber()
    validate(
        root,
        options=ValidationOptions(
            structural=False,
            live=True,
            live_prober=prober,
            live_base_url="https://data.example.org/cat",
        ),
    )
    assert "https://data.example.org/cat/roads/data.parquet" in prober.head_calls


# --- base_url: every link target must exist on the publish host ---------------
# Guards an upload of assets without the nested catalog.json and items, where links answer 404.

_BASE = "https://data.example.org/cat"


class StatusProber(FakeProber):
    """A fake whose HEAD answers per URL: 200 unless ``statuses`` says otherwise."""

    def __init__(self, statuses: dict[str, int] | None = None) -> None:
        super().__init__()
        self.statuses = statuses or {}

    def head(self, url: str) -> ProbeResponse:
        self.head_calls.append(url)
        status = self.statuses.get(url, 200)
        return ProbeResponse(status=status, headers={"content-length": "1234"})


def _nested_tree(catalog: CatalogBuilder) -> CatalogGraph:
    """root -> sector catalog -> roads collection -> two items, all relative links."""
    sector = catalog.subcatalog("sector-1")
    roads = sector.collection("roads")
    roads.item("seg1")
    roads.item("seg2")
    return CatalogGraph.load(catalog.write())


@pytest.mark.parametrize(
    ("href", "url"),
    [
        ("./docs/", "docs/"),
        ("./docs/.", "docs/"),
        ("./docs/a/..", "docs/"),
        ("./docs//a.md", "docs//a.md"),
        ("./docs/../a.md?v=1", "a.md?v=1"),
        ("./roads/./a.md", "roads/a.md"),
    ],
)
def test_a_link_is_asked_as_it_is_written(catalog: CatalogBuilder, href: str, url: str) -> None:
    """A host can serve ``docs/`` and answer 404 for ``docs``."""
    root = catalog.write()
    mutate_json(
        root / "catalog.json", lambda data: data["links"].append({"rel": "about", "href": href})
    )
    prober = StatusProber()
    validate_live(CatalogGraph.load(root), prober, base_url=_BASE)
    assert f"{_BASE}/{url}" in prober.head_calls


def _link_findings(findings: list) -> list:
    return [f for f in findings if f.rule_id == LIV_LINK_TARGET]


def _link_index(graph: CatalogGraph, path: str, rel: str, href: str) -> int:
    """The index of the ``rel`` link to ``href`` in the links array of ``path``."""
    node = graph.nodes[PurePosixPath(path)]
    for index, link in enumerate(node.data["links"]):
        if link["rel"] == rel and link["href"] == href:
            return index
    raise AssertionError(f"{path} has no {rel} link to {href}")


def test_complete_published_tree_has_no_link_findings(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    prober = StatusProber()
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _link_findings(findings) == []
    # the documents behind child, item, parent, root, agents, describedby all got a HEAD
    for rel in (
        "catalog.json",
        "sector-1/catalog.json",
        "sector-1/roads/collection.json",
        "sector-1/roads/seg1/seg1.json",
        "sector-1/roads/seg2/seg2.json",
        "sector-1/roads/AGENTS.md",
        "sector-1/roads/README.md",
    ):
        assert f"{_BASE}/{rel}" in prober.head_calls


def test_missing_nested_catalog_is_one_error_on_the_child_link(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    missing = f"{_BASE}/sector-1/catalog.json"
    findings = validate_live(graph, StatusProber({missing: 404}), base_url=_BASE)
    (finding,) = _link_findings(findings)
    assert finding.severity is Severity.ERROR
    assert finding.path == "catalog.json"  # the document that links to the missing one
    assert finding.object_id == "root"
    index = _link_index(graph, "catalog.json", "child", "./sector-1/catalog.json")
    assert finding.json_pointer == f"/links/{index}/href"
    assert "rel:'child'" in finding.message
    assert "404" in finding.message
    assert missing in finding.message
    assert finding.actual == 404


def test_missing_item_document_is_an_error_on_the_item_link(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    missing = f"{_BASE}/sector-1/roads/seg2/seg2.json"
    findings = validate_live(graph, StatusProber({missing: 404}), base_url=_BASE)
    (finding,) = _link_findings(findings)
    assert finding.path == "sector-1/roads/collection.json"
    index = _link_index(graph, "sector-1/roads/collection.json", "item", "./seg2/seg2.json")
    assert finding.json_pointer == f"/links/{index}/href"
    assert "rel:'item'" in finding.message


def test_url_named_by_many_links_is_probed_once_and_reported_once(
    catalog: CatalogBuilder,
) -> None:
    # collection.json is the target of five links: one URL, one HEAD, and one finding
    # against the first link in path order, the catalog's child link.
    graph = _nested_tree(catalog)
    url = f"{_BASE}/sector-1/roads/collection.json"
    prober = StatusProber({url: 404})
    findings = validate_live(graph, prober, base_url=_BASE)
    assert prober.head_calls.count(url) == 1
    (finding,) = _link_findings(findings)
    assert finding.path == "sector-1/catalog.json"
    assert "rel:'child'" in finding.message


def test_root_link_from_every_object_is_probed_once(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    prober = StatusProber()
    validate_live(graph, prober, base_url=_BASE)
    assert prober.head_calls.count(f"{_BASE}/catalog.json") == 1


def test_link_on_another_host_is_not_judged_by_the_publish_rules(catalog: CatalogBuilder) -> None:
    # PORTO-CORE-073: the publish host must serve its links, an upstream server need not.
    catalog.collection(
        "roads",
        links=[
            {"rel": "root", "href": "../catalog.json", "type": "application/json"},
            {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
            {"rel": "license", "href": "https://spdx.org/licenses/CC-BY-4.0.html"},
            {"rel": "via", "href": "https://upstream.example.gov/source.json"},
        ],
    )
    graph = CatalogGraph.load(catalog.write())
    prober = StatusProber({"https://spdx.org/licenses/CC-BY-4.0.html": 404})
    findings = validate_live(graph, prober, base_url=_BASE)
    assert all(u.startswith(f"{_BASE}/") for u in prober.head_calls)
    assert _link_findings(findings) == []


def test_absolute_link_on_the_publish_host_is_probed_as_declared(
    catalog: CatalogBuilder,
) -> None:
    root = CatalogBuilder(
        catalog.root,
        links=[
            {"rel": "self", "href": f"{_BASE}/catalog.json", "type": "application/json"},
            {"rel": "root", "href": "./catalog.json", "type": "application/json"},
        ],
    )
    graph = CatalogGraph.load(root.write())
    prober = StatusProber({f"{_BASE}/catalog.json": 404})
    findings = validate_live(graph, prober, base_url=_BASE)
    assert prober.head_calls == [f"{_BASE}/catalog.json"]
    (finding,) = _link_findings(findings)
    assert "rel:'self'" in finding.message  # the first link naming the URL


def test_without_base_url_no_link_is_probed(catalog: CatalogBuilder) -> None:
    """No base_url means an asset-only pass."""
    catalog.subcatalog("sector-1").collection("roads", assets={"data": _remote_asset()})
    graph = CatalogGraph.load(catalog.write())
    prober = StatusProber()
    findings = validate_live(graph, prober)
    assert prober.head_calls == [_URL]
    assert findings == []


def test_link_findings_follow_sorted_url_order(catalog: CatalogBuilder) -> None:
    """The HEADs after a host's first one run in parallel, in any order.

    Findings follow sorted URL order, not finish order, and each URL is asked once.
    """
    graph = _nested_tree(catalog)
    asset_urls = {
        t.url for targets in live_mod._targets_by_host(graph, _BASE).values() for t in targets
    }
    base, _named = resolve_live_base(_BASE, graph.base_url, graph.published_base())
    assert base is not None
    link_urls = [t.url for t in live_mod._link_targets(graph, base)]
    assert link_urls == sorted(link_urls)
    assert len(link_urls) > 2
    prober = StatusProber(dict.fromkeys(link_urls, 404))

    findings = validate_live(graph, prober, base_url=_BASE)

    link_calls = [u for u in prober.head_calls if u not in asset_urls]
    assert link_calls[0] == link_urls[0]
    assert sorted(link_calls) == link_urls
    reported = [
        match[1]
        for f in _link_findings(findings)
        if (match := re.search(r"HEAD (\S+) returned", f.message))
    ]
    assert reported == link_urls


def test_link_target_shared_with_an_asset_is_headed_once(catalog: CatalogBuilder) -> None:
    # A relative rel:'pmtiles' link names the same file as the pmtiles asset.
    pmtiles = {"href": "./tiles.pmtiles", "type": "application/vnd.pmtiles", "roles": ["data"]}
    catalog.collection(
        "roads",
        assets={"data": pmtiles},
        links=[
            {"rel": "root", "href": "../catalog.json", "type": "application/json"},
            {"rel": "parent", "href": "../catalog.json", "type": "application/json"},
            {"rel": "pmtiles", "href": "./tiles.pmtiles", "type": "application/vnd.pmtiles"},
        ],
    )
    graph = CatalogGraph.load(catalog.write())
    prober = StatusProber()
    validate_live(graph, prober, base_url=_BASE)
    assert prober.head_calls.count(f"{_BASE}/roads/tiles.pmtiles") == 1


def test_head_405_is_reported_not_retried_as_get(catalog: CatalogBuilder) -> None:
    # PORTO-CORE-086 requires every metadata file to allow HEAD, so a 405 is
    # the finding, not a cue to fall back to GET.
    graph = _nested_tree(catalog)
    url = f"{_BASE}/sector-1/catalog.json"
    prober = StatusProber({url: 405})
    findings = validate_live(graph, prober, base_url=_BASE)
    (finding,) = _link_findings(findings)
    assert "405" in finding.message
    assert prober.range_calls == [f"{_BASE}/sector-1/roads/data.parquet"]  # no extra GET


def test_unreachable_publish_host_degrades_to_a_warning(catalog: CatalogBuilder) -> None:
    # A catalog with no assets: the link probes are the first to touch the host.
    catalog.self_base = _BASE
    graph = CatalogGraph.load(catalog.write())

    class DeadProber(StatusProber):
        def head(self, url: str) -> ProbeResponse:
            self.head_calls.append(url)
            raise OSError("connection refused")

    prober = DeadProber()
    findings = validate_live(graph, prober, base_url=_BASE)
    assert len(prober.head_calls) == 1  # not hammered after the first failure
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_UNAVAILABLE]  # no assets; host down
    assert "data.example.org" in findings[1].message
    assert all(f.severity is Severity.WARNING for f in findings)


def test_host_dead_for_assets_is_not_asked_about_links(catalog: CatalogBuilder) -> None:
    catalog.self_base = _BASE
    graph = _nested_tree(catalog)

    class DeadProber(StatusProber):
        def get_range(self, url: str) -> ProbeResponse:
            raise OSError("connection refused")

    prober = DeadProber()
    findings = validate_live(graph, prober, base_url=_BASE)
    assert prober.head_calls == []
    assert _ids(findings) == [LIV_UNAVAILABLE]  # reported once, by the asset probes


def test_unparseable_document_contributes_no_link_probes(catalog: CatalogBuilder) -> None:
    catalog.subcatalog("broken")
    root = catalog.write()
    (root / "broken" / "catalog.json").write_text("{ broken", encoding="utf-8")
    graph = CatalogGraph.load(root)
    prober = StatusProber({f"{_BASE}/broken/catalog.json": 404})
    findings = validate_live(graph, prober, base_url=_BASE)
    # the root's child link still names the broken document, and that HEAD fails
    (finding,) = _link_findings(findings)
    assert finding.path == "catalog.json"
    assert not any(
        u.startswith(f"{_BASE}/broken/") and u != f"{_BASE}/broken/catalog.json"
        for u in prober.head_calls
    )


def test_runner_reports_missing_link_targets(catalog: CatalogBuilder) -> None:
    catalog.subcatalog("sector-1").collection("roads")
    root = catalog.write()
    prober = StatusProber({f"{_BASE}/sector-1/catalog.json": 404})
    report = validate(
        root,
        options=ValidationOptions(
            structural=False, live=True, live_prober=prober, live_base_url=_BASE
        ),
    )
    assert [f.rule_id for f in report.findings if f.rule_id == LIV_LINK_TARGET] == [LIV_LINK_TARGET]
    assert not report.passed


def test_disabling_link_target_rule_silences_it(catalog: CatalogBuilder) -> None:
    catalog.subcatalog("sector-1").collection("roads")
    root = catalog.write()
    prober = StatusProber({f"{_BASE}/sector-1/catalog.json": 404})
    report = validate(
        root,
        options=ValidationOptions(
            structural=False,
            config=RulesConfig(disabled=frozenset({LIV_LINK_TARGET})),
            live=True,
            live_prober=prober,
            live_base_url=_BASE,
        ),
    )
    assert LIV_LINK_TARGET not in {f.rule_id for f in report.findings}


# --- the root self link as the publish base (PORTO-CORE-081) -----------------
# It names the base, so no --live-base-url is needed; when the caller names one, they must agree.


def _self_linked_tree(catalog: CatalogBuilder, self_href: str = f"{_BASE}/catalog.json") -> Path:
    sector = catalog.subcatalog("sector-1")
    sector.collection("roads").item("seg1")
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append({"rel": "self", "href": self_href, "type": "application/json"}),
    )
    return root


def test_self_link_supplies_the_base_when_none_is_given(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    prober = StatusProber()
    findings = validate_live(graph, prober)
    assert LIV_UNAVAILABLE not in _ids(findings)
    # relative assets and link targets both resolve under the self link's base
    assert f"{_BASE}/sector-1/roads/data.parquet" in prober.head_calls
    assert f"{_BASE}/sector-1/roads/seg1/seg1.json" in prober.head_calls
    assert all(u.startswith(f"{_BASE}/") for u in prober.head_calls)


def test_self_link_base_reports_missing_documents(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    missing = f"{_BASE}/sector-1/catalog.json"
    findings = validate_live(graph, StatusProber({missing: 404}))
    [finding] = _link_findings(findings)
    assert finding.path == "catalog.json"
    assert missing in finding.message


def test_self_link_base_alone_raises_no_self_base_finding(catalog: CatalogBuilder) -> None:
    """With no caller base there is nothing to compare the self link against."""
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    findings = validate_live(graph, StatusProber())
    assert LIV_SELF_BASE not in _ids(findings)


@pytest.mark.parametrize(
    "href",
    [
        None,
        "./catalog.json",
        "/cat/",
        "//data.example.org/cat/catalog.json",
        "https:///catalog.json",
        "https://:443/",
        "https://data.example.org:99999/",
        "https://[broken/catalog.json",
    ],
)
def test_a_root_without_an_absolute_self_link_warns(
    catalog: CatalogBuilder, href: str | None
) -> None:
    root = catalog.write()
    if href is not None:
        link = {"rel": "self", "href": href, "type": "application/json"}
        mutate_json(root / "catalog.json", lambda d: d["links"].append(link))
    findings = validate_live(CatalogGraph.load(root), StatusProber(), base_url=_BASE)
    (finding,) = [f for f in findings if f.rule_id == LIV_SELF_BASE]
    assert finding.severity is Severity.WARNING
    assert (finding.path, finding.json_pointer) == ("catalog.json", "/links")
    assert finding.message == (
        f"root catalog has no absolute self link, but it is published under {_BASE}/"
    )


@pytest.mark.parametrize("first", ["/cat/catalog.json", "//old.example.org/catalog.json"])
def test_a_reference_without_a_host_is_not_the_self_link(
    catalog: CatalogBuilder, first: str
) -> None:
    catalog.self_base = _BASE
    root = catalog.write()
    link = {"rel": "self", "href": first, "type": "application/json"}
    mutate_json(root / "catalog.json", lambda d: d["links"].insert(0, link))
    findings = validate_live(CatalogGraph.load(root), StatusProber(), base_url=_BASE)
    assert LIV_SELF_BASE not in _ids(findings)


@pytest.mark.parametrize(
    ("version", "warns"),
    [("v0.1.0", False), ("v0.1.1", False), ("v0.1.2", False), ("v0.2.0", True)],
)
def test_a_profile_that_forbids_the_self_link_gives_no_absent_link_warning(
    catalog: CatalogBuilder, version: str, *, warns: bool
) -> None:
    root = catalog.write()
    mutate_json(root / "catalog.json", lambda d: d.update(stac_extensions=[profile_uri(version)]))
    findings = validate_live(CatalogGraph.load(root), StatusProber(), base_url=_BASE)
    assert (LIV_SELF_BASE in _ids(findings)) is warns


@pytest.mark.parametrize("names", [("%c3%a9", "é"), ("é", "%c3%a9")])
def test_the_case_of_a_percent_escape_is_no_mismatch(
    catalog: CatalogBuilder, names: tuple[str, str]
) -> None:
    base, linked = (f"https://data.example.org/{name}" for name in names)
    catalog.self_base = linked
    findings = validate_live(CatalogGraph.load(catalog.write()), StatusProber(), base_url=base)
    assert LIV_SELF_BASE not in _ids(findings)


def test_the_suggested_self_link_clears_the_finding(catalog: CatalogBuilder) -> None:
    base = "https://data.example.org/my catalog/é[1]/"
    root = catalog.write()
    findings = validate_live(CatalogGraph.load(root), StatusProber(), base_url=base)
    (finding,) = [f for f in findings if f.rule_id == LIV_SELF_BASE]
    href = "https://data.example.org/my%20catalog/%C3%A9%5B1%5D/catalog.json"
    assert finding.fix_hint == f"set the root self link to {href}"
    link = {"rel": "self", "href": href, "type": "application/json"}
    mutate_json(root / "catalog.json", lambda d: d["links"].append(link))
    findings = validate_live(CatalogGraph.load(root), StatusProber(), base_url=base)
    assert LIV_SELF_BASE not in _ids(findings)


def test_a_self_link_that_has_no_utf_8_form_is_a_mismatch(catalog: CatalogBuilder) -> None:
    catalog.self_base = "https://data.example.org/\ud800"
    findings = validate_live(CatalogGraph.load(catalog.write()), StatusProber(), base_url=_BASE)
    assert _ids(findings).count(LIV_SELF_BASE) == 1


def _self_base_findings(catalog: CatalogBuilder, *hrefs: str) -> tuple[CatalogGraph, list[Any]]:
    root = catalog.write()
    links = [{"rel": "self", "href": href, "type": "application/json"} for href in hrefs]
    mutate_json(root / "catalog.json", lambda d: d["links"].extend(links))
    graph = CatalogGraph.load(root)
    findings = validate_live(graph, StatusProber(), base_url=_BASE)
    return graph, [f for f in findings if f.rule_id == LIV_SELF_BASE]


def test_the_self_base_finding_points_to_the_link_that_gives_the_base(
    catalog: CatalogBuilder,
) -> None:
    hrefs = ("https://old.example.org/", "https://old.example.org/catalog.json")
    graph, (finding,) = _self_base_findings(catalog, *hrefs)
    assert (
        finding.json_pointer
        == f"/links/{_link_index(graph, 'catalog.json', 'self', hrefs[1])}/href"
    )


@pytest.mark.parametrize("href", [f"{_BASE}/", _BASE, f"{_BASE}/index.json", f"{_BASE}/?f=json"])
def test_a_self_link_to_the_directory_of_the_base_is_quiet(
    catalog: CatalogBuilder, href: str
) -> None:
    _graph, findings = _self_base_findings(catalog, href)
    assert findings == []


@pytest.mark.parametrize(
    "href",
    [
        "https://old.example.org/cat/",
        "https://old.example.org/cat",
        "https://old.example.org",
        "https://old.example.org/cat/index.json",
        f"{_BASE}/other/",
    ],
)
def test_a_self_link_to_another_directory_is_a_mismatch(catalog: CatalogBuilder, href: str) -> None:
    graph, (finding,) = _self_base_findings(catalog, href)
    assert finding.severity is Severity.WARNING
    assert finding.json_pointer == f"/links/{_link_index(graph, 'catalog.json', 'self', href)}/href"
    assert finding.message == (
        f"root self link places the catalog under {href} but it is published under {_BASE}/"
    )


@pytest.mark.parametrize("right", [f"{_BASE}/", f"{_BASE}/catalog.json"])
@pytest.mark.parametrize(
    "wrong", ["https://old.example.org/", "https://old.example.org/catalog.json"]
)
def test_one_self_link_that_gives_the_base_is_enough_in_any_order(
    catalog: CatalogBuilder, right: str, wrong: str
) -> None:
    for hrefs in ((right, wrong), (wrong, right)):
        assert _self_base_findings(catalog, *hrefs)[1] == []


def test_caller_base_wins_over_the_self_link(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    prober = StatusProber()
    validate_live(graph, prober, base_url="https://mirror.example.net/copy")
    assert all(u.startswith("https://mirror.example.net/copy/") for u in prober.head_calls)


def test_self_link_disagreeing_with_the_base_is_reported(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    findings = validate_live(graph, StatusProber(), base_url="https://mirror.example.net/copy/")
    [finding] = [f for f in findings if f.rule_id == LIV_SELF_BASE]
    assert finding.severity is Severity.WARNING
    assert finding.path == "catalog.json"
    assert (
        finding.json_pointer
        == f"/links/{_link_index(graph, 'catalog.json', 'self', f'{_BASE}/catalog.json')}/href"
    )
    assert finding.expected == "https://mirror.example.net/copy/"
    assert finding.actual == f"{_BASE}/"
    assert "https://mirror.example.net/copy/catalog.json" in (finding.fix_hint or "")


def test_self_link_agreeing_with_the_base_is_silent(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog))
    for given in (_BASE, f"{_BASE}/"):
        findings = validate_live(graph, StatusProber(), base_url=given)
        assert LIV_SELF_BASE not in _ids(findings)


@pytest.mark.parametrize(
    "spelling",
    [
        "https://DATA.example.org/cat/catalog.json",
        "https://data.example.org:443/cat/catalog.json",
        "https://data.example.org/cat/./catalog.json",
        "HTTPS://data.example.org/cat/catalog.json",
    ],
)
def test_self_link_spellings_of_the_base_are_not_disagreements(
    catalog: CatalogBuilder, spelling: str
) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog, self_href=spelling))
    findings = validate_live(graph, StatusProber(), base_url=_BASE)
    assert LIV_SELF_BASE not in _ids(findings)


def test_self_base_pointer_names_the_absolute_self_link(catalog: CatalogBuilder) -> None:
    """A relative self link ahead of the absolute one must not steal the pointer."""
    catalog.collection("roads")
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].extend(
            [
                {"rel": "self", "href": "./catalog.json"},
                {"rel": "self", "href": "https://old.example.org/cat/catalog.json"},
            ]
        ),
    )
    graph = CatalogGraph.load(root)
    [finding] = [
        f
        for f in validate_live(graph, StatusProber(), base_url=_BASE)
        if f.rule_id == LIV_SELF_BASE
    ]
    index = _link_index(graph, "catalog.json", "self", "https://old.example.org/cat/catalog.json")
    assert finding.json_pointer == f"/links/{index}/href"


def test_self_link_with_a_lone_surrogate_is_not_a_base(catalog: CatalogBuilder) -> None:
    root = _self_linked_tree(catalog, "https://example.org/\ud800/catalog.json")
    prober = FakeProber()
    validate(root, options=ValidationOptions(live=True, live_prober=prober, data=False))
    assert prober.head_calls == []


def test_self_link_without_a_host_is_ignored_not_fatal(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog, self_href="https://catalog.json"))
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert LIV_UNAVAILABLE in _ids(findings)
    assert prober.head_calls == []


def test_relative_asset_hrefs_are_percent_encoded_for_the_wire(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": {"href": "./my file.parquet", "roles": ["data"]}})
    graph = CatalogGraph.load(catalog.write())
    prober = StatusProber()
    validate_live(graph, prober, base_url=_BASE)
    assert f"{_BASE}/roads/my%20file.parquet" in prober.head_calls


def test_relative_self_link_is_not_a_base(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(_self_linked_tree(catalog, self_href="./catalog.json"))
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert LIV_UNAVAILABLE in _ids(findings)
    assert prober.head_calls == []


def test_http_self_link_is_not_probed(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(
        _self_linked_tree(catalog, self_href="http://data.example.org/cat/catalog.json")
    )
    prober = FakeProber()
    findings = validate_live(graph, prober)
    assert LIV_UNAVAILABLE in _ids(findings)
    assert prober.head_calls == []


def test_no_base_hint_names_the_self_link(catalog: CatalogBuilder) -> None:
    graph = _graph_with_relative(catalog)
    [finding] = validate_live(graph, FakeProber())
    assert finding.rule_id == LIV_UNAVAILABLE
    assert "self link" in finding.message


def test_graph_base_url_is_used_when_no_base_is_passed(catalog: CatalogBuilder) -> None:
    """URL mode records the base on the graph; the pass picks it up."""
    graph = _nested_tree(catalog)
    graph.base_url = _BASE
    prober = StatusProber()
    findings = validate_live(graph, prober)
    assert LIV_UNAVAILABLE not in _ids(findings)
    assert f"{_BASE}/sector-1/roads/seg1/seg1.json" in prober.head_calls


def test_known_statuses_replace_link_heads(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    known = {f"{_BASE}/sector-1/catalog.json": 404, f"{_BASE}/sector-1/roads/collection.json": 200}
    prober = StatusProber()
    findings = validate_live(graph, prober, base_url=_BASE, known_statuses=known)
    [finding] = _link_findings(findings)
    assert f"{_BASE}/sector-1/catalog.json" in finding.message
    assert finding.actual == 404
    # neither known URL was asked again; the rest still were
    assert f"{_BASE}/sector-1/catalog.json" not in prober.head_calls
    assert f"{_BASE}/sector-1/roads/collection.json" not in prober.head_calls
    assert f"{_BASE}/sector-1/roads/seg1/seg1.json" in prober.head_calls


def test_known_status_does_not_stand_in_for_an_asset_head(catalog: CatalogBuilder) -> None:
    """A known status carries no Content-Length, so the asset check fetches its own."""
    graph = _graph_with_relative(catalog)
    asset = f"{_BASE}/roads/data.parquet"
    prober = StatusProber()
    findings = validate_live(graph, prober, base_url=_BASE, known_statuses={asset: 200})
    assert asset in prober.head_calls
    assert not any(f.rule_id == LIV_HEAD_LENGTH and "'data'" in f.message for f in findings)


def test_runner_reports_self_base_and_it_can_be_disabled(catalog: CatalogBuilder) -> None:
    root = _self_linked_tree(catalog)
    other = "https://mirror.example.net/copy"
    report = validate(
        root,
        options=ValidationOptions(
            live=True, live_prober=StatusProber(), live_base_url=other, data=False
        ),
    )
    [finding] = [f for f in report.findings if f.rule_id == LIV_SELF_BASE]
    assert finding.severity is Severity.WARNING  # a SHOULD: warns, does not fail the run
    report = validate(
        root,
        options=ValidationOptions(
            config=RulesConfig(disabled=frozenset({LIV_SELF_BASE})),
            live=True,
            live_prober=StatusProber(),
            live_base_url=other,
            data=False,
        ),
    )
    assert LIV_SELF_BASE not in {f.rule_id for f in report.findings}


# --- the default prober's outgoing request headers: real _DefaultProber, recording opener ---
# Its HEAD goes to obstore first, so _record makes obstore fail and the HEAD falls back.


class _RecordedResponse:
    """The bare surface ``_request`` reads off an opened response."""

    status = 200
    headers: ClassVar[dict[str, str]] = {}

    def __enter__(self) -> _RecordedResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def _recorder(requests: list[Request]) -> Any:
    def fake_open(request: Request, *, timeout: float) -> _RecordedResponse:  # noqa: ARG001 - network opener signature
        requests.append(request)
        return _RecordedResponse()

    return fake_open


def _store_fails(url: str) -> int:
    raise _store.StoreError(f"HEAD {url} returned 404", 404)


def _record(monkeypatch: pytest.MonkeyPatch, probe: str) -> Request:
    """Run one probe kind against a recording opener and return its Request."""
    requests: list[Request] = []
    monkeypatch.setattr(_store._probe_opener(), "open", _recorder(requests))
    monkeypatch.setattr(_store, "head", _store_fails)
    getattr(_DefaultProber(), probe)(_URL)
    (request,) = requests
    return request


# urllib capitalizes header names, so the stored key is 'User-agent'.
_AGENT_PATTERN = re.compile(r"^rashid/\S+ \(\+https://github\.com/portolan-sdi/rashid\)$")


@pytest.mark.parametrize("probe", ["get_range", "head", "preflight"])
def test_every_probe_sends_a_named_user_agent(monkeypatch: pytest.MonkeyPatch, probe: str) -> None:
    agent = _record(monkeypatch, probe).get_header("User-agent")
    assert agent is not None, f"{probe} sent no User-Agent"
    assert _AGENT_PATTERN.match(agent), agent
    assert "Python-urllib" not in agent


@pytest.mark.parametrize("probe", ["get_range", "head", "preflight"])
def test_user_agent_carries_the_installed_version(
    monkeypatch: pytest.MonkeyPatch, probe: str
) -> None:
    agent = _record(monkeypatch, probe).get_header("User-agent")
    assert agent == f"rashid/{version('rashid-core')} (+https://github.com/portolan-sdi/rashid)"


def test_user_agent_does_not_displace_the_probe_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    ranged = _record(monkeypatch, "get_range")
    assert ranged.get_header("Range") == "bytes=0-0"
    assert ranged.get_header("Origin") is not None

    preflight = _record(monkeypatch, "preflight")
    assert preflight.get_header("Access-control-request-method") == "GET"
    assert preflight.get_header("Access-control-request-headers") == (
        "Range, If-Match, If-Modified-Since, If-None-Match, If-Unmodified-Since"
    )


# --- the default prober's HEAD: obstore first, urllib for what it drops -----


def test_default_head_reads_the_size_through_obstore(https_server: HttpsServer) -> None:
    https_server.routes["/x.parquet"] = Route(body=b"abcdef")

    response = _DefaultProber().head(https_server.url("x.parquet"))

    assert response == ProbeResponse(status=200, headers={"content-length": "6"})
    (seen,) = https_server.seen
    assert seen.method == "HEAD"
    assert _AGENT_PATTERN.match(seen.headers["user-agent"])


@pytest.mark.parametrize(
    "failure",
    [
        _store.StoreError("HEAD returned 404", 404),
        _store.StoreError("HEAD returned no Content-Length", refused=True),
        _store.StoreError("redirect to a non-https URL refused", refused=True),
    ],
    ids=["status", "no-content-length", "redirect-off-https"],
)
def test_default_head_falls_back_to_urllib(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    """An answer obstore drops is asked again over urllib, which keeps the headers."""

    def fail(url: str) -> int:  # noqa: ARG001 - replacement HEAD probe accepts a URL
        raise failure

    requests: list[Request] = []
    monkeypatch.setattr(_store, "head", fail)
    monkeypatch.setattr(_store._probe_opener(), "open", _recorder(requests))

    response = _DefaultProber().head(_URL)

    assert response.status == 200
    (request,) = requests
    assert request.get_method() == "HEAD"


def test_default_head_asks_a_dead_host_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    """obstore does not say which host of a redirect failed, so urllib asks once, without a retry."""
    dead = _store.StoreError("HEAD https://data.example.org/x: error sending request")

    def fail(url: str) -> int:  # noqa: ARG001 - replacement HEAD probe accepts a URL
        raise dead

    requests: list[Request] = []

    def refuse(request: Request, *, timeout: float) -> None:  # noqa: ARG001 - network opener signature
        requests.append(request)
        raise OSError("connection refused")

    monkeypatch.setattr(_store, "head", fail)
    monkeypatch.setattr(_store._probe_opener(), "open", refuse)

    with pytest.raises(_store.StoreError, match="error sending request") as raised:
        _DefaultProber().head(_URL)
    assert raised.value is dead
    assert len(requests) == 1


def test_default_head_reports_a_dead_host_once(catalog: CatalogBuilder) -> None:
    """The real prober against a closed port: one PTL-LIV-000."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    catalog.collection(
        "roads",
        assets={f"a{n}": _remote_asset(f"https://127.0.0.1:{port}/{n}.parquet") for n in range(3)},
    )
    graph = CatalogGraph.load(catalog.write())

    class HeadsOnly(_DefaultProber):
        def get_range(self, url: str) -> ProbeResponse:
            return _good_head("1")

        def preflight(self, url: str) -> ProbeResponse:
            return _good_head("1")

    findings = validate_live(graph, HeadsOnly())

    unavailable = [
        f for f in findings if f.rule_id == LIV_UNAVAILABLE and f.severity is Severity.WARNING
    ]
    assert len(unavailable) == 1
    assert "error sending request" in unavailable[0].message


def test_parallel_heads_report_a_failure_in_order(catalog: CatalogBuilder) -> None:
    """A failure mid-batch is reported once, in its place, and hides no answer of the batch."""
    catalog.collection(
        "roads",
        assets={f"a{n}": _remote_asset(f"https://data.example.org/{n}.parquet") for n in range(6)},
    )
    graph = CatalogGraph.load(catalog.write())
    broken = "https://data.example.org/3.parquet"

    class BrokenProber(FakeProber):
        def head(self, url: str) -> ProbeResponse:
            self.head_calls.append(url)
            if url == broken:
                raise OSError("reset by peer")
            return _good_head("999")  # every other asset mismatches file:size

    findings = validate_live(graph, BrokenProber())

    assert _ids(findings) == [*[LIV_HEAD_LENGTH] * 3, LIV_UNAVAILABLE, *[LIV_HEAD_LENGTH] * 2]
    pointers = [f.json_pointer for f in findings if f.rule_id == LIV_HEAD_LENGTH]
    assert pointers == [f"/assets/a{n}" for n in (0, 1, 2, 4, 5)]
    assert "reset by peer" in findings[3].message


def test_the_first_head_on_a_host_goes_alone(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={f"a{n}": _remote_asset(f"https://data.example.org/{n}.parquet") for n in range(6)},
    )
    graph = CatalogGraph.load(catalog.write())

    class DeadProber(FakeProber):
        def head(self, url: str) -> ProbeResponse:
            self.head_calls.append(url)
            raise OSError("connection refused")

    prober = DeadProber()
    findings = validate_live(graph, prober)

    assert prober.head_calls == ["https://data.example.org/0.parquet"]
    assert _ids(findings) == [LIV_UNAVAILABLE]


# --- a redirect off https is reported, never followed -------------------------
# urllib's default opener follows https to http and would report that answer as the asset's.


class _PlainHttp:
    """A plain-http server that records the path of every request it gets."""

    def __init__(self) -> None:
        self.hits: list[str] = []
        hits = self.hits

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: object) -> None:
                return None

            def _answer(self) -> None:
                hits.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "1")
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(b"x")

            do_GET = do_HEAD = do_OPTIONS = _answer

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, args=(0.02,), daemon=True)

    def __enter__(self) -> _PlainHttp:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def plain_http() -> Iterator[_PlainHttp]:
    with _PlainHttp() as server:
        yield server


def _off_https(https_server: HttpsServer, plain_http: _PlainHttp, path: str) -> str:
    """Route ``path`` on the https server to a 302 that points at the http server."""
    target = f"{plain_http.url}/moved.bin"
    https_server.routes[path] = Route(status=302, headers={"Location": target})
    return target


@pytest.mark.parametrize("probe", ["get_range", "head", "preflight"])
def test_a_probe_answers_a_redirect_off_https_and_sends_nothing_to_http(
    https_server: HttpsServer, plain_http: _PlainHttp, probe: str
) -> None:
    target = _off_https(https_server, plain_http, "/x.bin")

    response = getattr(_DefaultProber(), probe)(https_server.url("x.bin"))

    assert response.status == 302
    assert response.off_https() == target
    assert plain_http.hits == []


def test_a_redirect_that_stays_on_https_is_followed_with_its_headers(
    https_server: HttpsServer,
) -> None:
    https_server.routes["/old.bin"] = Route(status=301, headers={"Location": "/new.bin"})
    https_server.routes["/new.bin"] = Route(body=b"abc", headers={"Accept-Ranges": "bytes"})

    response = _DefaultProber().get_range(https_server.url("old.bin"))

    assert response.status == 206
    assert response.header("accept-ranges") == "bytes"
    assert response.off_https() is None
    assert [s.path for s in https_server.seen] == ["/old.bin", "/new.bin"]


def test_live_pass_reports_an_asset_that_redirects_off_https(
    catalog: CatalogBuilder, https_server: HttpsServer, plain_http: _PlainHttp
) -> None:
    """The real prober end to end: one PTL-LIV-008 per asset, no plain-http request."""
    target = _off_https(https_server, plain_http, "/a.bin")
    _off_https(https_server, plain_http, "/b.bin")
    https_server.routes["/c.bin"] = Route(body=b"x" * 1234)
    catalog.collection(
        "roads",
        assets={
            key: _remote_asset(https_server.url(f"{key}.bin"), size=1234) for key in ("a", "b", "c")
        },
    )

    findings = validate_live(CatalogGraph.load(catalog.write()), _DefaultProber())

    redirects = [f for f in findings if f.rule_id == LIV_OFF_HTTPS]
    assert [f.json_pointer for f in redirects] == ["/assets/a/href", "/assets/b/href"]
    assert all(f.severity is Severity.WARNING for f in redirects)
    assert redirects[0].actual == target
    assert target in redirects[0].message
    # Asset c answers its own HEAD with the declared size, so it passes.
    assert LIV_HEAD_LENGTH not in _ids(findings)
    assert plain_http.hits == []


def test_a_ranged_get_off_https_skips_the_range_and_cors_checks(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    moved = ProbeResponse(status=302, headers={"location": "http://data.example.com/moved"})
    prober = FakeProber(range_response=moved, head_response=moved, preflight_response=moved)

    findings = validate_live(graph, prober)

    # The ranged GET and the HEAD both redirect: one finding, not two. No other asset
    # can stand in, so a warning says the host checks did not run.
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_UNAVAILABLE]
    assert "a ranged GET of" in findings[0].message
    assert "did not run: every asset on it redirects off https" in findings[1].message


def test_a_head_off_https_is_reported_instead_of_its_length(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    moved = ProbeResponse(
        status=301, headers={"location": "http://data.example.com/moved", "content-length": "0"}
    )

    findings = validate_live(graph, FakeProber(head_response=moved))

    assert _ids(findings) == [LIV_OFF_HTTPS]
    assert findings[0].json_pointer == "/assets/data/href"
    assert "HEAD" in findings[0].message


def test_a_link_target_off_https_is_reported_as_the_redirect(catalog: CatalogBuilder) -> None:
    graph = _nested_tree(catalog)
    moved = f"{_BASE}/sector-1/catalog.json"

    class RedirectingProber(StatusProber):
        def head(self, url: str) -> ProbeResponse:
            if url == moved:
                self.head_calls.append(url)
                return ProbeResponse(
                    status=302, headers={"location": "http://data.example.org/c.json"}
                )
            return super().head(url)

    findings = validate_live(graph, RedirectingProber(), base_url=_BASE)

    assert _link_findings(findings) == []
    [finding] = [f for f in findings if f.rule_id == LIV_OFF_HTTPS]
    index = _link_index(graph, "catalog.json", "child", "./sector-1/catalog.json")
    assert finding.json_pointer == f"/links/{index}/href"
    assert finding.actual == "http://data.example.org/c.json"


@pytest.mark.parametrize(
    ("status", "headers"),
    [
        (302, {"location": "https://elsewhere.example.org/x"}),
        (302, {"location": "/relative/x"}),
        (304, {}),
        (200, {"location": "http://data.example.org/x"}),
    ],
    ids=["https-location", "relative-location", "no-location", "not-a-redirect"],
)
def test_only_a_redirect_to_another_scheme_is_off_https(
    status: int, headers: dict[str, str]
) -> None:
    assert ProbeResponse(status=status, headers=headers).off_https() is None


_MOVED = ProbeResponse(status=302, headers={"location": "http://data.example.com/moved"})


class _PerUrlProber(FakeProber):
    """FakeProber whose answers for the URLs in ``moved`` redirect off https."""

    def __init__(
        self, moved: set[str], range_moved: frozenset[str] | set[str] = frozenset(), **kw: Any
    ) -> None:
        super().__init__(**kw)
        self.moved = moved
        self.range_moved = moved | range_moved

    def get_range(self, url: str) -> ProbeResponse:
        self.range_calls.append(url)
        return _MOVED if url in self.range_moved else self.range_response

    def head(self, url: str) -> ProbeResponse:
        self.head_calls.append(url)
        return _MOVED if url in self.moved else self.head_response

    def preflight(self, url: str) -> ProbeResponse:
        self.preflight_calls.append(url)
        return _MOVED if url in self.range_moved else self.preflight_response


def _two_assets(catalog: CatalogBuilder) -> tuple[CatalogGraph, str, str]:
    first, second = "https://data.example.com/a.parquet", "https://data.example.com/b.parquet"
    catalog.collection("roads", assets={"a": _remote_asset(first), "b": _remote_asset(second)})
    return CatalogGraph.load(catalog.write()), first, second


def test_the_next_asset_stands_in_when_the_first_redirects_off_https(
    catalog: CatalogBuilder,
) -> None:
    graph, first, second = _two_assets(catalog)
    no_cors = _good_range()
    del no_cors.headers["access-control-allow-origin"]
    prober = _PerUrlProber({first}, range_response=no_cors)

    findings = validate_live(graph, prober)

    assert prober.range_calls == [first, second]
    assert prober.preflight_calls == [second]
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_CORS_ORIGIN]
    assert findings[0].json_pointer == "/assets/a/href"
    assert findings[1].json_pointer == "/assets/b/href"


def test_every_asset_off_https_warns_that_the_host_checks_did_not_run(
    catalog: CatalogBuilder,
) -> None:
    graph, first, second = _two_assets(catalog)
    prober = _PerUrlProber({first, second})

    findings = validate_live(graph, prober)

    # No stand-in qualifies, so no second ranged GET goes out.
    assert prober.range_calls == [first]
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_UNAVAILABLE, LIV_OFF_HTTPS]
    assert [f.json_pointer for f in findings if f.rule_id == LIV_OFF_HTTPS] == [
        "/assets/a/href",
        "/assets/b/href",
    ]


def test_a_stand_in_whose_ranged_get_redirects_too_is_reported_and_warned(
    catalog: CatalogBuilder,
) -> None:
    graph, first, second = _two_assets(catalog)
    # b answers its HEAD in place, but its ranged GET redirects off https.
    prober = _PerUrlProber({first}, range_moved={second})

    findings = validate_live(graph, prober)

    assert prober.range_calls == [first, second]
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_OFF_HTTPS, LIV_UNAVAILABLE]
    assert "every asset tried" in findings[2].message


# --- partial-read media types (PORTO-CORE-043, PORTO-CORE-045, PORTO-CORE-086) ---

_PNG = "https://data.example.com/thumb.png"


def _png_asset(url: str = _PNG) -> dict[str, object]:
    return {"href": url, "type": "image/png", "roles": ["thumbnail"]}


@pytest.mark.parametrize(
    ("media_type", "partial"),
    [
        ("image/tiff; application=geotiff; profile=cloud-optimized", True),
        ("image/tiff; profile=cloud-optimized; application=geotiff", True),
        ("application/vnd.apache.parquet", True),
        ("application/vnd.pmtiles", True),
        ("application/vnd.laszip+copc", True),
        ("image/tiff; application=geotiff", False),
        ("image/png", False),
        ("application/json", False),
        (None, False),
    ],
)
def test_partial_read_media_types(media_type: object, *, partial: bool) -> None:
    assert is_partial_read_media_type(media_type) is partial


def test_a_host_without_partial_read_files_gets_only_the_cors_origin_probe(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads", assets={"thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    no_range = ProbeResponse(status=200, headers={"access-control-allow-origin": "*"})
    prober = FakeProber(
        range_response=no_range,
        head_response=ProbeResponse(status=200, headers={}),
        preflight_response=ProbeResponse(status=405, headers={}),
    )
    assert validate_live(graph, prober) == []
    assert prober.range_calls == [_PNG]
    assert prober.preflight_calls == []


def test_a_host_without_partial_read_files_still_needs_cors(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber(range_response=ProbeResponse(status=200, headers={}))
    findings = validate_live(graph, prober)
    assert _ids(findings) == [LIV_CORS_ORIGIN]
    assert findings[0].json_pointer == "/assets/thumbnail/href"


def test_range_probes_use_the_first_partial_read_asset(catalog: CatalogBuilder) -> None:
    catalog.collection(
        "roads",
        assets={"a_thumb": _png_asset(), "data": _remote_asset(), "z": _remote_asset(_URL + "?2")},
    )
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber()
    assert validate_live(graph, prober) == []
    assert prober.range_calls == [_URL]
    assert prober.preflight_calls == [_URL]


def test_head_length_applies_to_partial_read_assets_only(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    prober = FakeProber(head_response=ProbeResponse(status=200, headers={}))
    findings = validate_live(graph, prober)
    assert [f.json_pointer for f in findings if f.rule_id == LIV_HEAD_LENGTH] == ["/assets/data"]


def _metadata_only_tree(catalog: CatalogBuilder) -> CatalogGraph:
    """A tree whose only assets live on another host: the publish host serves metadata."""
    catalog.self_base = _BASE
    catalog.collection("roads", assets={"data": _remote_asset()})
    return CatalogGraph.load(catalog.write())


class _PublishHostProber(StatusProber):
    """StatusProber whose ranged GET answers ``publish``."""

    def __init__(self, publish: ProbeResponse, statuses: dict[str, int] | None = None) -> None:
        super().__init__(statuses)
        self.publish = publish

    def get_range(self, url: str) -> ProbeResponse:
        self.range_calls.append(url)
        return self.publish


def _publish_gets(prober: FakeProber) -> list[str]:
    return [u for u in prober.range_calls if u.startswith(_BASE)]


def test_a_metadata_only_publish_host_gets_one_cors_probe(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)
    # GitHub Pages: no exposed headers, and OPTIONS would answer 405.
    pages = ProbeResponse(status=206, headers={"access-control-allow-origin": "*"})
    prober = _PublishHostProber(pages)
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE]  # no asset on the publish host
    assert _publish_gets(prober) == [f"{_BASE}/AGENTS.md"]  # the first link target, by URL
    assert not any(u.startswith(_BASE) for u in prober.preflight_calls)


def test_a_metadata_only_publish_host_without_cors_is_an_error(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)
    prober = _PublishHostProber(ProbeResponse(status=200, headers={}))
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_CORS_ORIGIN]
    finding = findings[1]
    assert finding.path == "catalog.json"
    index = _link_index(graph, "catalog.json", "agents", "./AGENTS.md")
    assert finding.json_pointer == f"/links/{index}/href"
    assert finding.message == (
        "host 'data.example.org': no Access-Control-Allow-Origin in the answer to a request"
        " with an Origin header"
    )


def test_the_metadata_cors_probe_skips_link_targets_that_fail(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)
    prober = StatusProber({f"{_BASE}/AGENTS.md": 404})
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_LINK_TARGET]
    assert _publish_gets(prober) == [f"{_BASE}/README.md"]


def test_a_metadata_cors_probe_off_https_is_reported(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)
    prober = _PublishHostProber(_MOVED)
    findings = validate_live(graph, prober, base_url=_BASE)
    tried = len(prober.range_calls)
    assert _ids(findings) == [LIV_UNAVAILABLE, *[LIV_OFF_HTTPS] * tried, LIV_UNAVAILABLE]
    assert (findings[1].json_pointer or "").startswith("/links/")
    assert "rel:'agents'" in findings[1].message


def test_a_dead_metadata_host_is_not_asked_for_cors(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)

    class DeadPages(StatusProber):
        def head(self, url: str) -> ProbeResponse:
            if url.startswith(_BASE):
                raise OSError("connection refused")
            return super().head(url)

    prober = DeadPages()
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_UNAVAILABLE]
    assert _publish_gets(prober) == []


def test_a_metadata_cors_probe_failure_is_a_warning(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)

    class GetFails(StatusProber):
        def get_range(self, url: str) -> ProbeResponse:
            raise OSError("connection reset")

    findings = validate_live(graph, GetFails(), base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_UNAVAILABLE]
    assert "connection reset" in findings[1].message


def test_a_denied_head_on_a_non_partial_asset_still_warns(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())

    class DeniedThumb(FakeProber):
        def head(self, url: str) -> ProbeResponse:
            self.head_calls.append(url)
            return ProbeResponse(status=403, headers={}) if url == _PNG else _good_head()

    findings = validate_live(graph, DeniedThumb())
    assert _ids(findings) == [LIV_UNAVAILABLE]
    assert "asset 'thumbnail'" in findings[0].message
    assert "403" in findings[0].message


def test_a_whole_file_carries_cors_when_no_partial_read_asset_stays_on_https(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    no_cors = ProbeResponse(status=200, headers={})
    prober = _PerUrlProber({_URL}, range_response=no_cors)

    findings = validate_live(graph, prober)

    assert prober.range_calls == [_URL, _PNG]
    assert prober.preflight_calls == []
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_CORS_ORIGIN, LIV_UNAVAILABLE]
    assert findings[1].json_pointer == "/assets/thumbnail/href"
    assert findings[2].message == (
        "range probes against host 'data.example.com' did not run:"
        " every partial-read asset on it redirects off https or to no readable URL, is missing, or is unreachable"
    )


def test_a_whole_file_stand_in_off_https_skips_range_and_cors(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    prober = _PerUrlProber({_URL}, range_moved={_PNG})

    findings = validate_live(graph, prober)

    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_OFF_HTTPS, LIV_UNAVAILABLE]
    assert findings[2].message.startswith("range and CORS probes")


def test_a_dead_host_after_an_off_https_redirect_tries_no_stand_in(
    catalog: CatalogBuilder,
) -> None:
    graph, first, _second = _two_assets(catalog)

    class DeadHeads(_PerUrlProber):
        def head(self, url: str) -> ProbeResponse:
            raise OSError("connection refused")

    prober = DeadHeads({first})
    findings = validate_live(graph, prober)
    assert prober.range_calls == [first]
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_UNAVAILABLE]


def test_a_stand_in_probe_failure_is_a_warning(catalog: CatalogBuilder) -> None:
    graph, first, second = _two_assets(catalog)

    class StandInFails(_PerUrlProber):
        def get_range(self, url: str) -> ProbeResponse:
            if url == second:
                raise OSError("connection reset")
            return super().get_range(url)

    findings = validate_live(graph, StandInFails({first}))
    assert _ids(findings) == [LIV_OFF_HTTPS, LIV_UNAVAILABLE]
    assert "connection reset" in findings[1].message


# --- a file the host does not serve (PTL-LIV-009) ---------------------------


class _AnswerProber(FakeProber):
    """FakeProber whose GET and HEAD of a URL answer its status in ``gets`` and ``heads``."""

    def __init__(self, heads: dict[str, int], gets: dict[str, int] | None = None) -> None:
        super().__init__()
        self.heads = heads
        self.gets = heads if gets is None else gets

    def get_range(self, url: str) -> ProbeResponse:
        response = super().get_range(url)
        return ProbeResponse(self.gets[url], {}) if url in self.gets else response

    def head(self, url: str) -> ProbeResponse:
        response = super().head(url)
        return (
            ProbeResponse(self.heads[url], {"content-length": "9"})
            if url in self.heads
            else response
        )


@pytest.mark.parametrize("status", [404, 410])
def test_a_missing_first_asset_leaves_the_host_checks_to_the_next(
    catalog: CatalogBuilder, status: int
) -> None:
    graph, first, second = _two_assets(catalog)
    prober = _AnswerProber({first: status})
    findings = validate_live(graph, prober)
    assert _ids(findings) == [LIV_NOT_SERVED]
    assert findings[0].json_pointer == "/assets/a/href"
    assert findings[0].severity is Severity.WARNING  # no publish base
    assert findings[0].actual == status
    assert str(status) in findings[0].message
    assert prober.range_calls == [first, second]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_an_overloaded_host_is_unreachable_not_misconfigured(
    catalog: CatalogBuilder, status: int
) -> None:
    graph, first, second = _two_assets(catalog)
    findings = validate_live(graph, _AnswerProber({first: status, second: status}))
    assert _ids(findings) == [LIV_UNAVAILABLE] * 3
    assert all(f.severity is Severity.WARNING for f in findings)
    assert f"returned {status}; unreachable" in findings[0].message
    assert "did not run" in findings[1].message


def test_a_throttled_ranged_get_does_not_judge_the_host(catalog: CatalogBuilder) -> None:
    """The HEAD is in order, so the next asset answers for the host."""
    graph, first, second = _two_assets(catalog)
    prober = _AnswerProber({}, gets={first: 503})
    findings = validate_live(graph, prober)
    assert _ids(findings) == [LIV_UNAVAILABLE]
    assert "a ranged GET of" in findings[0].message
    assert prober.range_calls == [first, second]


def test_an_asset_missing_for_get_alone_is_not_served(catalog: CatalogBuilder) -> None:
    graph, first, _second = _two_assets(catalog)
    findings = validate_live(graph, _AnswerProber({}, gets={first: 404}))
    assert _ids(findings) == [LIV_NOT_SERVED]
    assert "a ranged GET of" in findings[0].message


@pytest.mark.parametrize(
    ("get", "head", "rules"),
    [
        (503, 404, [LIV_UNAVAILABLE, LIV_NOT_SERVED]),
        (404, 503, [LIV_NOT_SERVED, LIV_UNAVAILABLE]),
        (503, 503, [LIV_UNAVAILABLE]),
        (404, 410, [LIV_NOT_SERVED]),
    ],
)
def test_a_get_and_a_head_that_fail_apart_are_both_reported(
    catalog: CatalogBuilder, get: int, head: int, rules: list[str]
) -> None:
    graph, first, _second = _two_assets(catalog)
    findings = validate_live(graph, _AnswerProber({first: head}, gets={first: get}))
    assert _ids(findings) == rules


def test_stand_ins_are_tried_until_one_answers(catalog: CatalogBuilder) -> None:
    urls = [f"https://data.example.com/{n}.parquet" for n in range(4)]
    catalog.collection("roads", assets={f"a{n}": _remote_asset(u) for n, u in enumerate(urls)})
    prober = _AnswerProber({urls[0]: 404}, gets=dict.fromkeys(urls[:3], 503))
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert prober.range_calls == urls
    assert prober.preflight_calls == [urls[3]]
    assert _ids(findings) == [LIV_UNAVAILABLE] * 3 + [LIV_NOT_SERVED]


def test_the_stand_ins_tried_are_capped(catalog: CatalogBuilder) -> None:
    urls = [f"https://data.example.com/{n}.parquet" for n in range(9)]
    catalog.collection("roads", assets={f"a{n}": _remote_asset(u) for n, u in enumerate(urls)})
    prober = _AnswerProber({urls[0]: 404}, gets=dict.fromkeys(urls, 503))
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert prober.range_calls == urls[: 1 + live_mod._STAND_INS]
    assert any("the ranged GET of every asset tried" in f.message for f in findings)


def test_a_missing_asset_sends_no_preflight(catalog: CatalogBuilder) -> None:
    """A host that drops the OPTIONS of a missing file is still judged by its other assets."""
    graph, first, second = _two_assets(catalog)

    class DropsPreflight(_AnswerProber):
        def preflight(self, url: str) -> ProbeResponse:
            if url == first:
                raise OSError("connection reset")
            return super().preflight(url)

    prober = DropsPreflight({first: 404})
    assert _ids(validate_live(graph, prober)) == [LIV_NOT_SERVED]
    assert prober.preflight_calls == [second]


def test_a_missing_file_named_by_a_link_and_a_target_is_reported_once(
    catalog: CatalogBuilder,
) -> None:
    catalog.self_base = _BASE
    catalog.collection("roads")
    graph = _with_pmtiles_link(catalog.write(), "./roads.pmtiles")
    missing = f"{_BASE}/roads/roads.pmtiles"
    findings = validate_live(graph, _AnswerProber({missing: 404}), base_url=_BASE)
    assert _ids(findings) == [LIV_NOT_SERVED]
    assert (findings[0].json_pointer or "").startswith("/links/")


@pytest.mark.parametrize(
    ("crawl", "head", "link_error"),
    [(404, 503, True), (503, 404, True), (503, 503, True), (404, 410, False)],
)
def test_a_link_failure_is_dropped_only_when_the_asset_is_missing_too(
    catalog: CatalogBuilder, crawl: int, head: int, *, link_error: bool
) -> None:
    catalog.collection("roads")
    graph = _with_pmtiles_link(catalog.write(), "./roads.pmtiles")
    url = f"{_BASE}/roads/roads.pmtiles"
    findings = validate_live(
        graph, _AnswerProber({url: head}), base_url=_BASE, known_statuses={url: crawl}
    )
    assert (LIV_LINK_TARGET in _ids(findings)) is link_error


@pytest.mark.parametrize(("status", "rule"), [(404, LIV_NOT_SERVED), (503, LIV_UNAVAILABLE)])
def test_a_metadata_cors_probe_that_gets_no_document_reports_no_cors_error(
    catalog: CatalogBuilder, status: int, rule: str
) -> None:
    graph = _metadata_only_tree(catalog)
    prober = _PublishHostProber(ProbeResponse(status=status, headers={}))
    findings = validate_live(graph, prober, base_url=_BASE)
    tried = len(prober.range_calls)
    assert 1 < tried <= 1 + live_mod._STAND_INS
    assert _ids(findings) == [LIV_UNAVAILABLE, *[rule] * tried, LIV_UNAVAILABLE]
    assert f"{_BASE}/AGENTS.md returned {status}" in findings[1].message
    assert "CORS probes against host 'data.example.org' did not run" in findings[-1].message


@pytest.mark.parametrize(("status", "rule"), [(404, LIV_NOT_SERVED), (503, LIV_UNAVAILABLE)])
def test_the_next_document_carries_the_metadata_cors_check(
    catalog: CatalogBuilder, status: int, rule: str
) -> None:
    graph = _metadata_only_tree(catalog)
    prober = _AnswerProber({}, gets={f"{_BASE}/AGENTS.md": status})
    prober.range_response = ProbeResponse(status=200, headers={})
    findings = validate_live(graph, prober, base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, rule, LIV_CORS_ORIGIN]
    assert findings[2].severity is Severity.ERROR
    assert prober.range_calls == [f"{_BASE}/AGENTS.md", f"{_BASE}/README.md"]


def test_each_document_that_does_not_answer_is_reported(catalog: CatalogBuilder) -> None:
    graph = _metadata_only_tree(catalog)
    gets = {f"{_BASE}/AGENTS.md": 503, f"{_BASE}/README.md": 404}
    findings = validate_live(graph, _AnswerProber({}, gets=gets), base_url=_BASE)
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_UNAVAILABLE, LIV_NOT_SERVED]


@pytest.mark.parametrize(
    ("heads", "gets", "refused"),
    [
        ((503, 200), (503, 503), 1),
        ((200, 200), (503, 429), 0),
        ((200, 403), (429, 503), None),
    ],
)
def test_a_range_refusal_needs_one_file_with_a_good_head_and_a_failed_get(
    catalog: CatalogBuilder,
    heads: tuple[int, int],
    gets: tuple[int, int],
    refused: int | None,
) -> None:
    graph, *urls = _two_assets(catalog)
    failing = {url: status for url, status in zip(urls, heads, strict=True) if status != 200}
    prober = _AnswerProber(failing, gets=dict(zip(urls, gets, strict=True)))
    findings = validate_live(graph, prober)
    keys = [f.json_pointer for f in findings if f.rule_id == LIV_RANGE]
    unchecked = "range and CORS probes" if refused is None else "CORS probes"
    assert any(f.message.startswith(f"{unchecked} against host") for f in findings)
    assert keys == ([] if refused is None else [f"/assets/{'ab'[refused]}/href"])


def test_a_whole_file_answers_for_cors_but_not_for_range(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, _AnswerProber({}, gets={_URL: 503}))
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_RANGE]


def test_a_failed_connection_of_a_whole_file_keeps_the_range_refusal(
    catalog: CatalogBuilder,
) -> None:
    class _Drops(_AnswerProber):
        def get_range(self, url: str) -> ProbeResponse:
            if url != _URL:
                raise OSError("connection reset")
            return super().get_range(url)

    catalog.collection("roads", assets={"data": _remote_asset(), "thumbnail": _png_asset()})
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, _Drops({}, gets={_URL: 503}))
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_RANGE, LIV_UNAVAILABLE]


@pytest.mark.parametrize(
    ("dropped", "status", "host_rules"),
    [
        ("GET", 206, [LIV_RANGE]),
        ("OPTIONS", 200, [LIV_RANGE, LIV_CORS_ORIGIN]),
        ("OPTIONS", 206, []),
        ("OPTIONS", 403, [LIV_UNAVAILABLE]),
    ],
)
def test_a_range_refusal_falls_once_another_file_serves_a_range(
    catalog: CatalogBuilder, dropped: str, status: int, host_rules: list[str]
) -> None:
    """The second file settles it by its GET alone, whatever becomes of its preflight."""
    graph, first, second = _two_assets(catalog)

    class _Drops(_AnswerProber):
        def get_range(self, url: str) -> ProbeResponse:
            if dropped == "GET" and url == second:
                raise OSError("connection reset")
            return super().get_range(url)

        def preflight(self, url: str) -> ProbeResponse:
            raise OSError("connection reset")

    gets = {first: 503} if status == 206 else {first: 503, second: status}
    findings = validate_live(graph, _Drops({}, gets=gets))
    refusal = [LIV_RANGE] if status == 403 else []  # a denied GET does not settle it
    assert sorted(_ids(findings)) == sorted(
        [LIV_UNAVAILABLE, *host_rules, LIV_UNAVAILABLE, *refusal]
    )


def test_a_failed_head_of_another_asset_keeps_the_range_refusal(catalog: CatalogBuilder) -> None:
    graph, first, second = _two_assets(catalog)

    class _Drops(_AnswerProber):
        def head(self, url: str) -> ProbeResponse:
            if url == second:
                raise OSError("connection reset")
            return super().head(url)

    findings = validate_live(graph, _Drops({}, gets={first: 503}))
    assert _ids(findings) == [LIV_UNAVAILABLE, LIV_RANGE, LIV_UNAVAILABLE]


def test_a_url_declared_as_two_kinds_is_probed_once(catalog: CatalogBuilder) -> None:
    graph, *urls = _two_assets(catalog)
    image = {"href": urls[1], "type": "image/png", "roles": ["thumbnail"]}
    catalog.collection("rails", assets={"image": image})
    graph = CatalogGraph.load(catalog.write())
    prober = _AnswerProber({}, gets=dict.fromkeys(urls, 503))
    validate_live(graph, prober)
    assert prober.range_calls == urls


@pytest.mark.parametrize("status", [404, 503])
def test_a_signed_url_is_requested_whole_and_reported_without_its_query(
    catalog: CatalogBuilder, status: int
) -> None:
    signed = f"{_URL}?sig=secret"
    catalog.collection("roads", assets={"data": _remote_asset(signed)})
    prober = _AnswerProber({signed: status})
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert prober.range_calls == [signed]
    assert f"{_URL} returned {status}" in findings[0].message
    assert all("secret" not in f.message for f in findings)


def test_a_501_is_an_answer_and_not_an_outage(catalog: CatalogBuilder) -> None:
    graph, first, second = _two_assets(catalog)
    assert _ids(validate_live(graph, _AnswerProber({first: 501}, gets={}))) == [LIV_HEAD_LENGTH]
    refused = validate_live(graph, _AnswerProber({}, gets={first: 501, second: 501}))
    assert _ids(refused) == [LIV_RANGE, LIV_CORS_ORIGIN]


# --- the incubating Zarr store probe (PTL-ZAR-003) --------------------------

_STORE_URL = "https://data.example.com/temps.zarr"
_STORE_METADATA = f"{_STORE_URL}/zarr.json"


class _ZarrProber(FakeProber):
    """A prober that answers the store's metadata URL differently from the asset.

    The store href is a key prefix, so only the ``zarr.json`` answer settles cross-origin policy.
    """

    def __init__(self, metadata: ProbeResponse) -> None:
        super().__init__()
        self._metadata = metadata

    def get_range(self, url: str) -> ProbeResponse:
        self.range_calls.append(url)
        return self._metadata if url == _STORE_METADATA else self.range_response


def _graph_with_store(catalog: CatalogBuilder, href: str = _STORE_URL) -> CatalogGraph:
    asset = {"href": href, "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    catalog.collection("temps", assets={"data": asset})
    return CatalogGraph.load(catalog.write())


def test_a_store_whose_metadata_allows_an_origin_is_accepted(catalog: CatalogBuilder) -> None:
    prober = _ZarrProber(_good_range())
    findings = validate_live(_graph_with_store(catalog), prober)
    assert ZAR_CORS not in _ids(findings)
    assert _STORE_METADATA in prober.range_calls


def test_a_store_whose_metadata_allows_no_origin_is_reported(catalog: CatalogBuilder) -> None:
    denied = _good_range()
    del denied.headers["access-control-allow-origin"]
    findings = validate_live(_graph_with_store(catalog), _ZarrProber(denied))
    finding = next(f for f in findings if f.rule_id == ZAR_CORS)
    assert finding.severity is Severity.WARNING
    assert _STORE_METADATA in finding.message
    assert finding.json_pointer == "/assets/data/href"


def test_a_store_that_serves_no_metadata_cannot_be_judged(catalog: CatalogBuilder) -> None:
    """An unsettled incubating question is reported inside the incubating family.

    PTL-LIV-000 would sit outside the severity cap and away from the Zarr findings.
    """
    missing = ProbeResponse(status=404, headers={})
    findings = validate_live(_graph_with_store(catalog), _ZarrProber(missing))
    assert [(f.rule_id, f.severity) for f in findings] == [(ZAR_CORS, Severity.INFO)]
    assert "was not checked" in findings[0].message


def test_a_store_href_with_a_trailing_slash_probes_one_metadata_url(
    catalog: CatalogBuilder,
) -> None:
    prober = _ZarrProber(_good_range())
    validate_live(_graph_with_store(catalog, f"{_STORE_URL}/"), prober)
    assert prober.range_calls.count(_STORE_METADATA) == 1


def test_a_catalog_without_a_zarr_asset_sends_no_store_probe(catalog: CatalogBuilder) -> None:
    prober = FakeProber()
    validate_live(_graph_with_remote(catalog), prober)
    assert not [url for url in prober.range_calls if url.endswith("/zarr.json")]


def test_two_assets_naming_one_store_are_probed_once(catalog: CatalogBuilder) -> None:
    """The metadata URL identifies the store, so a trailing slash is not a second one."""
    zarr = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
    catalog.collection(
        "temps",
        assets={
            "a": {"href": _STORE_URL, **zarr},
            "b": {"href": f"{_STORE_URL}/", **zarr},
        },
    )
    prober = _ZarrProber(_good_range())
    validate_live(CatalogGraph.load(catalog.write()), prober)
    assert prober.range_calls.count(_STORE_METADATA) == 1


def test_a_relative_store_href_is_probed_under_the_base(catalog: CatalogBuilder) -> None:
    asset = {"href": "./data.zarr", "type": "application/vnd.zarr; version=3", "roles": ["data"]}
    catalog.collection("temps", assets={"data": asset})
    prober = _ZarrProber(_good_range())
    validate_live(
        CatalogGraph.load(catalog.write()),
        prober,
        base_url="https://example.org/catalog/",
    )
    assert "https://example.org/catalog/temps/data.zarr/zarr.json" in prober.range_calls


def test_a_store_on_a_scheme_that_cannot_be_probed_is_skipped(catalog: CatalogBuilder) -> None:
    """An ``s3`` store href has no https URL to probe, and ``PTL-AST-002`` owns it.

    A probeable https asset keeps the pass from stopping at "nothing to probe".
    """
    store = {
        "href": "s3://example-bucket/temps.zarr",
        "type": "application/vnd.zarr; version=3",
        "roles": ["data"],
    }
    catalog.collection("temps", assets={"data": _remote_asset(), "store": store})
    prober = _ZarrProber(_good_range())
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert not [url for url in prober.range_calls if url.endswith("/zarr.json")]
    assert ZAR_CORS not in _ids(findings)


@pytest.mark.parametrize("prefix_status", [403, 404])
def test_a_host_that_serves_only_zarr_stores_is_not_probed_as_an_asset_host(
    catalog: CatalogBuilder, prefix_status: int
) -> None:
    """A store href names a key prefix, which no host serves as an object.

    Probing the prefix (403 or 404) reports false range and CORS defects, so only ``zarr.json``.
    """
    prober = _ZarrProber(_good_range())
    prober.range_response = ProbeResponse(status=prefix_status, headers={})
    prober.head_response = ProbeResponse(status=prefix_status, headers={})
    findings = validate_live(_graph_with_store(catalog), prober)
    assert findings == []
    assert prober.range_calls == [_STORE_METADATA]
    assert prober.head_calls == []
    assert prober.preflight_calls == []


def test_a_store_on_another_scheme_is_probed_at_its_https_alternate(
    catalog: CatalogBuilder,
) -> None:
    """PORTO-CORE-087: a browser reads an s3 store through its https alternate."""
    store = {
        "href": "s3://example-bucket/temps.zarr",
        "type": "application/vnd.zarr; version=3",
        "roles": ["data"],
        "alternate": {"https": {"href": _STORE_URL}},
    }
    catalog.collection("temps", assets={"store": store})
    denied = _good_range()
    del denied.headers["access-control-allow-origin"]
    prober = _ZarrProber(denied)
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert prober.range_calls == [_STORE_METADATA]
    assert [f.rule_id for f in findings] == [ZAR_CORS]


def test_a_store_whose_host_is_unreachable_is_reported_once(catalog: CatalogBuilder) -> None:
    class _Failing(_ZarrProber):
        def get_range(self, url: str) -> ProbeResponse:
            if url == _STORE_METADATA:
                raise OSError("connection reset")
            return super().get_range(url)

    findings = validate_live(_graph_with_store(catalog), _Failing(_good_range()))
    unjudged = [f for f in findings if f.rule_id == ZAR_CORS]
    assert [f.severity for f in unjudged] == [Severity.INFO]
    assert "connection reset" in unjudged[0].message


def test_a_store_on_another_host_than_the_publish_base_is_still_probed(
    catalog: CatalogBuilder,
) -> None:
    """PORTO-CORE-073's publish-host scoping does not reach the Zarr store rule.

    A store often sits on another bucket; the Zarr profile binds the store itself, so it is probed.
    """
    denied = _good_range()
    del denied.headers["access-control-allow-origin"]
    findings = validate_live(
        _graph_with_store(catalog),
        _ZarrProber(denied),
        base_url="https://catalog.example.org/",
    )
    assert ZAR_CORS in _ids(findings)


def test_a_source_store_is_not_probed(catalog: CatalogBuilder) -> None:
    """A source asset names the upstream original, not the published store."""
    asset = {
        "href": _STORE_URL,
        "type": "application/vnd.zarr; version=3",
        "roles": ["source"],
    }
    catalog.collection("temps", assets={"data": _remote_asset(), "upstream": asset})
    prober = _ZarrProber(_good_range())
    validate_live(CatalogGraph.load(catalog.write()), prober)
    assert _STORE_METADATA not in prober.range_calls


def test_a_dead_host_costs_one_store_probe(catalog: CatalogBuilder) -> None:
    """A host that fails in transport is dropped, as the asset probes drop one.

    Otherwise a hundred stores on one dead host cost a hundred timeouts and findings.
    """

    class _Dead(_ZarrProber):
        def get_range(self, url: str) -> ProbeResponse:
            self.range_calls.append(url)
            if url.endswith("/zarr.json"):
                raise OSError("connection reset")
            return self.range_response

    zarr = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
    catalog.collection(
        "temps",
        assets={
            "a": {"href": f"{_STORE_URL}/one", **zarr},
            "b": {"href": f"{_STORE_URL}/two", **zarr},
            "c": {"href": f"{_STORE_URL}/three", **zarr},
        },
    )
    prober = _Dead(_good_range())
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    probes = [url for url in prober.range_calls if url.endswith("/zarr.json")]
    assert len(probes) == 1
    assert len([f for f in findings if f.rule_id == ZAR_CORS]) == 1


def test_the_store_probes_are_capped_per_run(catalog: CatalogBuilder) -> None:
    """A catalog may declare more stores than the pass will probe, and is told so."""
    zarr = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
    assets = {
        f"s{index:03d}": {"href": f"{_STORE_URL}/{index}", **zarr}
        for index in range(live_mod._MAX_ZARR_PROBES + 5)
    }
    catalog.collection("temps", assets=assets)
    prober = _ZarrProber(_good_range())
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    probes = [url for url in prober.range_calls if url.endswith("/zarr.json")]
    assert len(probes) == live_mod._MAX_ZARR_PROBES
    capped = [f for f in findings if f.rule_id == ZAR_CORS]
    assert [f.severity for f in capped] == [Severity.INFO]
    assert "the limit left out 5 store(s)" in capped[0].message


# --- CORS origin (PORTO-CORE-086) ------------------------------------------


@pytest.mark.parametrize("origin", ["https://example.org", "null", ""])
def test_an_allow_origin_that_denies_the_probe_origin_is_a_cors_error(
    catalog: CatalogBuilder, origin: str
) -> None:
    graph = _graph_with_remote(catalog)
    response = _good_range(**{"access-control-allow-origin": origin})
    findings = validate_live(graph, FakeProber(range_response=response))
    finding = next(f for f in findings if f.rule_id == LIV_CORS_ORIGIN)
    assert "does not permit" in finding.message
    assert finding.actual == origin


@pytest.mark.parametrize(
    ("status", "overrides", "problem"),
    [
        (200, {}, None),
        (301, {}, "preflight returned 301, expected 2xx"),
        (204, {"access-control-allow-origin": "https://example.org"}, "does not permit"),
    ],
)
def test_a_preflight_needs_2xx_and_a_permitting_origin(
    catalog: CatalogBuilder, status: int, overrides: dict[str, str], problem: str | None
) -> None:
    graph = _graph_with_remote(catalog)
    preflight = ProbeResponse(status=status, headers=_good_preflight(**overrides).headers)
    findings = validate_live(graph, FakeProber(preflight_response=preflight))
    preflights = [f for f in findings if f.rule_id == LIV_CORS_PREFLIGHT]
    if problem is None:
        assert preflights == []
    else:
        assert len(preflights) == 1
        assert problem in preflights[0].message


def test_a_preflight_without_allow_origin_fails(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog)
    preflight = _good_preflight()
    del preflight.headers["access-control-allow-origin"]
    findings = validate_live(graph, FakeProber(preflight_response=preflight))
    assert _ids(findings) == [LIV_CORS_PREFLIGHT]
    assert "no Access-Control-Allow-Origin" in findings[0].message


def test_a_prober_that_cannot_preflight_a_hop_still_gets_the_cors_check(
    catalog: CatalogBuilder,
) -> None:
    hop = ProbeResponse(302, {"location": "https://b.example.com/x"}, url=_URL)
    ranged = replace(_good_range(), url="https://b.example.com/x", origin="null", redirects=(hop,))
    prober = FakeProber(range_response=ranged)
    findings = validate_live(_graph_with_remote(catalog), prober)
    assert _ids(findings) == [LIV_CORS_ORIGIN]
    assert _URL in findings[0].message
    assert prober.preflight_calls == [_URL]


# --- Publish base and severity (PORTO-CORE-073) ----------------------------


def test_without_a_publish_base_hosting_findings_warn_with_one_note(
    catalog: CatalogBuilder,
) -> None:
    graph = _graph_with_remote(catalog)
    prober = FakeProber(
        range_response=ProbeResponse(status=200, headers={}), head_response=_good_head("1")
    )
    findings = validate_live(graph, prober)
    hosting = [f for f in findings if f.severity is not Severity.INFO]
    assert {f.rule_id for f in hosting} == {LIV_RANGE, LIV_CORS_ORIGIN, LIV_HEAD_LENGTH}
    assert all(f.severity is Severity.WARNING for f in hosting)
    notes = [f for f in findings if f.severity is Severity.INFO]
    assert [f.rule_id for f in notes] == [LIV_UNAVAILABLE]
    assert "--live-base-url" in (notes[0].fix_hint or "")


def test_a_clean_run_without_a_publish_base_adds_no_note(catalog: CatalogBuilder) -> None:
    assert validate_live(_graph_with_remote(catalog), FakeProber()) == []


def test_with_a_publish_base_hosting_findings_are_errors(catalog: CatalogBuilder) -> None:
    graph = _graph_with_remote(catalog, url=f"{_BASE}/roads.parquet")
    prober = StatusProber()
    prober.range_response = ProbeResponse(status=200, headers={})
    findings = validate_live(graph, prober, base_url=_BASE)
    hosting = [f for f in findings if f.rule_id in (LIV_RANGE, LIV_CORS_ORIGIN)]
    assert {f.rule_id for f in hosting} == {LIV_RANGE, LIV_CORS_ORIGIN}
    assert all(f.severity is Severity.ERROR for f in hosting)
    assert not any(f.severity is Severity.INFO for f in findings)


# --- Non-https hrefs and their https alternates (PORTO-CORE-087) ----------


def _s3_asset(alternate: str | None) -> dict[str, object]:
    asset = _remote_asset("s3://bucket/roads.parquet")
    if alternate is not None:
        asset["alternate"] = {"https": {"href": alternate}}
    return asset


def test_an_s3_href_is_probed_through_its_https_alternate(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _s3_asset(_URL)})
    prober = FakeProber()
    findings = validate_live(CatalogGraph.load(catalog.write()), prober)
    assert findings == []
    assert prober.range_calls == [_URL]
    assert prober.preflight_calls == [_URL]
    assert prober.head_calls == [_URL]


def test_an_s3_href_without_an_https_alternate_is_listed_once(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _s3_asset(None), "copy": _s3_asset(None)})
    findings = validate_live(CatalogGraph.load(catalog.write()), FakeProber())
    notes = [f for f in findings if f.severity is Severity.INFO]
    assert len(notes) == 1
    assert notes[0].rule_id == LIV_UNAVAILABLE
    assert "2 asset(s) or link(s) not probed" in notes[0].message
    assert "#/assets/data" in notes[0].message
    assert "#/assets/copy" in notes[0].message


def test_the_unprobeable_list_is_capped(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={f"a{n:02}": _s3_asset(None) for n in range(12)})
    findings = validate_live(CatalogGraph.load(catalog.write()), FakeProber())
    note = next(f for f in findings if f.severity is Severity.INFO)
    assert note.message.endswith(", and 2 more")


def test_an_alternate_on_another_host_than_the_base_is_upstream(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", assets={"data": _s3_asset(_URL)})
    prober = StatusProber()
    validate_live(CatalogGraph.load(catalog.write()), prober, base_url=_BASE)
    assert _URL not in prober.range_calls + prober.head_calls


# --- rel:pmtiles links ------------------------------------------------------


_TILES = "https://tiles.example.com/roads.pmtiles"


def _pmtiles_link(href: str = _TILES) -> dict[str, object]:
    return {"rel": "pmtiles", "href": href, "type": "application/vnd.pmtiles"}


def _with_pmtiles_link(root: Path, href: str = _TILES) -> CatalogGraph:
    mutate_json(
        root / "roads" / "collection.json", lambda data: data["links"].append(_pmtiles_link(href))
    )
    return CatalogGraph.load(root)


def test_a_pmtiles_link_is_a_partial_read_target(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    prober = FakeProber(head_response=ProbeResponse(status=200, headers={}))
    findings = validate_live(_with_pmtiles_link(catalog.write()), prober)
    assert prober.range_calls == [_TILES]
    assert prober.preflight_calls == [_TILES]
    lengths = [f for f in findings if f.rule_id == LIV_HEAD_LENGTH]
    assert len(lengths) == 1
    assert lengths[0].json_pointer is not None
    assert lengths[0].json_pointer.startswith("/links/")
    assert "link rel:'pmtiles'" in lengths[0].message


def test_a_pmtiles_link_to_an_asset_url_is_probed_once(catalog: CatalogBuilder) -> None:
    asset = _remote_asset(_TILES)
    asset["type"] = "application/vnd.pmtiles"
    catalog.collection("roads", assets={"tiles": asset})
    prober = FakeProber()
    assert validate_live(_with_pmtiles_link(catalog.write()), prober) == []
    assert prober.head_calls == [_TILES]


def test_repeated_allow_origin_lines_join_and_fail_the_exact_match(
    catalog: CatalogBuilder,
) -> None:
    # Fetch joins repeated header lines; "https://other, *" permits no origin.
    headers = live_mod._lower_headers(
        [
            ("Access-Control-Allow-Origin", "https://other.example"),
            ("access-control-allow-origin", "*"),
        ]
    )
    assert headers["access-control-allow-origin"] == "https://other.example, *"
    response = _good_range(**headers)
    findings = validate_live(_graph_with_remote(catalog), FakeProber(range_response=response))
    assert LIV_CORS_ORIGIN in _ids(findings)


def test_a_relative_pmtiles_link_off_https_is_reported_once(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    link = {"rel": "pmtiles", "href": "./roads.pmtiles", "type": "application/vnd.pmtiles"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    moved = ProbeResponse(status=301, headers={"location": "http://data.example.org/x"})
    prober = StatusProber()
    pmtiles = f"{_BASE}/roads/roads.pmtiles"
    original_head = prober.head
    prober.head = lambda url: moved if url == pmtiles else original_head(url)  # type: ignore[method-assign]
    findings = validate_live(CatalogGraph.load(root), prober, base_url=_BASE)
    redirects = [f for f in findings if f.rule_id == LIV_OFF_HTTPS]
    assert len(redirects) == 1
    assert redirects[0].json_pointer is not None
    assert redirects[0].json_pointer.startswith("/links/")


def test_an_alternate_off_the_publish_host_is_listed_as_not_probed(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads", assets={"data": _s3_asset(_URL)})
    findings = validate_live(CatalogGraph.load(catalog.write()), StatusProber(), base_url=_BASE)
    note = next(f for f in findings if f.severity is Severity.INFO)
    assert note.rule_id == LIV_UNAVAILABLE
    assert "roads/collection.json#/assets/data" in note.message


def test_tests_without_the_network_marker_cannot_resolve_other_hosts() -> None:
    with pytest.raises(OSError, match="reached the network"):
        socket.getaddrinfo("example.com", 443)


def test_two_spellings_of_one_link_are_asked_and_reported_once(catalog: CatalogBuilder) -> None:
    """The port, the case of the host, and a fragment name no other file; the path and query do."""
    missing = [
        "https://data.example.org:8443/x",
        " HTT\tPS://DATA.example.org:08443/x#part",
        "https://data.example.org:8443/X",
        "https://data.example.org:8443/x?v=1",
    ]
    catalog.collection("roads", links=[{"rel": "about", "href": href} for href in missing])

    class _Missing(FakeProber):
        def head(self, url: str) -> ProbeResponse:
            self.head_calls.append(url)
            return ProbeResponse(404 if "/x" in url.lower() else 200, {})

    prober = _Missing()
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, prober, base_url="https://data.example.org:08443/")

    asked = sorted(url for url in prober.head_calls if "/x" in url.lower())
    host = "https://data.example.org:8443"
    assert asked == [f"{host}/X", f"{host}/x", f"{host}/x?v=1"]
    assert sum(f.rule_id == LIV_LINK_TARGET and "/x" in f.message.lower() for f in findings) == 3


@pytest.mark.parametrize("answer", [503, None, "moved", "blocked"])
@pytest.mark.parametrize("host", ["data.example.org", "upstream.example"])
@pytest.mark.parametrize("strict", [False, True])
def test_strict_covers_the_metadata_of_a_zarr_store_on_the_publish_host(
    catalog: CatalogBuilder, answer: object, host: str, *, strict: bool
) -> None:
    class _NoStore(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            if not url.endswith("zarr.json"):
                return super().get_range(url)
            if answer is None:
                raise OSError("connection reset")
            headers = {"access-control-allow-origin": "*"}
            if answer == "moved":
                return ProbeResponse(302, headers, failed="https://cdn.example/x, which failed")
            hop = ProbeResponse(302, {}, url=url)
            return ProbeResponse(503, headers, redirects=(hop,) if answer == "blocked" else ())

    graph = _graph_with_store(catalog, f"https://{host}/z.zarr")
    findings = validate_live(graph, _NoStore(), base_url=_BASE, strict=strict)

    errors = [f.rule_id for f in findings if f.severity is Severity.ERROR]
    assert errors == ([LIV_UNAVAILABLE] if strict and host in _BASE else [])
    assert [f.severity for f in findings if f.rule_id == ZAR_CORS] == [
        Severity.WARNING if answer == "blocked" else Severity.INFO
    ]


def test_a_store_with_an_https_alternate_on_another_host_is_not_listed_as_unprobed(
    catalog: CatalogBuilder,
) -> None:
    other = {"https": {"href": "https://cdn.example/x.zarr"}}
    asset = {"href": "s3://b/x.zarr", "type": "application/vnd.zarr; version=3", "alternate": other}
    catalog.collection("roads", assets={"z": asset})
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, FakeProber(), base_url=_BASE)
    assert not [f for f in findings if "not probed" in f.message]


def test_a_self_link_that_differs_by_its_credentials_says_so(catalog: CatalogBuilder) -> None:
    root = _self_linked_tree(catalog, "https://user:secret@data.example.org/cat/catalog.json")
    findings = validate_live(CatalogGraph.load(root), FakeProber(), base_url=_BASE)
    (finding,) = [f for f in findings if f.rule_id == LIV_SELF_BASE]
    assert "the link has a user name or a password" in finding.message
    assert "secret" not in f"{finding.message} {finding.actual}"


def test_two_spellings_of_one_zarr_store_are_asked_once(catalog: CatalogBuilder) -> None:
    hrefs = ["./x.zarr", "https://DATA.example.org:443/cat/roads/x.zarr"]
    kind = "application/vnd.zarr; version=3"
    assets = {f"z{i}": {"href": href, "type": kind} for i, href in enumerate(hrefs)}
    catalog.collection("roads", assets=assets)

    class _Counts(FakeProber):
        def __init__(self) -> None:
            super().__init__()
            self.stores: list[str] = []

        def get_range(self, url: str) -> ProbeResponse:
            self.stores += [url] if url.endswith("zarr.json") else []
            return super().get_range(url)

    prober = _Counts()
    graph = CatalogGraph.load(catalog.write())
    validate_live(graph, prober, base_url="https://data.example.org:443/cat/")
    assert prober.stores == ["https://data.example.org/cat/roads/x.zarr/zarr.json"]


@pytest.mark.parametrize("drops", [False, True])
def test_a_denied_document_leaves_the_host_to_the_next_one(
    catalog: CatalogBuilder, *, drops: bool
) -> None:
    asked: list[str] = []

    class _Denies(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            asked.append(url)
            if len(asked) > 1 and drops:
                raise OSError("connection reset")
            return ProbeResponse(403 if len(asked) == 1 else 200, {})

    catalog.collection("roads", assets={})
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, _Denies(), base_url=_BASE)
    assert len(asked) == 2
    assert (LIV_CORS_ORIGIN in {f.rule_id for f in findings}) is not drops
    assert any("denied access with 403" in f.message for f in findings)


@pytest.mark.parametrize("fragment", ["", "#map"])
def test_an_asset_without_a_type_is_read_in_ranges_when_a_pmtiles_link_names_it(
    catalog: CatalogBuilder, fragment: str
) -> None:
    url = f"{_BASE}x.bin"

    class _Whole(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            return replace(super().get_range(url), status=200)

    link = {"rel": "pmtiles", "href": url + fragment}
    catalog.collection("roads", assets={"x": {"href": url}}, links=[link])
    graph = CatalogGraph.load(catalog.write())
    findings = validate_live(graph, _Whole(), base_url=_BASE)
    assert [f.rule_id for f in findings if f.severity is Severity.ERROR] == [LIV_RANGE]


@pytest.mark.parametrize("href", ["https:cdn.example/x.zarr", "https://:8443/x.zarr"])
def test_a_zarr_href_without_a_host_is_not_asked(catalog: CatalogBuilder, href: str) -> None:
    graph = _graph_with_store(catalog, href)
    prober = FakeProber()
    validate_live(graph, prober)
    assert not any("x.zarr" in url for url in prober.range_calls)


@pytest.mark.parametrize("live", [None, False])
def test_strict_without_the_live_pass_is_refused(
    catalog: CatalogBuilder, live: bool | None
) -> None:
    with pytest.raises(ValueError, match="live_strict needs the live pass"):
        validate(catalog.write(), options=ValidationOptions(live=live, live_strict=True))


def test_the_store_past_the_limit_is_named_as_not_checked(catalog: CatalogBuilder) -> None:
    kind = "application/vnd.zarr; version=3"
    assets = {
        f"z{i:03}": {"href": f"https://h.example/{i:03}.zarr", "type": kind}
        for i in range(_MAX_ZARR_PROBES + 1)
    }
    catalog.collection("roads", assets=assets)
    findings = validate_live(CatalogGraph.load(catalog.write()), FakeProber())
    (limit,) = [f for f in findings if "the pass probes" in f.message]
    assert limit.json_pointer == f"/assets/z{_MAX_ZARR_PROBES:03}/href"
    assert "the limit left out 1 store(s), this one first" in limit.message


@pytest.mark.parametrize("strict", [False, True])
def test_the_stores_of_the_publish_host_come_first(catalog: CatalogBuilder, strict: bool) -> None:
    kind = "application/vnd.zarr; version=3"
    hrefs = [f"https://up.example/{i}.zarr" for i in range(_MAX_ZARR_PROBES)] + ["./own.zarr"]
    assets = {f"z{i:03}": {"href": href, "type": kind} for i, href in enumerate(hrefs)}
    catalog.collection("roads", assets=assets)

    class _Down(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            if "own.zarr" in url:
                raise OSError("connection reset")
            return super().get_range(url)

    findings = validate_live(
        CatalogGraph.load(catalog.write()), _Down(), base_url=_BASE, strict=strict
    )
    assert any("connection reset" in f.message for f in findings)
    own = [f.severity for f in findings if "own.zarr" in f.message]
    assert (Severity.ERROR in own) == strict
