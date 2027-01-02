"""Live and fetch regressions through the CLI."""

from __future__ import annotations

from typing import Any

import pytest

from tests._https import HttpsServer, Route, _Handler
from tests.conftest import CatalogBuilder
from tests.integration.test_href_behavior import _check

pytestmark = pytest.mark.integration


def _check_parquet(
    catalog: CatalogBuilder, href: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Check a catalog with one partial-read asset at ``href``; return the live findings."""
    asset = {
        "href": href,
        "type": "application/vnd.apache.parquet",
        "roles": ["data"],
        "file:size": 1000,
    }
    catalog.collection("roads", assets={"data": asset})
    report = _check(catalog.write(), "--no-data", "--live")
    return report, [f for f in report["findings"] if f["rule_id"].startswith("PTL-LIV-")]


@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("length", [True, False], ids=["error-length", "no-length"])
def test_denied_probes_are_inaccessible(
    catalog: CatalogBuilder,
    https_server: HttpsServer,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    length: bool,
) -> None:
    def allow_preflight(handler: _Handler) -> None:
        handler.send_response(204)
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Access-Control-Allow-Methods", "GET, HEAD")
        handler.send_header("Access-Control-Allow-Headers", "*")
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    monkeypatch.setattr(_Handler, "do_OPTIONS", allow_preflight)
    https_server.routes["/private.bin"] = Route(status=status, body=b"denied", length=length)
    _report, findings = _check_parquet(catalog, https_server.url("private.bin"))
    warnings = [f for f in findings if f["severity"] != "info"]
    assert warnings, findings
    assert {f["rule_id"] for f in findings} == {"PTL-LIV-000"}, findings
    assert all(f["severity"] == "warning" and str(status) in f["message"] for f in warnings)


def test_one_host_and_status_gives_one_warning(
    catalog: CatalogBuilder, https_server: HttpsServer
) -> None:
    """The warning counts every file, names the first ones, and hides the query of each URL."""
    names = [f"p{index:02}.bin?sig=secret" for index in range(12)]
    for name in names:
        https_server.routes[f"/{name}"] = Route(status=403)
    asset = {"type": "application/vnd.apache.parquet", "roles": ["data", "overview"]}
    assets = {name[:3]: {**asset, "href": https_server.url(name)} for name in names}
    catalog.collection("roads", assets=assets)

    report = _check(catalog.write(), "--no-data", "--live")

    (finding,) = [f for f in report["findings"] if "denied access" in f["message"]]
    assert "to 12 file(s)" in finding["message"]
    assert "p00.bin (asset 'p00', role data, role overview)" in finding["message"]
    assert "p09.bin" in finding["message"]
    assert finding["message"].endswith(", and 2 more; the answer to the ranged GET was not checked")
    assert "secret" not in finding["message"]


def test_denied_get_still_checks_preflight(
    catalog: CatalogBuilder, https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    def deny_get(handler: _Handler) -> None:
        handler.send_response(403)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    monkeypatch.setattr(_Handler, "do_GET", deny_get)
    # HEAD succeeds, while OPTIONS omits the required preflight headers.
    https_server.routes["/data.bin"] = Route(body=b"x" * 1000)
    _report, findings = _check_parquet(catalog, https_server.url("data.bin"))
    assert {f["rule_id"] for f in findings} == {"PTL-LIV-000", "PTL-LIV-005"}, findings
    # A local tree names no publish base, so a hosting failure warns (PORTO-CORE-073).
    assert next(f for f in findings if f["rule_id"] == "PTL-LIV-005")["severity"] == "warning"


@pytest.mark.parametrize(
    "expected", [(405, "PTL-LIV-002"), (404, "PTL-LIV-009"), (500, "PTL-LIV-000")]
)
@pytest.mark.parametrize("length", [False, True], ids=["no-length", "error-length"])
def test_a_failed_head_is_reported_by_its_status(
    catalog: CatalogBuilder,
    https_server: HttpsServer,
    monkeypatch: pytest.MonkeyPatch,
    expected: tuple[int, str],
    length: bool,
) -> None:
    status, rule_id = expected

    def reject_head(handler: _Handler) -> None:
        handler.send_response(status)
        if length:
            handler.send_header("Content-Length", "6")
        handler.send_header("Connection", "close")
        handler.end_headers()

    monkeypatch.setattr(_Handler, "do_HEAD", reject_head)
    https_server.routes["/data.bin"] = Route(
        body=b"x" * 1000,
        headers={
            "Accept-Ranges": "bytes",
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Expose-Headers": "*",
            "Access-Control-Allow-Methods": "GET, HEAD",
            "Access-Control-Allow-Headers": "*",
        },
    )
    _report, findings = _check_parquet(catalog, https_server.url("data.bin"))
    hosting = [f for f in findings if f["severity"] != "info"]
    assert len(hosting) == 1, findings
    assert hosting[0]["rule_id"] == rule_id, findings
    assert str(status) in hosting[0]["message"]
    assert "does not match" not in hosting[0]["message"]
    assert hosting[0]["severity"] == "warning"
    assert {request.method for request in https_server.seen} == {"GET", "OPTIONS"}
