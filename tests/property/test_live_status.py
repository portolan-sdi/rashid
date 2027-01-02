"""The live pass judges each asset by its HTTP status before it reads any length."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import validate_live
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import (
    LIV_HEAD_LENGTH,
    LIV_NOT_SERVED,
    LIV_RANGE,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse
from rashid_core.model import Severity
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://data.example.org/"
_GOOD = {
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "*",
    "access-control-expose-headers": "*",
    "accept-ranges": "bytes",
}
_MISSING = (404, 410)
_BUSY = (429, 500, 502, 503, 504)
_DENIED = (401, 403)
# 304, 405, 416 and 501 refuse the HEAD alone: the ranged GET of the same file succeeds.
_STATUSES = st.sampled_from([200, 200, 200, *_MISSING, *_BUSY, *_DENIED, 304, 405, 416, 501])


@dataclass(frozen=True)
class _Served:
    """One declared asset and what the host answers for it."""

    partial_read: bool
    declared: int | None
    status: int
    length: int | None
    get: int | None = None  # what the ranged GET answers whatever the HEAD says

    def ranged(self) -> int:
        """The status of the ranged GET."""
        if self.get is not None:
            return self.get
        return self.status if self.status in (*_MISSING, *_BUSY, *_DENIED) else 206


_ASSETS = st.lists(
    st.builds(
        _Served,
        partial_read=st.booleans(),
        declared=st.sampled_from([None, 9, 100]),
        status=_STATUSES,
        length=st.sampled_from([None, 9, 100]),
        get=st.sampled_from([None, None, 500, 503, 501]),
    ),
    min_size=1,
    max_size=6,
)


class _Host:
    """A host with a correct policy on every file it has, and bare answers for the rest."""

    def __init__(self, files: dict[str, _Served]) -> None:
        self.files = files

    def get_range(self, url: str) -> ProbeResponse:
        status = self.files[url].ranged()
        return ProbeResponse(status, _GOOD if status in (206, 501) else {})

    def head(self, url: str) -> ProbeResponse:
        served = self.files.get(url)
        if served is None:  # a metadata document of the catalog
            return ProbeResponse(200, {"content-length": "1"})
        length = {} if served.length is None else {"content-length": str(served.length)}
        return ProbeResponse(served.status, length)

    def preflight(self, url: str) -> ProbeResponse:
        settled = self.files[url].ranged() in (206, 501, *_DENIED)
        return ProbeResponse(204, _GOOD) if settled else ProbeResponse(self.files[url].status, {})


def _declare(served: _Served, url: str) -> dict[str, Any]:
    asset: dict[str, Any] = {
        "href": url,
        "type": PARQUET_MEDIA_TYPE if served.partial_read else "image/png",
        "roles": ["data"],
    }
    if served.declared is not None:
        asset["file:size"] = served.declared
    return asset


def _expected_rule(served: _Served) -> str | None:
    """The one check that reports the asset itself, read off its status alone where that settles it."""
    if served.status in _MISSING:
        return LIV_NOT_SERVED
    if served.status in _BUSY:
        return LIV_UNAVAILABLE
    if served.status in _DENIED or not served.partial_read:  # the host reports a denial once
        return None
    sized = served.length is not None and served.declared in (None, served.length)
    return None if served.status == 200 and sized else LIV_HEAD_LENGTH


def _range_fails(assets: list[_Served]) -> bool:
    """Whether the partial-read files show that the host cannot serve a range."""
    partial = [served for served in assets if served.partial_read]
    if not partial:
        return False
    first, *rest = partial
    if first.ranged() in _DENIED:  # the denied file stands for the host, and no other is asked
        return False
    # Another file answers for the host only if its HEAD did.
    tried = [first, *(s for s in rest if s.status not in (*_MISSING, *_BUSY))]
    refused = False
    for served in tried:
        answer = served.ranged()
        if answer in (206, 501):
            return answer == 501
        refused = refused or (served.status == 200 and answer >= 500)
    return refused


@example(assets=[_Served(True, None, 403, None, get=503)], based=True)
@example(assets=[_Served(True, 100, 404, 100, get=503)], based=True)
@example(assets=[_Served(True, 100, 200, 100, get=500)] * 3, based=True)
@example(assets=[_Served(True, None, 200, 9, get=503), _Served(True, None, 403, None)], based=True)
@example(
    assets=[
        _Served(True, None, 200, 9, get=503),
        _Served(True, None, 403, None),
        _Served(True, None, 200, 9),
    ],
    based=True,
)
@given(assets=_ASSETS, based=st.booleans())
def test_each_asset_is_judged_by_its_status_first(assets: list[_Served], *, based: bool) -> None:
    """A missing file gives one not-served finding, and only a served file a size mismatch.

    The host's CORS policy is correct, so the one host finding is a range no file can be read by.
    """
    files = {f"{_BASE}{index}.bin": served for index, served in enumerate(assets)}
    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        declared = {f"a{i}": _declare(s, url) for i, (url, s) in enumerate(files.items())}
        catalog.collection("roads", assets=declared)
        graph = CatalogGraph.load(catalog.write())
        findings = validate_live(graph, _Host(files), base_url=_BASE if based else None)

    warned = [f for f in findings if f.severity is not Severity.INFO]
    asset_rules = {LIV_UNAVAILABLE, LIV_HEAD_LENGTH, LIV_NOT_SERVED}
    hosted = [f.rule_id for f in warned if f.rule_id not in asset_rules]
    assert hosted == ([LIV_RANGE] if _range_fails(assets) else [])
    for status in _DENIED:
        names = [f"(asset 'a{i}', role data)" for i, s in enumerate(assets) if s.status == status]
        denials = [f.message for f in warned if f"denied access with {status}" in f.message]
        assert len(denials) == min(1, len(names))
        assert all(f"to {len(names)} file(s)" in message for message in denials)
        assert all(name in message for message in denials for name in names)
    for index, served in enumerate(assets):
        own = [f for f in warned if f.message.startswith(f"asset 'a{index}'")]
        rule = _expected_rule(served)
        if served.status not in _BUSY:  # a failing GET may add its own warning
            own = [
                f for f in own if f.rule_id != LIV_UNAVAILABLE or "a ranged GET of" not in f.message
            ]
        assert [f.rule_id for f in own] == ([] if rule is None else [rule])
        if served.status != 200:
            assert all("does not match" not in f.message for f in own)
        if rule == LIV_NOT_SERVED:
            assert own[0].json_pointer == f"/assets/a{index}/href"
            assert own[0].severity is (Severity.ERROR if based else Severity.WARNING)


_LENGTHS = st.one_of(
    st.text(),
    st.text(st.characters(categories=["N"]), min_size=1),
    st.integers(min_value=0, max_value=6000).map(lambda digits: "9" * digits),
    st.integers(min_value=0, max_value=30).map(lambda zeros: "0" * zeros + "100"),
)


@example(length="\N{SUPERSCRIPT TWO}")
@example(length="9" * 5000)
@example(length="\u0661\u0660\u0660")  # Arabic digits, which int reads as 100
@example(length="0" * 17 + "100")
@given(length=_LENGTHS)
def test_any_content_length_is_judged_and_none_raises(length: str) -> None:
    """The header is foreign text: it either states the declared size or gives one finding."""
    url = f"{_BASE}0.bin"
    served = _Served(True, 100, 200, None)

    class _Stated(_Host):
        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"content-length": length})

    with TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp))
        catalog.collection("roads", assets={"a0": _declare(served, url)})
        graph = CatalogGraph.load(catalog.write())
        findings = validate_live(graph, _Stated({url: served}))

    warned = [f.rule_id for f in findings if f.severity is not Severity.INFO]
    states_100 = length.endswith("100") and not length[:-3].strip("0")
    assert warned == ([] if states_100 else [LIV_HEAD_LENGTH])
