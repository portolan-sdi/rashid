"""PTL-AST-003: absent file fields warn only on data that the publisher hosts (PORTO-CORE-028)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity
from rashid_core._stac import asset_refers_to_self
from rashid_core.catalog import CatalogGraph
from rashid_core.rules.assets import AssetFileFieldsRule
from tests.conftest import CatalogBuilder, default_asset

pytestmark = pytest.mark.integration

# Small pool, so that equal hosts are common; some hosts contain or extend another.
_HOSTS = st.sampled_from(
    ["pub.example", "pub.example.org", "a.pub.example", "pub.example:8443", "up.example"]
)
_PATHS = st.sampled_from(["", "catalog/", "catalog/t/", "pub.example/", "a b/", "%E6%9D%B1/"])


@st.composite
def _spelled(draw: st.DrawFn, host: str) -> str:
    """The same authority in another spelling: letter case, or the explicit default port."""
    name = draw(st.sampled_from([host, host.upper()]))
    return name if ":" in name else name + draw(st.sampled_from(["", ":443"]))


#: The hosts that the root ``self`` link, the crawl, and ``--live-base-url`` give, each optional.
_Known = tuple[str | None, str | None, str | None]
_KNOWN_HOSTS = st.tuples(st.none() | _HOSTS, st.none() | _HOSTS, st.none() | _HOSTS)


def _severities(asset: dict[str, Any], known: _Known) -> list[Severity]:
    self_host, base_host, live_host = known
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"x": asset})
    root = builder.build()
    if self_host is not None:
        root["links"].append({"rel": "self", "href": f"https://{self_host}/c/catalog.json"})
    documents = {"catalog.json": root, "t/collection.json": builder.collections[0].build()}
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    graph.base_url = f"https://{base_host}/c/" if base_host is not None else None
    graph.live_base_url = f"https://{live_host}/c/" if live_host is not None else None
    (node,) = graph.iter("collection")
    return [finding.severity for finding in AssetFileFieldsRule().check(node, graph)]


@st.composite
def _incomplete_assets(draw: st.DrawFn) -> tuple[dict[str, Any], int]:
    """An asset that lacks one or both file fields, and how many it lacks."""
    absent = draw(st.sets(st.sampled_from(["file:size", "file:checksum"]), min_size=1))
    return {key: value for key, value in default_asset().items() if key not in absent}, len(absent)


@given(st.data(), _incomplete_assets(), _PATHS, _KNOWN_HOSTS)
def test_severity_depends_only_on_whether_the_host_matches(
    data: st.DataObject,
    incomplete: tuple[dict[str, Any], int],
    path: str,
    known: _Known,
) -> None:
    asset, absent = incomplete
    named = [host for host in known if host is not None]
    # Half of the draws reuse a known host, so that both outcomes are common.
    host = data.draw(st.sampled_from(named) | _HOSTS if named else _HOSTS)
    scheme = data.draw(st.sampled_from(["https:", ""]))
    asset["href"] = f"{scheme}//{data.draw(_spelled(host))}/{path}x.parquet"
    expected = Severity.WARNING if host in known else Severity.INFO
    for role in ("data", "source"):
        assert _severities({**asset, "roles": [role]}, known) == [expected] * absent


@given(_incomplete_assets(), st.lists(_HOSTS, min_size=1, max_size=4), _KNOWN_HOSTS)
def test_any_https_copy_on_a_known_host_makes_it_hosted(
    incomplete: tuple[dict[str, Any], int],
    hosts: list[str],
    known: _Known,
) -> None:
    asset, absent = incomplete
    asset["href"] = "s3://bucket/x.parquet"
    asset["alternate"] = {
        f"copy-{i}": {"href": f"https://{host}/x.parquet"} for i, host in enumerate(hosts)
    }
    expected = Severity.INFO if set(hosts).isdisjoint(known) else Severity.WARNING
    assert _severities(asset, known) == [expected] * absent


@given(_incomplete_assets(), _PATHS, _KNOWN_HOSTS)
def test_a_relative_href_is_always_hosted(
    incomplete: tuple[dict[str, Any], int], path: str, known: _Known
) -> None:
    asset, absent = incomplete
    asset["href"] = f"./{path}x.parquet"
    assert _severities(asset, known) == [Severity.WARNING] * absent


@given(
    bases=st.permutations(["crawl", "live", "self"]),
    count=st.integers(0, 3),
    role=st.sampled_from(["data", "source"]),
)
def test_every_known_base_shows_a_self_reference(bases: list[str], count: int, role: str) -> None:
    """One known base is enough, whichever way rashid learned it; with none the host is unknown."""
    known = set(bases[:count])
    builder = CatalogBuilder(Path("catalog"))
    href = "https://pub.example/c/t/collection.json"
    builder.collection("t", assets={"x": {"href": href, "roles": [role]}})
    root = builder.build()
    if "self" in known:
        root["links"].append({"rel": "self", "href": "https://pub.example/c/catalog.json"})
    graph = CatalogGraph.from_documents(
        Path("catalog"),
        {"catalog.json": root, "t/collection.json": builder.collections[0].build()},
    )
    graph.base_url = "https://pub.example/c/" if "crawl" in known else None
    graph.live_base_url = "https://pub.example/c/" if "live" in known else None
    (node,) = graph.iter("collection")

    assert asset_refers_to_self(node, href, graph) is bool(known)
