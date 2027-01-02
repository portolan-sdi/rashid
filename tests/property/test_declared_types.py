"""PTL-AST-014: a declared type is judged by the suffix of its href, and source.coop is a page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core._media import (
    COG_MEDIA_TYPE,
    PARQUET_MEDIA_TYPE,
    PMTILES_MEDIA_TYPE,
    is_raster_data_asset,
    suffix_media_type,
)
from rashid_core.catalog import CatalogGraph
from rashid_core.model import Finding, Severity
from rashid_core.rule import Rule
from rashid_core.rules.assets import CogMediaTypeRule, DeclaredTypeRule
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

#: Every type that is right for each suffix.
_RIGHT = {
    ".md": ["text/markdown", "text/plain"],
    ".json": ["application/json", "application/vnd.mapbox.style+json", "application/geo+json"],
    ".geojson": ["application/geo+json", "application/json"],
    ".csv": ["text/csv", "text/plain"],
    ".parquet": [PARQUET_MEDIA_TYPE, "application/x-parquet"],
    ".pmtiles": [PMTILES_MEDIA_TYPE],
    ".tif": [COG_MEDIA_TYPE, "image/tiff; application=geotiff"],
    ".png": ["image/png"],
    ".jpg": ["image/jpeg", "image/jpg"],
}
_TYPES = sorted({name for names in _RIGHT.values() for name in names})
_SPELLING = st.sampled_from([str, str.upper, str.title])


def _check(
    asset: dict[str, Any], link: dict[str, Any] | None = None, rule: type[Rule] = DeclaredTypeRule
) -> list[Finding]:
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"x": asset})
    collection = builder.collections[0].build()
    if link is not None:
        collection["links"] = [link]
    documents = {"catalog.json": builder.build(), "t/collection.json": collection}
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    (node,) = graph.iter("collection")
    return list(rule().check(node, graph))


@given(
    suffix=st.sampled_from(sorted(_RIGHT)),
    spell=_SPELLING,
    declared=st.sampled_from(_TYPES),
    query=st.sampled_from(["", "?", "?f=pjson"]),
    fragment=st.sampled_from(["", "#part", "#a?b"]),
)
def test_a_type_is_reported_when_the_suffix_stands_for_another_format(
    suffix: str, spell: Any, declared: str, query: str, fragment: str
) -> None:
    found = _check({"href": f"./x{spell(suffix)}{query}{fragment}", "type": declared})

    allowed = declared in _RIGHT[suffix] or ("json" in suffix and "json" in declared)  # one family
    plain = declared == "text/plain" and suffix in (".md", ".csv")
    assert bool(found) is not (allowed or plain or bool(query))
    assert all(f.severity is Severity.WARNING and f.actual == declared for f in found)


@pytest.mark.parametrize(
    "asset",
    [
        {"href": "./x.md"},
        {"href": "./x.md", "type": ""},
        {"href": "./x", "type": "application/json"},
        {"href": "./x.csv", "type": "application/octet-stream"},
        {"href": "./x.vrt", "type": "application/xml"},
        {"href": "https://github.com/o/r/blob/main/README.md", "type": "text/html"},
        {"href": "./x.zarr/zarr.json", "type": "application/vnd.zarr; version=3"},
        {"href": "./x.tif", "type": "application/json", "roles": ["data"]},
        {"href": ["x.md"], "type": "application/json"},
        {"href": "./scene%2Etif", "type": "application/json", "roles": ["data"]},
        {"href": "https://h.example/export.csv/", "type": "application/json"},
        {"href": "https://source.coop/o/p/x.csv", "type": "application/octet-stream"},
        {"href": "s3://source.coop/org/x.parquet", "type": PARQUET_MEDIA_TYPE},
    ],
)
def test_a_type_that_the_suffix_cannot_judge_is_left_alone(asset: dict[str, Any]) -> None:
    assert _check(asset) == []


def test_an_escaped_tiff_suffix_is_judged_by_the_cog_rule() -> None:
    asset = {"href": "./scene%2Etif", "type": "application/json", "roles": ["data"]}
    assert len(_check(asset, rule=CogMediaTypeRule)) == 1


@pytest.mark.parametrize(
    ("asset", "expected"),
    [
        ({"href": "./x%2Emd", "type": "application/json"}, "text/markdown"),
        ({"href": "./x.tif", "type": "image/png", "roles": ["source"]}, "image/tiff"),
        ({"href": "./x.parquet", "type": COG_MEDIA_TYPE, "roles": ["data"]}, PARQUET_MEDIA_TYPE),
    ],
)
def test_the_suffix_gives_the_expected_type(asset: dict[str, Any], expected: str) -> None:
    (finding,) = _check(asset)
    assert finding.expected == expected


_PAGE = "https://source.coop/org/product"
_ASSET = {"href": "./x.parquet", "type": PARQUET_MEDIA_TYPE}


def test_a_source_coop_page_is_flagged_with_the_data_host() -> None:
    entry = {"href": f"{_PAGE}/README.md", "type": "text/markdown", "rel": "describedby"}

    by_asset, by_link = _check(entry, entry)

    assert (by_asset.json_pointer, by_link.json_pointer) == ("/assets/x/href", "/links/0/href")
    for finding in (by_asset, by_link):
        assert "https://data.source.coop/org/product/README.md" in str(finding.fix_hint)


@pytest.mark.parametrize(
    "link",
    [
        {"rel": "license", "href": f"{_PAGE}/LICENSE.md"},
        {"rel": "via", "href": _PAGE, "type": "text/html"},
        {"rel": "via", "href": "https://source.coop/api/v1/products", "type": "application/json"},
        {
            "rel": "describedby",
            "href": f"https://data.{_PAGE[8:]}/README.md",
            "type": "text/markdown",
        },
    ],
)
def test_a_link_that_leads_where_it_says_is_left_alone(link: dict[str, Any]) -> None:
    assert _check(_ASSET, link) == []


def test_a_directory_has_no_suffix() -> None:
    assert suffix_media_type("https://h/export.csv%2F") is None
    assert suffix_media_type("https://h/a%2Fexport.csv") == "text/csv"


def test_inline_data_has_no_file_name() -> None:
    href = "data:text/csv,filename%0Ascene%2Etif"
    assert suffix_media_type(href) is None
    assert not is_raster_data_asset({"href": href, "type": "text/csv", "roles": ["data"]})


@pytest.mark.parametrize("href", [_PAGE, f"{_PAGE}/exports.csv/", f"{_PAGE}/exports.csv%2F"])
def test_a_source_coop_directory_gets_no_file_url(href: str) -> None:
    (finding,) = _check({"href": href, "type": "application/json"})
    assert "data.source.coop" not in str(finding.fix_hint)


@pytest.mark.parametrize(
    ("alternate", "found"),
    [
        ({"href": f"{_PAGE}/x.parquet"}, 1),
        ({"href": f"{_PAGE}/x.parquet", "type": "text/html"}, 0),
        ({"href": "https://data.source.coop/org/product/x.parquet"}, 0),
    ],
)
@pytest.mark.parametrize("href", ["s3://bucket/x.parquet", "./x.parquet"])
def test_a_source_coop_page_is_flagged_as_the_alternate_that_is_read(
    href: str, alternate: dict[str, str], found: int
) -> None:
    others = {"other": "not an object", "ftp": {"href": "ftp://h.example/x"}, "https": alternate}
    findings = _check({**_ASSET, "href": href, "alternate": others})
    assert len(findings) == (found if href.startswith("s3") else 0)
    for finding in findings:
        assert finding.json_pointer == "/assets/x/alternate/https/href"
        assert "https://data.source.coop/org/product/x.parquet" in str(finding.fix_hint)


@pytest.mark.parametrize(
    ("role", "expected"),
    [("style", "application/vnd.mapbox.style+json"), ("metadata", "application/json")],
)
def test_the_hint_for_a_style_is_the_type_that_the_style_rule_accepts(
    role: str, expected: str
) -> None:
    (finding,) = _check({"href": "./style.json", "type": "text/css", "roles": [role]})
    assert finding.expected == expected
    assert expected in str(finding.fix_hint)
