"""PTL-LIV-011: a served Content-Type is judged by the format it names, once per host and type."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import LiveCoverage, Severity, validate_live
from rashid_core._media import (
    COG_MEDIA_TYPE,
    PARQUET_MEDIA_TYPE,
    PMTILES_MEDIA_TYPE,
    serves_declared_type,
)
from rashid_core.catalog import CatalogGraph
from rashid_core.ids import LIV_LINK_TARGET, LIV_MEDIA_TYPE
from rashid_core.live import ProbeResponse
from tests.conftest import CatalogBuilder

pytestmark = pytest.mark.unit

_BASE = "https://pub.example/c/"
_OFFICE = "application/vnd.openxmlformats-officedocument"
#: Formats whose types never match each other.
_FORMATS = [
    "application/vnd.pmtiles",
    PARQUET_MEDIA_TYPE,
    COG_MEDIA_TYPE,
    "image/png",
    "text/markdown",
    "application/json",
]
_SPELLING = st.sampled_from([str, str.upper, lambda t: f" {t} ", lambda t: f"{t}; charset=UTF-8"])


def _graph(builder: CatalogBuilder) -> CatalogGraph:
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    return CatalogGraph.from_documents(Path("catalog"), documents)


@pytest.mark.parametrize(
    ("declared", "served"),
    [
        ("application/geo+json", "application/json"),
        ("application/vnd.mapbox.style+json", "text/json"),
        ("application/json", "application/geo+json"),
        ("text/markdown", "text/plain; charset=utf-8"),
        ("text/csv", "text/plain"),
        ("text/xml", "application/xml"),
        ("application/iso19139+xml", "application/xml"),
        (PARQUET_MEDIA_TYPE, "application/x-parquet"),
        ("image/jpeg", "image/jpg"),
        (COG_MEDIA_TYPE, "image/tiff"),
        (COG_MEDIA_TYPE, "image/tif"),
        ("application/octet-stream", "image/png"),
        (None, "image/png"),
        ("image/png", ""),
    ],
)
def test_one_format_has_several_names(declared: object, served: str) -> None:
    assert serves_declared_type(declared, served)


@pytest.mark.parametrize(
    ("declared", "served"),
    [
        ("application/vnd.pmtiles", "application/octet-stream"),
        ("text/markdown", "text/html; charset=utf-8"),
        (PARQUET_MEDIA_TYPE, "text/plain"),
        ("application/json", "text/html"),
        ("image/png", "image/jpeg"),
        (f"{_OFFICE}.wordprocessingml.document", f"{_OFFICE}.spreadsheetml.sheet"),
    ],
)
def test_another_format_is_another_type(declared: str, served: str) -> None:
    assert not serves_declared_type(declared, served)


@given(
    files=st.lists(
        st.tuples(
            st.sampled_from(_FORMATS), st.sampled_from([*_FORMATS, "text/html", None]), _SPELLING
        ),
        max_size=14,
    )
)
def test_each_declared_type_gives_at_most_one_warning(
    files: list[tuple[str, str | None, object]],
) -> None:
    """It counts every file with another type, whatever the spelling, and no other file."""

    class _Host:
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(404, {})

        def head(self, url: str) -> ProbeResponse:
            name = url.removeprefix(f"{_BASE}t/")
            served, spell = files[int(name)][1:] if name.isdigit() else (None, None)
            typed = {"content-type": spell(served)} if served and callable(spell) else {}
            return ProbeResponse(200, {"content-length": "1", **typed})

        preflight = get_range

    builder = CatalogBuilder(Path("catalog"))
    builder.collection(
        "t", assets={f"a{i}": {"href": f"./{i}", "type": file[0]} for i, file in enumerate(files)}
    )
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    coverage = LiveCoverage()

    found = validate_live(graph, _Host(), base_url=_BASE, coverage=coverage)

    warnings = [f for f in found if f.rule_id == LIV_MEDIA_TYPE]
    assert {f.severity for f in warnings} <= {Severity.WARNING}
    counts: dict[str, int] = {}
    for declared, served, _spell in files:
        if served not in (None, declared):
            base = declared.partition(";")[0]
            counts[base] = counts.get(base, 0) + 1
    assert sorted(str(f.expected) for f in warnings) == sorted(counts)
    assert all(f"serves {counts[str(f.expected)]} file(s)" in f.message for f in warnings)
    compared = sum(served is not None for _declared, served, _spell in files)
    # The collection's own links have a type too, and their HEADs state none.
    assert coverage.checks["content_type"] == ("sampled" if compared else "not_run")


def test_each_declaration_for_one_url_is_compared() -> None:
    url = "https://host.example/x"
    types = {"a": "image/png", "b": "image/jpeg"}
    builder = CatalogBuilder(Path("catalog"))
    builder.collection(
        "t",
        assets={key: {"href": url, "type": name} for key, name in types.items()},
        links=[{"rel": "pmtiles", "href": f"{url}.pmtiles", "type": PMTILES_MEDIA_TYPE}],
    )
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }

    class _Png:
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(206, {"accept-ranges": "bytes"})

        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"content-type": "image/png", "content-length": "1"})

        preflight = get_range

    found = validate_live(CatalogGraph.from_documents(Path("catalog"), documents), _Png())
    assert [f.expected for f in found if f.rule_id == LIV_MEDIA_TYPE] == [
        PMTILES_MEDIA_TYPE,
        "image/jpeg",
    ]


def test_a_crawled_link_does_not_hide_the_head_of_an_asset() -> None:
    builder = CatalogBuilder(Path("catalog"))
    asset = {"href": f"{_BASE}x.md#part", "type": "text/markdown", "roles": ["data"]}
    link = {"rel": "describedby", "href": f"{_BASE}x.md", "type": "text/markdown"}
    builder.collection("t", assets={"x": asset}, links=[link])

    class _Html:
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"access-control-allow-origin": "*"})

        def head(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"content-type": "text/html"})

        preflight = get_range

    known = {f"{_BASE}x.md": 200}
    found = validate_live(_graph(builder), _Html(), base_url=_BASE, known_statuses=known)
    assert "text/markdown" in [f.expected for f in found if f.rule_id == LIV_MEDIA_TYPE]


@pytest.mark.parametrize("status", [200, 404, 503])
def test_every_type_that_a_link_declares_is_compared_with_a_served_file(status: int) -> None:
    """Also when the first link to the URL has no type; the page of an error has its own type."""
    builder = CatalogBuilder(Path("catalog"))
    url = f"{_BASE}x"
    types: list[dict[str, Any]] = [
        {},
        {"type": "text/html"},
        {"type": "text/csv"},
        {"type": "text/csv"},
        {"type": []},
    ]
    builder.collection("t", links=[{"rel": "about", "href": url, **typed} for typed in types])

    class _Html:
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(200, {"access-control-allow-origin": "*"})

        def head(self, url: str) -> ProbeResponse:
            typed = {"content-type": "text/html"} if url == f"{_BASE}x" else {}
            return ProbeResponse(status if typed else 200, typed)

        preflight = get_range

    found = validate_live(_graph(builder), _Html(), base_url=_BASE)
    wrong = [f.expected for f in found if f.rule_id == LIV_MEDIA_TYPE]
    assert wrong == (["text/csv"] if status == 200 else [])
    assert sum(f.rule_id == LIV_LINK_TARGET for f in found) == (status != 200)


def test_the_type_of_a_pmtiles_link_is_compared_also_when_an_asset_has_its_url() -> None:
    """With one declaration in two spellings, and without a publish base."""
    url = "https://host.example/x"
    builder = CatalogBuilder(Path("catalog"))
    builder.collection(
        "t",
        assets={"a": {"href": url}, "b": {"href": url}},
        links=[
            {"rel": "pmtiles", "href": f"{url}#part", "type": PMTILES_MEDIA_TYPE.upper()},
            {"rel": "pmtiles", "href": url, "type": PMTILES_MEDIA_TYPE},
            {"rel": "pmtiles", "href": "./y", "type": PMTILES_MEDIA_TYPE},
        ],
    )

    class _Bytes:
        def get_range(self, url: str) -> ProbeResponse:
            return ProbeResponse(206, {"accept-ranges": "bytes"})

        def head(self, url: str) -> ProbeResponse:
            served = "application/octet-stream"
            return ProbeResponse(200, {"content-type": served, "content-length": "1"})

        preflight = get_range

    coverage = LiveCoverage()
    found = validate_live(_graph(builder), _Bytes(), coverage=coverage)
    assert [f.expected for f in found if f.rule_id == LIV_MEDIA_TYPE] == [PMTILES_MEDIA_TYPE]
    assert coverage.checks["content_type"] == "run"


def test_a_page_in_place_of_another_xml_file_is_another_format() -> None:
    assert not serves_declared_type("image/svg+xml", "application/xhtml+xml")
    assert serves_declared_type("application/xml", "application/xhtml+xml")
