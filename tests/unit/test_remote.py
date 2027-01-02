"""URL mode: reading a published catalog by following its links, served from disk by a fake.

A test can drop a document from the host but not the tree, the fault URL mode exists to catch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest
from click.testing import CliRunner

from rashid_core import RulesConfig, ValidationOptions, validate
from rashid_core import remote as remote_mod
from rashid_core._href import is_catalog_url, split_catalog_url, wire_url
from rashid_core.catalog import CatalogGraph
from rashid_core.cli import main
from rashid_core.data.reader import FilesystemHttpReader, LocalOnlyReader
from rashid_core.ids import (
    GEN_MISSING_ROOT,
    GEN_PARTIAL_TREE,
    LIV_LINK_TARGET,
    LIV_SELF_BASE,
    LIV_UNAVAILABLE,
)
from rashid_core.live import ProbeResponse
from rashid_core.model import Severity
from rashid_core.registry import check_ids
from rashid_core.remote import (
    Crawl,
    Fetched,
    FetchError,
    _StoreFetcher,
    crawl,
)
from rashid_core.report import Report
from rashid_core.rules.collections import CollectionIdRule
from tests._https import HttpsServer, Route
from tests.conftest import (
    CatalogBuilder,
    add_catalog_beside_collection,
    default_asset,
    findings_for,
    mirror_providers,
    mutate_json,
    write_language_trees,
    write_organizing_catalog_layout,
)
from tests.unit.test_live import FakeProber, StatusProber

pytestmark = pytest.mark.unit

_BASE = "https://data.example.org/cat/"
_ROOT_URL = f"{_BASE}catalog.json"


class DirFetcher:
    """Serve a directory as if published under ``base``.

    ``missing`` paths answer 404 though on disk; ``broken`` paths raise, as a dead host does.
    """

    def __init__(
        self,
        root: Path,
        base: str = _BASE,
        missing: set[str] = frozenset(),  # type: ignore[assignment]
        broken: set[str] = frozenset(),  # type: ignore[assignment]
    ) -> None:
        self.root = root
        self.base = base
        self.missing = set(missing)
        self.broken = set(broken)
        self.calls: list[str] = []

    def get(self, url: str) -> Fetched:
        self.calls.append(url)
        assert url.startswith(self.base), url
        rel = unquote(urlsplit(url).path.removeprefix(urlsplit(self.base).path))
        if rel in self.broken:
            raise FetchError(f"GET {url}: connection refused")
        if rel in self.missing:
            return Fetched(status=404)
        path = self.root.joinpath(*rel.split("/"))
        if not path.is_file():
            return Fetched(status=404)
        return Fetched(status=200, body=path.read_bytes())


def _nested(catalog: CatalogBuilder) -> Path:
    """root -> sector catalog -> roads collection -> two items, all relative links."""
    sector = catalog.subcatalog("sector-1")
    roads = sector.collection("roads")
    roads.item("seg1")
    roads.item("seg2")
    return catalog.write()


def _rel_files(dest: Path) -> set[str]:
    return {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}


# --- URL parsing ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("https://h/cat", True),
        ("https://h/cat/catalog.json", True),
        ("http://h/cat", False),
        ("s3://bucket/cat", False),
        ("cat", False),
        ("/tmp/cat", False),
        ("https:///no-host", False),
    ],
)
def test_is_catalog_url(location: str, expected: bool) -> None:
    assert is_catalog_url(location) is expected


@pytest.mark.parametrize(
    "url",
    [
        "https://data.example.org/cat",
        "https://data.example.org/cat/",
        "https://data.example.org/cat/catalog.json",
        "https://data.example.org/cat/catalog.json?x=1#frag",
    ],
)
def test_split_catalog_url_names_the_same_catalog_either_way(url: str) -> None:
    assert split_catalog_url(url) == (_BASE, _ROOT_URL)


def test_split_catalog_url_lowercases_scheme_and_host() -> None:
    assert split_catalog_url("HTTPS://Data.Example.org/cat/") == (_BASE, _ROOT_URL)


def test_split_catalog_url_at_the_host_root() -> None:
    assert split_catalog_url("https://h") == ("https://h/", "https://h/catalog.json")
    assert split_catalog_url("https://h/catalog.json") == ("https://h/", "https://h/catalog.json")


def test_split_catalog_url_refuses_non_https() -> None:
    with pytest.raises(ValueError, match="https"):
        split_catalog_url("http://h/cat")


# --- the crawl -----------------------------------------------------------------


def test_crawl_writes_every_linked_document_and_sidecar(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, DirFetcher(root))
    assert result.documents == 5  # root, sector, roads, seg1, seg2
    assert not result.capped
    assert result.errors == {}
    assert _rel_files(dest) == {
        "catalog.json",
        "AGENTS.md",
        "README.md",
        "sector-1/catalog.json",
        "sector-1/AGENTS.md",
        "sector-1/README.md",
        "sector-1/roads/collection.json",
        "sector-1/roads/AGENTS.md",
        "sector-1/roads/README.md",
        "sector-1/roads/seg1/seg1.json",
        "sector-1/roads/seg2/seg2.json",
    }
    # the crawled tree is byte-identical to the published one
    for rel in _rel_files(dest):
        assert (dest / rel).read_bytes() == (root / rel).read_bytes()


def test_crawl_does_not_fetch_assets(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    fetcher = DirFetcher(root)
    crawl(_BASE, tmp_path / "dest", fetcher)
    assert not any(url.endswith((".parquet", ".png", ".tif")) for url in fetcher.calls)


def test_crawl_records_a_status_for_every_url_asked(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    fetcher = DirFetcher(root, missing={"sector-1/roads/seg2/seg2.json"})
    result = crawl(_BASE, tmp_path / "dest", fetcher)
    assert set(result.statuses) == set(fetcher.calls)
    assert result.statuses[f"{_BASE}sector-1/roads/seg2/seg2.json"] == 404
    assert result.statuses[f"{_BASE}sector-1/roads/seg1/seg1.json"] == 200
    assert result.documents == 4


def test_crawl_asks_each_url_once(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    fetcher = DirFetcher(root)
    crawl(_BASE, tmp_path / "dest", fetcher)
    assert len(fetcher.calls) == len(set(fetcher.calls))


def test_missing_document_is_absent_from_the_tree(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    dest = tmp_path / "dest"
    crawl(_BASE, dest, DirFetcher(root, missing={"sector-1/catalog.json"}))
    assert not (dest / "sector-1" / "catalog.json").exists()
    # nothing below the missing catalog was reachable, so nothing below it was fetched
    assert not (dest / "sector-1" / "roads").exists()


def test_missing_sidecar_is_absent_not_fatal(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, DirFetcher(root, missing={"sector-1/AGENTS.md"}))
    assert not (dest / "sector-1" / "AGENTS.md").exists()
    assert (dest / "sector-1" / "README.md").exists()
    assert result.documents == 5


def test_root_transport_failure_raises(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    with pytest.raises(FetchError, match="connection refused"):
        crawl(_BASE, tmp_path / "dest", DirFetcher(root, broken={"catalog.json"}))


def test_child_transport_failure_is_recorded(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    result = crawl(_BASE, tmp_path / "dest", DirFetcher(root, broken={"sector-1/catalog.json"}))
    assert list(result.errors) == [f"{_BASE}sector-1/catalog.json"]
    assert f"{_BASE}sector-1/catalog.json" not in result.statuses


def test_crawl_follows_absolute_links_under_the_base_only(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)

    def absolutize(data: dict[str, Any]) -> None:
        for link in data["links"]:
            if link["rel"] == "child":
                link["href"] = f"{_BASE}sector-1/catalog.json"
        data["links"].append(
            {
                "rel": "child",
                "href": "https://other.example.net/cat/catalog.json",
                "type": "application/json",
            }
        )

    mutate_json(root / "catalog.json", absolutize)
    fetcher = DirFetcher(root)
    result = crawl(_BASE, tmp_path / "dest", fetcher)
    assert f"{_BASE}sector-1/catalog.json" in fetcher.calls
    assert not any("other.example.net" in url for url in fetcher.calls)
    assert result.documents == 5


def test_crawl_ignores_links_that_escape_the_base(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {"rel": "child", "href": "../outside/catalog.json", "type": "application/json"}
        ),
    )
    fetcher = DirFetcher(root)
    crawl(_BASE, tmp_path / "dest", fetcher)
    assert all(url.startswith(_BASE) and ".." not in url for url in fetcher.calls)


@pytest.mark.parametrize(
    "href",
    [
        "https://data.example.org/cat/../../../../tmp/rashid-pwned/PWNED.json",
        "https://data.example.org/cat/sector-1/../../escaped.json",
        "../escaped.json",
        "./sector-1/../../escaped.json",
        "/escaped.json",
        "..%2Fescaped.json",
        "sector-1\\..\\..\\escaped.json",
        "https://data.example.org/cat/",
        "https://data.example.org/cat",
        "https://data.example.org/cat-other/catalog.json",
    ],
)
def test_crawl_never_writes_outside_the_destination(
    catalog: CatalogBuilder, tmp_path: Path, href: str
) -> None:
    """A catalog is hostile input: a link must not choose where its bytes land."""
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append({"rel": "child", "href": href, "type": "application/json"}),
    )

    class Yes(DirFetcher):
        def get(self, url: str) -> Fetched:
            self.calls.append(url)
            return Fetched(status=200, body=b'{"type": "Catalog", "links": []}')

    dest = tmp_path / "dest"
    before = set(tmp_path.rglob("*"))
    crawl(_BASE, dest, Yes(root))
    created = set(tmp_path.rglob("*")) - before
    assert created, created
    assert all(p == dest or dest in p.parents for p in created), created
    assert not Path("/tmp/rashid-pwned").exists()


def test_crawl_normalizes_absolute_hrefs_like_relative_ones(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: [
            link.__setitem__("href", f"{_BASE}./sector-1//catalog.json?v=2#top")
            for link in d["links"]
            if link["rel"] == "child"
        ],
    )
    fetcher = DirFetcher(root)
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, fetcher)
    assert f"{_BASE}sector-1/catalog.json?v=2#top" in fetcher.calls
    assert (dest / "sector-1" / "catalog.json").exists()
    assert result.documents == 5


def test_crawl_follows_json_alternates_for_language_trees(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = write_language_trees(catalog)
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, DirFetcher(root))
    assert (dest / "ro" / "catalog.json").exists()
    assert (dest / "ro" / "roads" / "collection.json").exists()
    assert result.documents == 4


def test_crawl_does_not_follow_html_alternates(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {"rel": "alternate", "href": "./index.html", "type": "text/html"}
        ),
    )
    fetcher = DirFetcher(root)
    crawl(_BASE, tmp_path / "dest", fetcher)
    assert f"{_BASE}index.html" not in fetcher.calls


def test_crawl_ignores_a_link_whose_rel_is_not_a_string(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    link = {"rel": {"a": 1}, "href": "./other.json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    result = crawl(_BASE, tmp_path / "mirror", DirFetcher(root))
    assert result.documents == 5
    assert f"{_BASE}other.json" not in result.statuses


@pytest.mark.parametrize(
    "href", ["./broken\ud800.json", "./broken.json?\ud800"], ids=["path", "query"]
)
def test_an_href_with_a_lone_surrogate_is_reported_and_not_requested(
    catalog: CatalogBuilder, href: str
) -> None:
    """JSON can escape a lone surrogate, but no URL can hold one."""
    root = _nested(catalog)
    link = {"rel": "child", "href": href, "type": "application/json", "title": "Child"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    fetcher, prober = DirFetcher(root), FakeProber()
    options = ValidationOptions(fetcher=fetcher, live_prober=prober, data=False)
    findings = validate(_ROOT_URL, options=options).findings
    assert [f.rule_id for f in findings if f.actual == href.partition("?")[0]] == ["PTL-LNK-006"]
    assert not [url for url in fetcher.calls + prober.head_calls if "broken" in url]


def test_crawl_does_not_descend_non_stac_json(catalog: CatalogBuilder, tmp_path: Path) -> None:
    """An item link pointing at a style file is fetched, judged, and leads nowhere."""
    root = _nested(catalog)
    (root / "sector-1" / "roads" / "style.json").write_text(
        json.dumps({"version": 8, "links": [{"rel": "child", "href": "./x.json"}]})
    )
    mutate_json(
        root / "sector-1" / "roads" / "collection.json",
        lambda d: d["links"].append(
            {"rel": "item", "href": "./style.json", "type": "application/json"}
        ),
    )
    fetcher = DirFetcher(root)
    crawl(_BASE, tmp_path / "dest", fetcher)
    assert f"{_BASE}sector-1/roads/style.json" in fetcher.calls
    assert f"{_BASE}sector-1/roads/x.json" not in fetcher.calls


def test_unparseable_document_is_written_and_not_followed(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    (root / "sector-1" / "catalog.json").write_text("{not json")
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, DirFetcher(root))
    assert (dest / "sector-1" / "catalog.json").read_text() == "{not json"
    assert result.documents == 2  # root and the broken file; nothing below it


def test_crawl_follows_a_document_with_a_byte_order_mark(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    """The crawl parses bytes as ``json.loads`` does.

    The graph load reports the BOM; the crawl must not hide the documents below it.
    """
    root = _nested(catalog)
    sector = root / "sector-1" / "catalog.json"
    sector.write_bytes(b"\xef\xbb\xbf" + sector.read_bytes())
    dest = tmp_path / "dest"

    crawl(_BASE, dest, DirFetcher(root))

    assert "sector-1/roads/collection.json" in _rel_files(dest)


def test_crawl_caps_the_document_count(catalog: CatalogBuilder, tmp_path: Path) -> None:
    for i in range(6):
        catalog.collection(f"c{i}")
    root = catalog.write()
    result = crawl(_BASE, tmp_path / "dest", DirFetcher(root), max_documents=3)
    assert result.capped
    assert result.documents == 3


def test_crawl_cap_is_exact_across_a_wide_level(catalog: CatalogBuilder, tmp_path: Path) -> None:
    """Twenty children each with items: the cap counts what is queued, not what is done."""
    for i in range(20):
        collection = catalog.collection(f"c{i}")
        for j in range(3):
            collection.item(f"i{j}")
    root = catalog.write()
    result = crawl(_BASE, tmp_path / "dest", DirFetcher(root), max_documents=5)
    assert result.capped
    assert result.documents == 5


def test_crawl_follows_only_json_documents(catalog: CatalogBuilder, tmp_path: Path) -> None:
    """A child link to a TIFF is not a document: not fetched, not written."""
    root = _nested(catalog)
    (root / "big.tif").write_bytes(b"II*\x00" * 1000)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append({"rel": "item", "href": "./big.tif", "type": "image/tiff"}),
    )
    fetcher = DirFetcher(root)
    dest = tmp_path / "dest"
    crawl(_BASE, dest, fetcher)
    assert f"{_BASE}big.tif" not in fetcher.calls
    assert not (dest / "big.tif").exists()


def test_directory_url_answering_200_does_not_break_the_crawl(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    """Some hosts serve an index for a directory URL; the file it leaves must not block."""
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].insert(
            0, {"rel": "child", "href": f"{_BASE}sector-1.json/", "type": "application/json"}
        ),
    )
    mutate_json(
        root / "sector-1" / "catalog.json",
        lambda d: d["links"].append(
            {"rel": "child", "href": "../sector-1.json/inner.json", "type": "application/json"}
        ),
    )

    class Index(DirFetcher):
        def get(self, url: str) -> Fetched:
            if url.endswith(("sector-1.json", "inner.json")):
                self.calls.append(url)
                return Fetched(
                    status=200,
                    body=b'{"type": "Catalog", "links": [{"rel": "child", "href": "./inner.json"}]}',
                )
            return super().get(url)

    result = crawl(_BASE, tmp_path / "dest", Index(root))
    assert result.documents >= 5
    assert any("occupies the path" in e or "temporary tree" in e for e in result.errors.values())


def test_overlong_name_is_reported_not_raised(catalog: CatalogBuilder, tmp_path: Path) -> None:
    root = _nested(catalog)
    long_name = "a" * 300
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {"rel": "child", "href": f"./{long_name}/collection.json", "type": "application/json"}
        ),
    )

    class Yes(DirFetcher):
        def get(self, url: str) -> Fetched:
            if long_name in url:
                return Fetched(status=200, body=b'{"type": "Collection", "links": []}')
            return super().get(url)

    result = crawl(_BASE, tmp_path / "dest", Yes(root))
    [error] = result.errors.values()
    assert "temporary tree" in error


def test_crawl_encodes_the_request_url_but_keeps_the_path_as_spelled(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    root = _nested(catalog)
    (root / "sector-1").rename(root / "sector 1")
    mutate_json(
        root / "catalog.json",
        lambda d: [
            link.__setitem__("href", "./sector 1/catalog.json")
            for link in d["links"]
            if link["rel"] == "child"
        ],
    )
    fetcher = DirFetcher(root)
    dest = tmp_path / "dest"
    result = crawl(_BASE, dest, fetcher)
    assert f"{_BASE}sector%201/catalog.json" in fetcher.calls
    assert (dest / "sector 1" / "catalog.json").exists()
    # the status is keyed by the encoded URL, which is the URL the live pass
    # builds for the same href through the shared wire_url()
    assert f"{_BASE}sector%201/catalog.json" in result.statuses
    assert wire_url(_BASE, "sector 1/catalog.json") in result.statuses


# --- the runner in URL mode ----------------------------------------------------


def _check_url(root: Path, fetcher: DirFetcher | None = None, **kwargs: Any) -> Report:
    fetcher = fetcher or DirFetcher(root)
    kwargs.setdefault("live_prober", StatusProber())
    kwargs.setdefault("data", False)
    return validate(_ROOT_URL, options=ValidationOptions(fetcher=fetcher, **kwargs))


def test_url_mode_runs_the_metadata_pass_over_the_crawled_tree(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = _check_url(root)
    assert report.files_checked == 5
    ids = {f.rule_id for f in report.findings}
    assert GEN_PARTIAL_TREE in ids
    assert not {i for i in ids if i.startswith(("PTL-LNK", "PTL-FIL"))}


def test_url_mode_reports_the_same_metadata_findings_as_the_directory(
    catalog: CatalogBuilder,
) -> None:
    root = _nested(catalog)
    mutate_json(root / "sector-1" / "roads" / "collection.json", lambda d: d.pop("license"))
    local = validate(root, options=ValidationOptions(data=False))
    remote = _check_url(root, live=False)
    skip = {GEN_PARTIAL_TREE}
    assert {(f.rule_id, f.path) for f in remote.findings if f.rule_id not in skip} == {
        (f.rule_id, f.path) for f in local.findings
    }


def test_url_mode_says_once_what_it_cannot_see(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = _check_url(root)
    [note] = [f for f in report.findings if f.rule_id == GEN_PARTIAL_TREE]
    assert note.severity is Severity.INFO
    assert note.path == "."
    assert "5 document(s)" in note.message
    assert "PTL-LNK-002" in note.message
    assert "PTL-COL-005" in note.message
    assert _ROOT_URL in note.message


def test_url_mode_turns_the_live_pass_on(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    prober = StatusProber()
    report = _check_url(root, live_prober=prober)
    assert LIV_UNAVAILABLE not in {f.rule_id for f in report.findings}
    assert f"{_BASE}sector-1/roads/data.parquet" in prober.head_calls
    assert prober.range_calls  # the range/CORS probes ran under the URL as base


def test_url_mode_live_can_be_turned_off(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    prober = StatusProber()
    report = _check_url(root, live=False, live_prober=prober)
    assert prober.head_calls == []
    assert prober.range_calls == []
    assert not any(f.rule_id.startswith("PTL-LIV") for f in report.findings)


def test_url_mode_reports_a_document_the_host_lacks(catalog: CatalogBuilder) -> None:
    """The published tree has a child link to a catalog the publisher never uploaded."""
    root = _nested(catalog)
    prober = StatusProber()
    report = _check_url(
        root, DirFetcher(root, missing={"sector-1/catalog.json"}), live_prober=prober
    )
    findings = [f for f in report.findings if f.rule_id == LIV_LINK_TARGET]
    assert [f.path for f in findings] == ["catalog.json"]
    assert "404" in findings[0].message
    # the crawl already knows the answer; the live pass did not ask again
    assert f"{_BASE}sector-1/catalog.json" not in prober.head_calls
    assert not report.passed
    # the tree lacks the file too, so the link rule reports it from its side;
    # each finding is true from its own viewpoint (see the PR notes)
    assert "PTL-LNK-006" in {f.rule_id for f in report.findings}


def test_url_mode_does_not_head_the_documents_it_fetched(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    fetcher = DirFetcher(root)
    prober = StatusProber()
    _check_url(root, fetcher, live_prober=prober)
    assert not set(fetcher.calls) & set(prober.head_calls)
    # but it does HEAD the assets, which the crawl never fetched
    assert f"{_BASE}sector-1/roads/data.parquet" in prober.head_calls


def test_url_mode_compares_the_self_link_with_the_url(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append(
            {"rel": "self", "href": "https://old.example.org/cat/catalog.json"}
        ),
    )
    report = _check_url(root)
    [finding] = [f for f in report.findings if f.rule_id == LIV_SELF_BASE]
    assert finding.message == (
        "root self link places the catalog under https://old.example.org/cat/"
        f" but it is published under {_BASE}"
    )


def test_url_mode_with_a_matching_self_link_is_quiet(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    mutate_json(
        root / "catalog.json",
        lambda d: d["links"].append({"rel": "self", "href": _ROOT_URL}),
    )
    report = _check_url(root)
    assert LIV_SELF_BASE not in {f.rule_id for f in report.findings}


def test_url_mode_root_404_is_a_missing_root(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = _check_url(root, DirFetcher(root, missing={"catalog.json"}))
    [finding] = report.findings
    assert finding.rule_id == GEN_MISSING_ROOT
    assert "404" in finding.message
    assert _ROOT_URL in finding.message
    assert not report.passed


def test_url_mode_root_transport_failure_is_a_missing_root(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = _check_url(root, DirFetcher(root, broken={"catalog.json"}))
    [finding] = report.findings
    assert finding.rule_id == GEN_MISSING_ROOT
    assert "connection refused" in finding.message


def test_url_mode_child_transport_failure_is_a_warning(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = _check_url(root, DirFetcher(root, broken={"sector-1/catalog.json"}))
    notes = [f for f in report.findings if f.rule_id == GEN_PARTIAL_TREE]
    assert [f.severity for f in notes if "connection refused" in f.message] == [Severity.WARNING]


class _Answers(DirFetcher):
    """Serve a tree, and answer some paths with a fixed status."""

    def __init__(self, root: Path, statuses: dict[str, int]) -> None:
        super().__init__(root)
        self.fixed = statuses

    def get(self, url: str) -> Fetched:
        answer = super().get(url)
        status = self.fixed.get(url.removeprefix(self.base))
        return answer if status is None else Fetched(status=status)


@pytest.mark.parametrize(
    ("status", "rules"),
    [
        (404, {"PTL-LNK-006"}),
        (403, {"PTL-LNK-006"}),
        (501, {"PTL-LNK-006"}),
        (429, set()),
        (503, set()),
    ],
)
def test_only_an_answer_shows_that_a_linked_document_is_missing(
    catalog: CatalogBuilder, status: int, rules: set[str]
) -> None:
    """A throttled or failed request warns that the document was not read."""
    root = _nested(catalog)
    lost = "sector-1/roads/collection.json"
    report = _check_url(root, _Answers(root, {lost: status}), live=False)
    assert {f.rule_id for f in report.findings if f.severity is Severity.ERROR} == rules
    warned = [f.message for f in report.findings if f.severity is Severity.WARNING]
    expected = f"document could not be read: {_BASE}{lost}: GET {_BASE}{lost} returned {status}"
    assert warned == ([] if rules else [expected])


def test_the_live_pass_asks_again_for_a_document_that_the_crawl_lost(
    catalog: CatalogBuilder,
) -> None:
    root = _nested(catalog)
    prober = StatusProber()
    report = _check_url(root, _Answers(root, {"sector-1/catalog.json": 503}), live_prober=prober)
    assert f"{_BASE}sector-1/catalog.json" in prober.head_calls
    assert report.passed


@pytest.mark.parametrize("nested", [True, False])
def test_an_object_below_a_lost_container_has_no_known_parent(
    catalog: CatalogBuilder, nested: bool
) -> None:
    """An alternate link leads past the lost catalog, and the crawl reads what is below it."""
    outer = catalog.subcatalog("outer")
    (outer.subcatalog("inner") if nested else outer).collection("roads").item("seg1")
    root = catalog.write()
    href = f"./outer/{'inner/' if nested else ''}roads/collection.json"
    link = {"rel": "alternate", "href": href, "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    report = _check_url(root, DirFetcher(root, broken={"outer/catalog.json"}), live=False)
    assert report.files_checked == 3
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE}


@pytest.mark.parametrize("absolute", [False, True])
def test_a_lost_catalog_beside_a_collection_hides_no_missing_item(
    catalog: CatalogBuilder, absolute: bool
) -> None:
    """The collection links its items, and a 404 is an answer wherever the item is."""
    roads = catalog.collection("roads")
    for item in ("seg1", "seg2"):
        roads.item(item)
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    if absolute:
        mutate_json(
            root / "roads" / "collection.json",
            lambda data: data["links"][-2].update(href=f"{_BASE}roads/seg1/seg1.json"),
        )
    fetcher = DirFetcher(root, broken={"roads/catalog.json"}, missing={"roads/seg2/seg2.json"})
    report = _check_url(root, fetcher, live=False)
    errors = [(f.rule_id, f.actual) for f in report.findings if f.severity is Severity.ERROR]
    assert errors == [("PTL-LNK-006", "./seg2/seg2.json")]


def test_an_unlinked_item_keeps_its_collection_beside_a_lost_catalog(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads").item("seg1")
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    mutate_json(
        root / "roads" / "collection.json",
        lambda data: data.update(links=[k for k in data["links"] if k["rel"] != "item"]),
    )
    link = {"rel": "alternate", "href": "./roads/seg1/seg1.json", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    report = _check_url(root, DirFetcher(root, broken={"roads/catalog.json"}), live=False)
    errors = [(f.rule_id, f.path) for f in report.findings if f.severity is Severity.ERROR]
    assert errors == [("PTL-LNK-002", "roads/collection.json")]


@pytest.mark.parametrize("base", [None, _BASE], ids=["self-link", "crawl"])
def test_a_url_with_an_empty_segment_names_no_path(tmp_path: Path, base: str | None) -> None:
    links = [] if base else [{"rel": "self", "href": f"{_BASE}catalog.json"}]
    graph = CatalogGraph.from_documents(
        tmp_path, {"catalog.json": {"type": "Catalog", "links": links}}
    )
    graph.base_url = base
    root = graph.nodes[PurePosixPath("catalog.json")]
    assert graph.path_of(root, f"{_BASE}/roads/collection.json") is None
    assert graph.path_of(root, f"{_BASE}roads/collection.json") is not None


def test_a_child_link_with_an_empty_segment_hides_no_missing_child(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("found")
    catalog.collection("roads")
    root = catalog.write()
    bad = f"{_BASE}/roads/collection.json"

    def edit(data: dict[str, Any]) -> None:
        kept = [k for k in data["links"] if k["rel"] != "child"]
        child = {"rel": "child", "href": bad, "type": "application/json", "title": "Roads"}
        data["links"] = [*kept, child, {"rel": "self", "href": f"{_BASE}catalog.json"}]

    mutate_json(root / "catalog.json", edit)
    report = validate(root, options=ValidationOptions(data=False))
    assert [f.actual for f in findings_for(report, "PTL-LNK-006")] == [bad]
    assert len(findings_for(report, "PTL-LNK-002")) == 2


@pytest.mark.parametrize("claimed", ["https://data.example.org/", f"{_BASE}old/"])
def test_an_absolute_link_names_the_document_that_the_crawl_wrote(
    tmp_path: Path, claimed: str
) -> None:
    links = [{"rel": "self", "href": f"{claimed}catalog.json"}]
    graph = CatalogGraph.from_documents(
        tmp_path, {"catalog.json": {"type": "Catalog", "links": links}}
    )
    graph.base_url = _BASE
    root = graph.nodes[PurePosixPath("catalog.json")]
    path = graph.path_of(root, f"{_BASE}old/collection.json")
    assert path == PurePosixPath("old/collection.json")


def test_a_child_below_both_bases_is_found_where_the_crawl_wrote_it(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("old")
    root = catalog.write()

    def claim(data: dict[str, Any]) -> None:
        data["links"].append({"rel": "self", "href": f"{_BASE}old/catalog.json"})
        child = next(link for link in data["links"] if link["rel"] == "child")
        child["href"] = f"{_BASE}old/collection.json"

    mutate_json(root / "catalog.json", claim)
    assert findings_for(_check_url(root, live=False), "PTL-LNK-006") == []


def test_an_organizer_that_two_containers_link_stays_in_the_collection(
    catalog: CatalogBuilder,
) -> None:
    """A lost item does not change what the known items say about the organizing catalog."""
    root = write_organizing_catalog_layout(catalog)
    add_catalog_beside_collection(root, root / "roads")
    link = {"rel": "child", "href": "./2024/catalog.json", "type": "application/json"}
    mutate_json(root / "roads" / "catalog.json", lambda data: data["links"].append(link))
    lost = {"rel": "item", "href": "./lost.json", "type": "application/geo+json"}
    mutate_json(root / "roads" / "2024" / "catalog.json", lambda d: d["links"].append(lost))
    fetcher = DirFetcher(root, broken={"roads/2024/lost.json"})
    found = findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-006")
    assert [f.path for f in found] == ["roads/catalog.json"]


def test_the_answer_for_one_query_hides_no_other(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    signed = {"rel": "alternate", "href": "./x.json?sig=old", "type": "application/json"}
    plain = {"rel": "about", "href": "./x.json", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].extend([signed, plain]))
    fetcher = DirFetcher(root, missing={"x.json"})
    assert findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-006") == []


def test_a_document_read_with_one_query_tells_nothing_of_another(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    (root / "ro").mkdir()
    (root / "ro" / "catalog.json").write_text("{}", encoding="utf-8")
    links = [
        {"rel": "alternate", "href": f"./ro/catalog.json?v={version}", "type": "application/json"}
        for version in (1, 2)
    ]
    links.append({"rel": "about", "href": "./ro/catalog.json", "type": "application/json"})
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    assert findings_for(_check_url(root, live=False), "PTL-LNK-006") == []


def test_a_version_link_is_not_judged_by_the_document_of_another_query(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("old")
    catalog.collection("new")
    root = catalog.write()

    def add_query(data: dict[str, Any]) -> None:
        for link in data["links"]:
            if link["rel"] == "child":
                link["href"] += "?v=1"

    mutate_json(root / "catalog.json", add_query)
    successor = {"rel": "successor-version", "href": "../new/collection.json?v=2"}
    mutate_json(root / "old" / "collection.json", lambda data: data["links"].append(successor))
    assert findings_for(_check_url(root, live=False), "PTL-VER-001") == []
    successor["href"] = "../new/collection.json?v=1"
    mutate_json(root / "old" / "collection.json", lambda data: data["links"][-1].update(successor))
    mutate_json(root / "new" / "collection.json", lambda data: data["links"].clear())
    assert len(findings_for(_check_url(root, live=False), "PTL-VER-001")) == 1


def test_an_alternate_link_to_an_absent_document_is_reported(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    link = {"rel": "alternate", "href": "./x.json", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    fetcher = DirFetcher(root, missing={"x.json"})
    assert len(findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-006")) == 1


def test_a_collection_link_to_a_lost_item_beside_the_collection_is_wrong(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads").item("seg1")
    root = catalog.write()
    lost = {"rel": "item", "href": "./b.json", "type": "application/geo+json", "title": "B"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(lost))
    mutate_json(
        root / "roads" / "seg1" / "seg1.json",
        lambda data: next(k for k in data["links"] if k["rel"] == "collection").update(
            href="../b.json"
        ),
    )
    report = _check_url(root, _Answers(root, {"roads/b.json": 503}), live=False)
    [finding] = findings_for(report, "PTL-LNK-006")
    assert finding.message.endswith("the container of this object is roads/collection.json")


def test_a_document_that_is_not_stac_is_reported_beside_a_lost_catalog(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads").item("seg1")
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    (root / "roads" / "seg1" / "seg1.json").write_text("{}", encoding="utf-8")
    report = _check_url(root, DirFetcher(root, broken={"roads/catalog.json"}), live=False)
    [finding] = [f for f in report.findings if f.severity is Severity.ERROR]
    assert (finding.rule_id, finding.actual) == ("PTL-LNK-006", "./seg1/seg1.json")


def test_a_lost_catalog_excuses_no_collection_link_and_no_image(catalog: CatalogBuilder) -> None:
    """Neither link can be right, whatever the lost catalog holds."""
    catalog.collection("roads")
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    links = [
        {"rel": "collection", "href": "./collection.json", "type": "application/json"},
        {"rel": "child", "href": "./map.tif", "type": "application/json", "title": "Map"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    report = _check_url(root, DirFetcher(root, broken={"roads/catalog.json"}), live=False)
    found = [f.actual for f in findings_for(report, "PTL-LNK-006")]
    assert sorted(found) == ["./collection.json", "./map.tif"]


@pytest.mark.parametrize("broken", [True, False], ids=["transport", "status"])
def test_a_partial_tree_warning_hides_a_signature(catalog: CatalogBuilder, broken: bool) -> None:
    root = catalog.write()
    link = {"rel": "alternate", "href": "./x.json?token=secret", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))

    class Fetcher(DirFetcher):
        def get(self, url: str) -> Fetched:
            if "x.json" not in url:
                return super().get(url)
            assert url.endswith("?token=secret")
            if broken:
                raise FetchError(f"GET {url}: connection refused")
            return Fetched(status=503)

    report = _check_url(root, Fetcher(root), live=False)
    [finding] = [f for f in report.findings if "could not be read" in f.message]
    assert f"{_BASE}x.json" in finding.message
    assert "secret" not in json.dumps(finding.to_dict())


def test_an_encoded_slash_past_the_limit_is_a_broken_link(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    links = [
        {"rel": "child", "href": href, "title": "A"}
        for href in ("./a/catalog.json", "./a/b%2Fcollection.json")
    ]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    report = _check_url(root, max_documents=1, live=False)
    assert [f.actual for f in findings_for(report, "PTL-LNK-006")] == [links[1]["href"]]
    messages = [f.message for f in findings_for(report, GEN_PARTIAL_TREE)]
    assert any("; 1 more linked document(s)" in message for message in messages)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows filenames cannot contain a colon")
def test_an_absolute_child_with_a_colon_in_its_directory_resolves(catalog: CatalogBuilder) -> None:
    catalog.collection("region")
    root = catalog.write()
    child = f"{_BASE}region:eu/collection.json"

    def absolute(data: dict[str, Any]) -> None:
        data["links"].append({"rel": "self", "href": f"{_BASE}catalog.json"})
        for link in data["links"]:
            if link["rel"] == "child":
                link["href"] = child

    mutate_json(root / "catalog.json", absolute)
    (root / "region").rename(root / "region:eu")
    report = _check_url(root, live=False)
    assert report.files_checked == 2
    assert findings_for(report, "PTL-LNK-006") == findings_for(report, "PTL-LNK-002") == []


@pytest.mark.parametrize("target", ["roads", "other"])
def test_an_item_past_a_lost_catalog_names_a_collection_above_it(
    catalog: CatalogBuilder, target: str
) -> None:
    catalog.collection("other")
    root = write_organizing_catalog_layout(catalog, f"../../../{target}/collection.json")
    item = "./roads/2024/roads-2024/roads-2024.json"
    link = {"rel": "alternate", "href": item, "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    report = _check_url(root, DirFetcher(root, broken={"roads/2024/catalog.json"}), live=False)
    assert report.files_checked == 4
    wrong = {"PTL-LNK-006"} if target == "other" else set()
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE, *wrong}


def test_an_item_of_a_lost_collection_is_no_orphan(catalog: CatalogBuilder) -> None:
    """The collection that was not read holds the GeoParquet of the item's PMTiles."""
    media = {"href": "./a.pmtiles", "type": "application/vnd.pmtiles", "roles": ["visual"]}
    tiles = {**default_asset(), **media}
    catalog.collection("roads").item("seg1", assets={"data": default_asset(), "tiles": tiles})
    root = catalog.write()
    link = {"rel": "alternate", "href": "./roads/seg1/seg1.json", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    report = _check_url(root, DirFetcher(root, broken={"roads/collection.json"}), live=False)
    assert report.files_checked == 2
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE}


@pytest.mark.parametrize("tag", ["ro", "tr"], ids=["sorts-first", "sorts-last"])
def test_a_lost_translation_root_makes_no_duplicate_ids(catalog: CatalogBuilder, tag: str) -> None:
    """The collections of a translation keep their IDs, and its root says that it is one."""
    root = write_language_trees(catalog, tag)
    href = f"../{tag}/roads/collection.json"
    link = {"rel": "alternate", "href": href, "type": "application/json"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    report = _check_url(root, DirFetcher(root, broken={f"{tag}/catalog.json"}), live=False)
    assert report.files_checked == 3
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE}


def test_a_lost_item_named_collection_json_is_no_lost_container(tmp_path: Path) -> None:
    graph = CatalogGraph.from_documents(
        tmp_path,
        {
            "catalog.json": {"type": "Catalog"},
            "roads/collection.json": {
                "type": "Collection",
                "links": [
                    {"rel": "item", "href": "./first/collection.json"},
                    {"rel": "item", "href": "./first/second/second.json"},
                ],
            },
            "roads/first/second/second.json": {"type": "Feature", "stac_version": "1.1.0"},
        },
    )
    graph.unread = frozenset({PurePosixPath("roads/first/collection.json")})
    second = graph.nodes[PurePosixPath("roads/first/second/second.json")]
    assert graph.parent_of(second) is graph.nodes[PurePosixPath("roads/collection.json")]


def test_a_lost_catalog_that_is_no_translation_hides_no_duplicate_id(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads")
    catalog.subcatalog("sub").collection("roads")
    root = catalog.write()
    link = {"rel": "child", "href": "./roads/catalog.json", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    report = _check_url(root, _Answers(root, {"roads/catalog.json": 503}), live=False)
    assert len(findings_for(report, "PTL-COL-003")) == 1


def test_two_collections_below_one_lost_translation_share_no_id(tmp_path: Path) -> None:
    alternate = {"rel": "alternate", "type": "application/json"}
    for name, count in (("ro/catalog.json", 1), ("ro/metadata.json", 2)):
        graph = CatalogGraph.from_documents(
            tmp_path,
            {
                "catalog.json": {"type": "Catalog", "links": [{**alternate, "href": name}]},
                **{
                    f"{where}/collection.json": {"type": "Collection", "id": "roads"}
                    for where in ("ro/a", "ro/b", "roads")
                },
            },
        )
        graph.unread = frozenset({PurePosixPath(name)})
        found = [f for n in graph.iter("collection") for f in CollectionIdRule().check(n, graph)]
        assert len(found) == count


def test_an_alternate_that_the_host_does_not_have_is_broken(catalog: CatalogBuilder) -> None:
    root = write_language_trees(catalog)
    fetcher = DirFetcher(root, missing={"ro/catalog.json"})
    link = {"rel": "about", "href": "./ro/catalog.json?version=2"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    [finding] = findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-006")
    assert finding.message.endswith("'./ro/catalog.json' does not resolve to any file")


@pytest.mark.parametrize("href", ["../../other/collection.json", "../typo.json"])
@pytest.mark.parametrize("elsewhere", [None, "parent", "collection"])
def test_a_link_below_an_unparseable_catalog_is_judged_by_its_path(
    catalog: CatalogBuilder, elsewhere: str | None, href: str
) -> None:
    """The crawl reaches the item through an alternate link, and no link leads to the collection."""
    root = _nested(catalog)
    link = {"rel": "alternate", "href": "./sector-1/roads/seg1/seg1.json"}
    link["type"] = "application/json"
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    (root / "sector-1" / "catalog.json").write_text("{", encoding="utf-8")
    if elsewhere:
        mutate_json(
            root / "sector-1" / "roads" / "seg1" / "seg1.json",
            lambda data: next(k for k in data["links"] if k["rel"] == elsewhere).update(href=href),
        )
    report = _check_url(root, live=False)
    found = [f.path for f in findings_for(report, "PTL-LNK-006")]
    assert found == ["catalog.json", *(["sector-1/roads/seg1/seg1.json"] if elsewhere else [])]


@pytest.mark.parametrize(
    ("href", "count"), [("../catalog.json", 0), ("../../../gone/catalog.json", 1)]
)
def test_an_unparseable_collection_can_hide_the_organizer_of_an_item(
    catalog: CatalogBuilder, href: str, count: int
) -> None:
    """Only the malformed collection links the organizer, so the crawl does not read it."""
    root = write_organizing_catalog_layout(catalog)
    add_catalog_beside_collection(root, root / "roads")
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    seg = next((root / "roads" / "2024").glob("*/*.json"))
    name = seg.relative_to(root).as_posix()
    link = {"rel": "alternate", "href": f"./{name}", "type": "application/json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(link))
    mutate_json(seg, lambda data: data["links"].append({"rel": "parent", "href": href}))
    mutate_json(
        seg,
        lambda data: data.update(
            links=[k for k in data["links"] if k["rel"] != "parent" or k["href"] == href][-2:]
        ),
    )
    found = findings_for(_check_url(root, live=False), "PTL-LNK-006")
    wrong = [f for f in found if f.path == name and "rel:'parent'" in f.message]
    assert len(wrong) == count


def test_a_root_link_to_a_lost_collection_is_wrong(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()

    def repoint(data: dict[str, Any]) -> None:
        next(k for k in data["links"] if k["rel"] == "root")["href"] = "./roads/collection.json"

    mutate_json(root / "catalog.json", repoint)
    fetcher = DirFetcher(root, broken={"roads/collection.json"})
    [finding] = findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-006")
    assert finding.message.endswith("the root of this object is catalog.json")


def test_a_lost_item_named_collection_json_hides_no_mirror_without_a_sync_time(
    catalog: CatalogBuilder,
) -> None:
    roads = catalog.collection(
        "roads", providers=mirror_providers(), updated="2026-07-01T00:00:00Z"
    )
    roads.item("seg1")
    root = catalog.write()
    (root / "roads" / "seg1" / "seg1.json").rename(root / "roads" / "seg1" / "collection.json")
    mutate_json(
        root / "roads" / "collection.json",
        lambda data: next(k for k in data["links"] if k["rel"] == "item").update(
            href="./seg1/collection.json"
        ),
    )
    fetcher = DirFetcher(root, broken={"roads/seg1/collection.json"})
    found = findings_for(_check_url(root, fetcher, live=False), "PTL-PRO-003")
    assert [f.path for f in found] == ["catalog.json"]


def test_a_link_to_a_lost_collection_elsewhere_is_wrong(catalog: CatalogBuilder) -> None:
    catalog.collection("roads").item("seg1")
    catalog.collection("rivers")
    root = catalog.write()

    def repoint(data: dict[str, Any]) -> None:
        for link in data["links"]:
            if link["rel"] in ("collection", "parent"):
                link["href"] = "../../rivers/collection.json"

    mutate_json(root / "roads" / "seg1" / "seg1.json", repoint)
    report = _check_url(root, _Answers(root, {"rivers/collection.json": 503}), live=False)
    found = findings_for(report, "PTL-LNK-006")
    assert [f.path for f in found] == ["roads/seg1/seg1.json"] * 2
    assert all("roads/collection.json" in f.message for f in found)


def test_a_failed_write_keeps_the_file_that_was_there(
    catalog: CatalogBuilder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = catalog.write()
    dest = tmp_path / "download"
    dest.mkdir()
    (dest / "AGENTS.md").write_text("Kept.", encoding="utf-8")
    write = Path.write_bytes

    def refuse(path: Path, body: bytes) -> int:
        if body == (root / "AGENTS.md").read_bytes():
            raise PermissionError("denied")
        return write(path, body)

    monkeypatch.setattr(Path, "write_bytes", refuse)
    crawled = crawl(_BASE, dest, DirFetcher(root))
    assert "AGENTS.md" in crawled.unread
    assert (dest / "AGENTS.md").read_text(encoding="utf-8") == "Kept."


def test_a_root_that_cannot_be_written_is_reported_with_its_cause(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = catalog.write()

    def full_disk(_path: Path, _body: bytes) -> int:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", full_disk)
    [finding] = _check_url(root, live=False).findings
    assert finding.rule_id == GEN_MISSING_ROOT
    assert "No space left on device" in finding.message


def test_the_crawl_does_not_follow_a_document_with_nan(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    sector = root / "sector-1" / "catalog.json"
    mutate_json(sector, lambda data: data.__setitem__("x", float("nan")))
    fetcher = DirFetcher(root)
    report = _check_url(root, fetcher, live=False)
    assert [f.path for f in findings_for(report, "PTL-GEN-001")] == ["sector-1/catalog.json"]
    assert not any("roads" in url for url in fetcher.calls)


@pytest.mark.parametrize("prefix", ["./", f"{_BASE}roads/"], ids=["relative", "absolute"])
def test_a_crawled_item_that_does_not_parse_is_reported(
    catalog: CatalogBuilder, prefix: str
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "seg 1.json").write_text("{", encoding="utf-8")
    link = {"rel": "item", "href": f"{prefix}seg%201.json", "type": "application/geo+json"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    [finding] = findings_for(_check_url(root, live=False), "PTL-GEN-001")
    assert finding.path == "roads/seg%201.json"


@pytest.mark.parametrize("url", [True, False], ids=["crawl", "directory"])
def test_an_item_link_to_a_directory_names_no_file(catalog: CatalogBuilder, url: bool) -> None:
    roads = catalog.collection("roads")
    roads.item("seg1")
    root = catalog.write()
    (root / "roads" / "other.json").write_text("[]", encoding="utf-8")
    links = [
        {"rel": "item", "href": "./other.json/", "type": "application/geo+json", "title": "A"},
        {"rel": "alternate", "href": "./other.json", "type": "application/json"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    options = ValidationOptions(data=False)
    report = _check_url(root, live=False) if url else validate(root, options=options)
    assert findings_for(report, "PTL-GEN-001") == []


def test_an_item_link_with_another_query_names_another_item(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "x.json").write_text("[]", encoding="utf-8")
    links = [
        {"rel": "alternate", "href": "./x.json?v=1", "type": "application/json"},
        {"rel": "item", "href": "./x.json?v=2", "type": "application/geo+json", "title": "A"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    report = _check_url(root, live=False)
    assert findings_for(report, "PTL-GEN-001") == findings_for(report, "PTL-LNK-006") == []


@pytest.mark.parametrize(("href", "count"), [("./x.json", 1), ("./x.json?v=1", 0)])
def test_an_absent_item_is_reported_beside_a_link_with_another_query(
    catalog: CatalogBuilder, href: str, count: int
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    links = [
        {"rel": "item", "href": href, "type": "application/geo+json", "title": "A"},
        {"rel": "alternate", "href": "./x.json?v=2", "type": "application/json"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    assert len(findings_for(_check_url(root, live=False), "PTL-LNK-006")) == count


@pytest.mark.parametrize("text", ["[]", "{}"])
def test_a_failed_item_with_two_queries_leaves_its_collection_incomplete(
    catalog: CatalogBuilder, text: str
) -> None:
    catalog.collection("roads", assets={}).item("seg")
    root = catalog.write()
    (root / "roads" / "x.json").write_text(text, encoding="utf-8")
    assert len(findings_for(_check_url(root, live=False), "PTL-COL-001")) == 1
    links = [
        {"rel": "item", "href": "./x.json?v=1", "type": "application/geo+json", "title": "A"},
        {"rel": "alternate", "href": "./x.json?v=2", "type": "application/json"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    assert findings_for(_check_url(root, live=False), "PTL-COL-001") == []


@pytest.mark.parametrize("lost", [True, False])
def test_an_item_link_with_another_query_makes_no_item_of_a_failed_collection(
    catalog: CatalogBuilder, lost: bool
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    if lost:
        (root / "roads" / "collection.json").unlink()
    links = [
        {"rel": "child", "href": "./roads/collection.json?v=1"},
        {"rel": "item", "href": "./roads/collection.json?v=2"},
    ]
    mutate_json(root / "catalog.json", lambda data: data.update(links=links))
    graph = CatalogGraph.load(root)
    graph.base_url = _BASE
    graph.unread = frozenset({PurePosixPath("roads/collection.json")} if lost else ())
    graph.keep_failed_items()
    assert graph.root is not None
    assert graph.is_incomplete(graph.root, containers=True)


def test_an_encoded_percent_sign_names_another_item(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = catalog.write()
    item = {"type": "Feature", "stac_version": "1.1.0", "id": "seg", "links": []}
    (root / "roads" / "a%20b.json").write_text(json.dumps(item), encoding="utf-8")
    (root / "roads" / "a b.json").write_text("[]", encoding="utf-8")
    links = [
        {"rel": "item", "href": "./a%2520b.json", "type": "application/geo+json", "title": "A"},
        {"rel": "alternate", "href": "./a%20b.json", "type": "application/json"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    assert findings_for(_check_url(root, live=False), "PTL-GEN-001") == []


def test_an_encoded_item_link_makes_no_item_of_a_malformed_collection(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "a b").mkdir()
    (root / "roads" / "a b" / "collection.json").write_text("{", encoding="utf-8")
    links = [
        {"rel": "item", "href": "./a%2520b/collection.json", "type": "application/geo+json"},
        {"rel": "child", "href": "./a%20b/collection.json", "type": "application/json"},
    ]
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].extend(links))
    dest = root.parent / "mirror"
    crawl(_BASE, dest, DirFetcher(root))
    graph = CatalogGraph.load(dest)
    graph.base_url = _BASE
    graph.keep_failed_items()
    roads = graph.nodes[PurePosixPath("roads/collection.json")]
    assert graph.is_incomplete(roads, containers=True)


def test_a_malformed_item_below_a_second_base_is_reported(catalog: CatalogBuilder) -> None:
    """The catalog claims a base above the URL of the crawl, and the item link is absolute."""
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "seg.json").write_text("{", encoding="utf-8")
    claim = {"rel": "self", "href": "https://data.example.org/catalog.json"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(claim))
    link = {"rel": "item", "href": f"{_BASE}roads/seg.json", "type": "application/geo+json"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    [finding] = findings_for(_check_url(root, live=False), "PTL-GEN-001")
    assert finding.path == "roads/seg.json"


@pytest.mark.parametrize("url", [True, False], ids=["crawl", "directory"])
def test_a_document_with_too_many_levels_is_not_valid_json(
    catalog: CatalogBuilder, url: bool
) -> None:
    """Each Python version has its own limit, so the depth is past all of them."""
    root = _nested(catalog)
    depth = 5_000_000
    deep = b'{"type": "Catalog", "x": ' + b"[" * depth + b"]" * depth + b"}"
    (root / "sector-1" / "catalog.json").write_bytes(deep)
    options = ValidationOptions(data=False)
    report = _check_url(root, live=False) if url else validate(root, options=options)
    [finding] = findings_for(report, "PTL-GEN-001")
    assert finding.path == "sector-1/catalog.json"
    assert "too many levels" in finding.message


def test_a_lost_child_does_not_hide_a_missing_child_link(catalog: CatalogBuilder) -> None:
    """The lost path is known, so it cannot stand in for the object that has no link."""
    catalog.collection("found")
    catalog.collection("lost")
    root = catalog.write()
    mutate_json(
        root / "catalog.json",
        lambda data: data["links"][-2].update(rel="alternate"),
    )
    fetcher = DirFetcher(root, broken={"lost/collection.json"})
    found = findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-002")
    assert [f.message for f in found] == [
        "contained object 'found/collection.json' has no child link"
    ]


@pytest.mark.parametrize(("lost", "groups"), [(True, False), (False, False), (True, True)])
def test_a_group_that_lost_its_item_can_belong_to_the_failed_collection(
    catalog: CatalogBuilder, lost: bool, groups: bool
) -> None:
    group_of = catalog.subcatalog("roads").subcatalog("2024")
    if groups:
        group_of.collection("streets")
    root = catalog.write()
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    links = [
        {"rel": "child", "href": "./roads/collection.json", "title": "Roads"},
        {"rel": "child", "href": "./roads/2024/catalog.json", "title": "2024"},
    ]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    mutate_json(root / "roads" / "catalog.json", lambda data: data.update(links=[]))
    link = {"rel": "item", "href": "./seg.json", "type": "application/geo+json", "title": "S"}
    group = root / "roads" / "2024" / "catalog.json"
    mutate_json(group, lambda data: data["links"].extend([link] if lost else []))
    fetcher = DirFetcher(root, broken={"roads/2024/seg.json"})
    found = findings_for(_check_url(root, fetcher, live=False), "PTL-LNK-002")
    assert [f.path for f in found] == ([] if lost and not groups else ["roads/catalog.json"])


def test_a_lost_item_does_not_hide_a_mirror_without_a_sync_time(catalog: CatalogBuilder) -> None:
    roads = catalog.collection(
        "roads", providers=mirror_providers(), updated="2026-07-01T00:00:00Z"
    )
    roads.item("seg1")
    root = catalog.write()
    fetcher = DirFetcher(root, broken={"roads/seg1/seg1.json"})
    found = findings_for(_check_url(root, fetcher, live=False), "PTL-PRO-003")
    assert [f.path for f in found] == ["catalog.json"]


def test_a_document_that_is_cut_short_on_disk_is_not_validated(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _nested(catalog)
    whole = Path.write_bytes
    sector = (root / "sector-1" / "catalog.json").read_bytes()

    def full_disk(path: Path, body: bytes) -> int:
        if body == sector:
            whole(path, body[:10])
            raise OSError(28, "No space left on device")
        return whole(path, body)

    monkeypatch.setattr(Path, "write_bytes", full_disk)
    report = _check_url(root, live=False)
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE}
    assert any("No space left on device" in f.message for f in report.findings)


def test_a_lost_sidecar_is_not_reported_as_absent(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    lost = {"sector-1/AGENTS.md", "sector-1/README.md"}
    report = _check_url(root, DirFetcher(root, broken=lost), live=False)
    assert {f.rule_id for f in report.findings} == {GEN_PARTIAL_TREE}
    assert report.passed


def test_url_mode_says_that_a_refused_sidecar_was_not_found(catalog: CatalogBuilder) -> None:
    """A host can refuse a file that is there, so no message says that it does not exist."""
    root = _nested(catalog)
    report = _check_url(root, _Answers(root, {"sector-1/AGENTS.md": 403}), live=False)
    found = {f.rule_id: f for f in report.findings if f.rule_id.startswith("PTL-FIL")}
    assert set(found) == {"PTL-FIL-001", "PTL-FIL-002"}
    for finding in found.values():
        assert "rashid did not find" in finding.message
        assert finding.fix_hint == "create sector-1/AGENTS.md, or make sure that rashid can read it"


def test_url_mode_reports_a_capped_crawl(catalog: CatalogBuilder) -> None:
    for i in range(6):
        catalog.collection(f"c{i}")
    root = catalog.write()
    report = _check_url(root, max_documents=3, live=False)
    notes = [f for f in report.findings if f.rule_id == GEN_PARTIAL_TREE]
    [gap] = [f for f in notes if "stopped at 3 documents" in f.message]
    assert gap.severity is Severity.WARNING
    assert "4 more linked document(s) were not read" in gap.message
    assert report.passed


def test_url_mode_accepts_the_directory_url(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    report = validate(
        _BASE.rstrip("/"),
        options=ValidationOptions(fetcher=DirFetcher(root), data=False, live=False),
    )
    assert report.files_checked == 5


def test_url_mode_leaves_no_temporary_tree_behind(
    catalog: CatalogBuilder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    root = _nested(catalog)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    _check_url(root, live=False)
    assert list(scratch.iterdir()) == []


def test_url_mode_does_not_report_a_missing_local_partition_or_scene(
    catalog: CatalogBuilder,
) -> None:
    """Rules that read the directory beside a collection stay quiet, not wrong."""
    catalog.collection("scenes")
    root = _nested(catalog)
    (root / "scenes" / "scene-a.tif").write_bytes(b"II*\x00")
    (root / "scenes" / "scene-b.tif").write_bytes(b"II*\x00")
    local = validate(root, options=ValidationOptions(data=False))
    assert "PTL-COL-005" in {f.rule_id for f in local.findings}
    remote = _check_url(root, live=False)
    assert "PTL-COL-005" not in {f.rule_id for f in remote.findings}


# --- the reader in URL mode ----------------------------------------------------


def test_reader_resolves_relative_assets_under_the_base(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    graph = CatalogGraph.load(root)
    graph.base_url = _BASE
    node = graph.nodes[PurePosixPath("sector-1/roads/collection.json")]
    reader = FilesystemHttpReader(graph)
    located = reader.locate(node, "./data.parquet")  # not on disk, as after a crawl
    assert located is not None
    assert located.is_remote
    assert located.source == f"{_BASE}sector-1/roads/data.parquet"


def test_reader_encodes_the_remote_url(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    graph = CatalogGraph.load(root)
    graph.base_url = _BASE
    node = graph.nodes[PurePosixPath("sector-1/roads/collection.json")]
    located = FilesystemHttpReader(graph).locate(node, "./my file.parquet")
    assert located is not None
    assert located.source == f"{_BASE}sector-1/roads/my%20file.parquet"


def test_url_mode_survives_an_asset_href_with_a_space(catalog: CatalogBuilder) -> None:
    """One unencoded href must not abort the data or live pass for the whole catalog."""
    root = _nested(catalog)
    mutate_json(
        root / "sector-1" / "roads" / "collection.json",
        lambda d: d["assets"]["data"].__setitem__("href", "./my file.parquet"),
    )
    prober = StatusProber()
    report = _check_url(root, live_prober=prober)
    assert LIV_UNAVAILABLE not in {f.rule_id for f in report.findings}
    assert f"{_BASE}sector-1/roads/my%20file.parquet" in prober.head_calls


def test_reader_prefers_the_file_on_disk(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    graph = CatalogGraph.load(root)
    graph.base_url = _BASE
    node = graph.nodes[PurePosixPath("sector-1/roads/collection.json")]
    (root / "sector-1" / "roads" / "data.parquet").write_bytes(b"PAR1")
    located = FilesystemHttpReader(graph).locate(node, "./data.parquet")
    assert located is not None
    assert not located.is_remote


def test_reader_without_a_base_keeps_a_missing_file_unfetchable(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    graph = CatalogGraph.load(root)
    node = graph.nodes[PurePosixPath("sector-1/roads/collection.json")]
    assert FilesystemHttpReader(graph).locate(node, "./data.parquet") is None


def test_local_only_reader_drops_the_remote_answer_in_url_mode(catalog: CatalogBuilder) -> None:
    root = _nested(catalog)
    graph = CatalogGraph.load(root)
    graph.base_url = _BASE
    node = graph.nodes[PurePosixPath("sector-1/roads/collection.json")]
    assert LocalOnlyReader(graph).locate(node, "./data.parquet") is None


# --- the CLI ---------------------------------------------------------------------


def test_cli_accepts_a_catalog_url(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _nested(catalog)
    seen: dict[str, Any] = {}

    def fake_validate(location: Path | str, *, options: ValidationOptions) -> Report:
        seen["location"] = location
        seen.update(vars(options))
        return validate(
            location,
            options=ValidationOptions(
                fetcher=DirFetcher(root), live_prober=FakeProber(), data=False
            ),
        )

    monkeypatch.setattr("rashid_core.cli.validate", fake_validate)
    result = CliRunner().invoke(main, ["check", _ROOT_URL])
    assert seen["location"] == _ROOT_URL
    assert seen["live"] is None  # the runner decides the default per mode
    assert "PTL-GEN-002" in result.output


def test_cli_still_rejects_a_missing_path() -> None:
    result = CliRunner().invoke(main, ["check", "/no/such/catalog"])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_cli_rejects_http_with_a_clear_message() -> None:
    result = CliRunner().invoke(main, ["check", "http://h/cat"])
    assert result.exit_code == 2
    assert "only https" in result.output


@pytest.mark.parametrize(
    "base",
    [
        "http://pub.example/",
        "pub.example",
        "https://",
        "https://[",
        "https://:443/",
        "https://pub.example:99999/",
        "https://pub.example/c/#v",
        "https://pub.example/c?v=1",
    ],
)
@pytest.mark.parametrize("live", ["--live", "--no-live"])
def test_cli_refuses_a_live_base_url_that_is_not_https(
    tmp_path: Path, base: str, live: str
) -> None:
    result = CliRunner().invoke(main, ["check", str(tmp_path), live, "--live-base-url", base])
    assert result.exit_code == 2
    assert "must be an https URL" in result.output


@pytest.mark.parametrize("live", [[], ["--no-live"]])
def test_cli_refuses_live_strict_without_the_live_pass(tmp_path: Path, live: list[str]) -> None:
    result = CliRunner().invoke(main, ["check", str(tmp_path), "--live-strict", *live])
    assert result.exit_code == 2
    assert "pass --live" in result.output


def test_live_strict_fails_the_run_for_a_host_that_does_not_answer(
    catalog: CatalogBuilder,
) -> None:
    """A closed port is enough to fail."""
    root = str(catalog.write())
    options = ["--live", "--live-base-url", "https://127.0.0.1:9/", "--no-data"]
    codes = [
        CliRunner().invoke(main, ["check", root, *options, *flag]).exit_code
        for flag in ([], ["--live-strict"])
    ]
    assert codes == [0, 1]


def test_live_strict_needs_no_live_flag_with_a_url(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Down(FakeProber):
        def get_range(self, url: str) -> ProbeResponse:
            raise OSError("connection reset")

    root = catalog.write()
    monkeypatch.setattr(remote_mod, "_StoreFetcher", lambda: DirFetcher(root))
    monkeypatch.setattr("rashid_core.live._DefaultProber", _Down)

    def run(*flags: str) -> int:
        return CliRunner().invoke(main, ["check", _ROOT_URL, "--no-data", *flags]).exit_code

    assert [run(), run("--live-strict"), run("--live-strict", "--no-live")] == [0, 1, 2]


def test_cli_refuses_live_base_url_with_a_url() -> None:
    result = CliRunner().invoke(main, ["check", _ROOT_URL, "--live-base-url", _BASE])
    assert result.exit_code == 2
    assert "not needed" in result.output


def test_cli_refuses_local_data_scope_with_a_url() -> None:
    result = CliRunner().invoke(main, ["check", _ROOT_URL, "--data-scope", "local"])
    assert result.exit_code == 2
    assert "on disk" in result.output


def test_cli_help_names_the_url_form() -> None:
    result = CliRunner().invoke(main, ["check", "--help"])
    assert "published under" in result.output


# --- the default fetcher -------------------------------------------------------


def test_default_fetcher_refuses_non_https() -> None:
    with pytest.raises(ValueError, match="https"):
        _StoreFetcher().get("http://h/catalog.json")


def test_default_fetcher_sends_a_named_user_agent(https_server: HttpsServer) -> None:
    https_server.routes["/catalog.json"] = Route(body=b"{}")

    fetched = _StoreFetcher().get(https_server.url("catalog.json"))

    assert fetched == Fetched(status=200, body=b"{}")
    assert https_server.seen[0].headers["user-agent"].startswith("rashid/")


@pytest.mark.parametrize("status", [403, 404, 500])
def test_default_fetcher_turns_http_errors_into_statuses(
    https_server: HttpsServer, status: int
) -> None:
    https_server.routes["/catalog.json"] = Route(status=status)

    assert _StoreFetcher().get(https_server.url("catalog.json")) == Fetched(status=status)


def test_default_fetcher_raises_fetch_error_without_a_status() -> None:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(FetchError, match=f"GET https://127.0.0.1:{port}/catalog.json"):
        _StoreFetcher().get(f"https://127.0.0.1:{port}/catalog.json")


def test_default_fetcher_refuses_a_redirect_to_http(https_server: HttpsServer) -> None:
    https_server.routes["/catalog.json"] = Route(
        status=301, headers={"Location": "http://127.0.0.1:9/catalog.json"}
    )
    https_server.routes["/moved.json"] = Route(status=301, headers={"Location": "/catalog2.json"})
    https_server.routes["/catalog2.json"] = Route(body=b"{}")

    with pytest.raises(FetchError, match="redirect"):
        _StoreFetcher().get(https_server.url("catalog.json"))
    assert _StoreFetcher().get(https_server.url("moved.json")) == Fetched(status=200, body=b"{}")


def test_default_fetcher_caps_the_body(
    https_server: HttpsServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(remote_mod, "MAX_BODY_BYTES", 8)
    https_server.routes["/catalog.json"] = Route(body=b"x" * 9)

    with pytest.raises(FetchError, match="exceeds 8"):
        _StoreFetcher().get(https_server.url("catalog.json"))


def test_default_fetcher_crawls_a_served_tree(
    catalog: CatalogBuilder, https_server: HttpsServer, tmp_path: Path
) -> None:
    """The whole crawl against a real server: every document, and one missing child."""
    catalog.collection("roads")
    catalog.collection("rivers")
    root = catalog.write()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        https_server.routes[f"/{rel}"] = Route(body=path.read_bytes())
    missing = next(r for r in https_server.routes if r.endswith("collection.json"))
    del https_server.routes[missing]
    base = https_server.url("")

    result = crawl(base, tmp_path / "tree")

    assert result.statuses[f"{base}{missing.lstrip('/')}"] == 404
    assert result.errors == {}
    fetched = {p.relative_to(tmp_path / "tree").as_posix() for p in (tmp_path / "tree").rglob("*")}
    assert "catalog.json" in fetched
    assert missing.lstrip("/") not in fetched


def test_crawl_result_is_a_plain_record() -> None:
    result = Crawl(base=_BASE)
    assert result.statuses == {}
    assert result.errors == {}
    assert not result.capped


def test_options_can_be_reused_without_resolving_the_callers_live_default(
    catalog: CatalogBuilder,
) -> None:
    root = _nested(catalog)
    prober = StatusProber()
    options = ValidationOptions(data=False, fetcher=DirFetcher(root), live_prober=prober)

    local = validate(root, options=options)
    assert not any(f.rule_id.startswith("PTL-LIV") for f in local.findings)
    remote = validate(_ROOT_URL, options=options)
    assert remote.files_checked == local.files_checked
    assert options.live is None
    assert prober.range_calls  # URL mode still probes the host after a local validation.


def test_signed_request_target_matches_crawl_status_and_data_reader(
    catalog: CatalogBuilder, tmp_path: Path
) -> None:
    from rashid_core._href import live_host_href, request_target

    asset_href = "./data%20file.parquet?token=x#piece"
    catalog.collection("roads", assets={"data": {"href": asset_href}})
    root = catalog.write()
    child_href = "./roads/collection.json?token=x#one"
    mutate_json(
        root / "catalog.json",
        lambda d: next(link for link in d["links"] if link.get("rel") == "child").update(
            href=child_href
        ),
    )
    dest = tmp_path / "download"
    fetched = crawl(_BASE, dest, DirFetcher(root))
    target = request_target(".", child_href)
    assert target == "roads/collection.json?token=x#one"
    assert fetched.statuses[wire_url(_BASE, target)] == 200
    assert live_host_href(".", child_href, _BASE) == wire_url(_BASE, target)
    graph = CatalogGraph.load(dest)
    graph.base_url = _BASE
    node = graph.nodes[PurePosixPath("roads/collection.json")]
    asset_target = request_target("roads", asset_href)
    assert asset_target == "roads/data%20file.parquet?token=x#piece"
    located = FilesystemHttpReader(graph).locate(node, asset_href)
    assert located is not None
    assert located.source == wire_url(_BASE, asset_target)
    assert live_host_href("roads", asset_href, _BASE) == located.source


_GUIDE_LINKS = """
[gone](./docs/gone%20page.md?sig=secret#top), [again](roads/../docs/gone%20page.md?sig=secret), [directory](./roads/), [pages](./pages/),
[collection](roads/collection.json), [outside](../x.md), [private](./private.md),
and [terms](./terms.md)
"""


@pytest.mark.parametrize("live", [True, False])
def test_the_live_pass_asks_for_the_guide_links_of_a_crawl(
    catalog: CatalogBuilder, live: bool
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    with (root / "README.md").open("a", encoding="utf-8") as readme:
        readme.write(_GUIDE_LINKS)
    license_link = {"rel": "license", "href": "./terms.md", "type": "text/markdown"}
    mutate_json(root / "catalog.json", lambda data: data["links"].append(license_link))
    gone = f"{_BASE}docs/gone%20page.md?sig=secret"
    absent_too = {f"{_BASE}terms.md": 404, f"{_BASE}roads": 404}
    prober = StatusProber(
        {gone: 404, f"{_BASE}pages/": 404, f"{_BASE}private.md": 403, **absent_too}
    )
    report = _check_url(root, live=live, live_prober=prober)
    expected = ["README.md: 1 link names no file in the catalog: '../x.md'"]
    if live:
        hrefs = "'./docs/gone%20page.md', './pages/'"
        expected.append(f"README.md: 2 links name no file on the host: {hrefs}")
    assert [f.message for f in findings_for(report, "PTL-FIL-006")] == expected
    notes = [f.message for f in findings_for(report, GEN_PARTIAL_TREE)]
    assert any("links in README.md and AGENTS.md" in note for note in notes) is not live
    assert prober.head_calls.count(gone) == int(live)


def _with_guide(root: Path, text: str) -> Path:
    with (root / "README.md").open("a", encoding="utf-8") as readme:
        readme.write(f"\n{text}\n")
    return root


@pytest.mark.parametrize(
    "options",
    [
        {"rules": ()},
        {"config": RulesConfig(disabled=frozenset({"PTL-FIL-006"}))},
    ],
    ids=["no-rules", "disabled"],
)
@pytest.mark.parametrize("live", [True, False])
def test_a_crawl_without_the_guide_rule_asks_for_no_guide_link(
    catalog: CatalogBuilder, options: dict[str, Any], live: bool
) -> None:
    root = _with_guide(catalog.write(), "[a](./gone.md)")
    prober = StatusProber({f"{_BASE}gone.md": 404})
    report = _check_url(root, live=live, live_prober=prober, **options)
    assert not [url for url in prober.head_calls if "gone" in url]
    assert "PTL-FIL-006" not in {f.rule_id for f in report.findings}
    assert not any("links in README.md" in f.message for f in report.findings)


def test_a_crawl_says_that_disabled_live_checks_leave_the_guides_unasked(
    catalog: CatalogBuilder,
) -> None:
    disabled = check_ids("live", enables_pass_only=True)
    report = _check_url(catalog.write(), live=True, config=RulesConfig(disabled=disabled))
    assert any("links in README.md" in f.message for f in findings_for(report, GEN_PARTIAL_TREE))


@pytest.mark.parametrize(
    ("link", "status", "count"),
    [
        ("[a](./gone/)", 400, 1),
        ("[a](./gone.md)", 400, 0),
        ("[a](./gone.md)", 410, 1),
        ("[a](./gone.md)", 501, 0),
        ("[a](./gone.md)", 408, 0),
    ],
)
def test_only_some_answers_show_that_a_guide_target_is_absent(
    catalog: CatalogBuilder, link: str, status: int, count: int
) -> None:
    root = _with_guide(catalog.write(), link)
    prober = StatusProber({f"{_BASE}gone.md": status, f"{_BASE}gone/": status})
    report = _check_url(root, live=True, live_prober=prober)
    assert len(findings_for(report, "PTL-FIL-006")) == count


def _declare(root: Path, **link: str) -> None:
    mutate_json(root / "catalog.json", lambda data: data["links"].append({"rel": "about", **link}))


@pytest.mark.parametrize("links", [["./docs/a.md"], []], ids=["directory", "glob"])
def test_a_question_mark_in_a_fragment_is_no_query(
    catalog: CatalogBuilder, links: list[str]
) -> None:
    if not links:
        mutate = {"partition:glob": "./docs/*.parquet"}
        catalog.overrides.update(mutate)
    root = _with_guide(catalog.write(), "[a](./docs/#top?tab=data)")
    for href in links:
        _declare(root, href=href)
    report = _check_url(root, live=True, live_prober=StatusProber({f"{_BASE}docs/": 404}))
    assert findings_for(report, "PTL-FIL-006") == []


def test_a_glob_that_no_url_can_hold_covers_no_guide_link(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", **{"partition:glob": "./\ud800/*.parquet"})
    root = _with_guide(catalog.write(), "[a](./gone.md)")
    report = _check_url(root, live=True, live_prober=StatusProber({f"{_BASE}gone.md": 404}))
    assert len(findings_for(report, "PTL-FIL-006")) == 1


def test_a_dead_host_hides_no_guide_link_that_has_an_answer(catalog: CatalogBuilder) -> None:
    root = _with_guide(catalog.write(), "[a](./gone.md) [b](./down.md) [c](./lost.md)")

    class Dying(StatusProber):
        def head(self, url: str) -> ProbeResponse:
            if "down" in url:
                raise OSError("connection refused")
            return super().head(url)

    prober = Dying({f"{_BASE}gone.md": 404, f"{_BASE}lost.md": 404})
    report = _check_url(root, live=True, live_prober=prober)
    [finding] = findings_for(report, "PTL-FIL-006")
    assert finding.message.endswith("2 links name no file on the host: './gone.md', './lost.md'")
    assert len([f for f in report.findings if "guide link " in f.message]) == 1


@pytest.mark.parametrize(("status", "strict"), [(429, False), (503, True)])
def test_a_guide_link_without_an_answer_is_reported_once(
    catalog: CatalogBuilder, status: int, strict: bool
) -> None:
    root = _with_guide(catalog.write(), "[a](./a.md?sig=secret) [b](./b.md) [c](./c.md)")
    prober = StatusProber({f"{_BASE}a.md?sig=secret": status, f"{_BASE}b.md": status})
    report = _check_url(root, live=True, live_prober=prober, live_strict=strict)
    [finding] = [f for f in report.findings if "guide link" in f.message]
    severity = Severity.ERROR if strict else Severity.WARNING
    assert (finding.rule_id, finding.severity) == ("PTL-LIV-000", severity)
    assert finding.message == (
        f"guide link './a.md' in README.md: HEAD {_BASE}a.md returned {status}; unreachable;"
        " 1 more without an answer"
    )
    assert findings_for(report, "PTL-FIL-006") == []


def test_one_target_of_two_guides_is_asked_once(catalog: CatalogBuilder) -> None:
    catalog.collection("roads")
    root = _with_guide(catalog.write(), "[a](./docs/a.md)")
    with (root / "roads" / "README.md").open("a", encoding="utf-8") as readme:
        readme.write("\n[a](../docs/a.md)\n")
    prober = StatusProber({f"{_BASE}docs/a.md": 404})
    report = _check_url(root, live=True, live_prober=prober)
    assert len(findings_for(report, "PTL-FIL-006")) == 2
    assert prober.head_calls.count(f"{_BASE}docs/a.md") == 1


@pytest.mark.parametrize("target", ["docs//a.md", "docs/."])
def test_a_guide_link_is_asked_as_it_is_written(catalog: CatalogBuilder, target: str) -> None:
    root = _with_guide(catalog.write(), f"[a](./{target})")
    url = f"{_BASE}{target.removesuffix('.') if target.endswith('/.') else target}"
    report = _check_url(root, live=True, live_prober=StatusProber({url: 404}))
    assert len(findings_for(report, "PTL-FIL-006")) == 1


def test_a_glob_covers_a_file_that_a_link_names_with_a_query(catalog: CatalogBuilder) -> None:
    catalog.overrides.update({"partition:glob": "./parts/*.parquet"})
    root = _with_guide(catalog.write(), "[a](./parts/a.parquet)")
    _declare(root, href="./parts/a.parquet?v=1")
    prober = StatusProber({f"{_BASE}parts/a.parquet": 404})
    report = _check_url(root, live=True, live_prober=prober)
    assert findings_for(report, "PTL-FIL-006") == []


@pytest.mark.parametrize("declared", ["./data.zarr", "./data.zarr/", "./data.zarr?sig=abc"])
@pytest.mark.parametrize("guide", ["data.zarr", "data.zarr/"])
@pytest.mark.parametrize("primary", [None, "s3://b/data.zarr"])
def test_a_guide_link_to_a_zarr_store_is_not_asked(
    catalog: CatalogBuilder, declared: str, guide: str, primary: str | None
) -> None:
    """A store is a prefix, and a host can answer 404 for it."""
    asset = {**default_asset(), "href": declared, "type": "application/vnd.zarr"}
    if primary is not None:
        asset = {**asset, "href": primary, "alternate": {"web": {"href": declared}}}
    catalog.collection("roads", assets={"data": asset})
    root = _with_guide(catalog.write(), f"[a](./roads/{guide})")
    prober = StatusProber({f"{_BASE}roads/data.zarr{slash}": 404 for slash in ("", "/")})
    report = _check_url(root, live=True, live_prober=prober)
    assert findings_for(report, "PTL-FIL-006") == []


def _check_absent(catalog: CatalogBuilder, guide: str, declared: str) -> Report:
    """Check a crawl whose README links ``guide``, which answers 404, beside a declared link."""
    root = _with_guide(catalog.write(), f"[a]({guide})")
    _declare(root, href=declared)
    url = f"{_BASE}{guide.removeprefix('./')}"
    return _check_url(root, live=True, live_prober=StatusProber({url: 404}))


@pytest.mark.parametrize(
    ("guide", "declared"),
    [
        ("./gone.md?v=1", "./gone.md?v=1"),
        ("./gone.md", "./gone.md"),
        ("./gone.md", f"{_BASE}gone.md"),
    ],
    ids=["probed", "declared", "absolute"],
)
def test_a_guide_link_to_a_linked_file_gives_only_the_link_finding(
    catalog: CatalogBuilder, guide: str, declared: str
) -> None:
    report = _check_absent(catalog, guide, declared)
    assert len(findings_for(report, "PTL-LIV-006")) == 1
    assert findings_for(report, "PTL-FIL-006") == []


def test_a_guide_link_to_the_files_of_a_glob_is_not_asked(catalog: CatalogBuilder) -> None:
    catalog.collection("roads", **{"partition:glob": "./p/*.parquet"})
    root = _with_guide(catalog.write(), "[a](roads/p/1.parquet) [b](roads/p/) [c](roads/)")
    prober = StatusProber(
        dict.fromkeys([f"{_BASE}roads/p/1.parquet", f"{_BASE}roads/p/", f"{_BASE}roads/"], 404)
    )
    assert findings_for(_check_url(root, live=True, live_prober=prober), "PTL-FIL-006") == []


def test_a_host_that_fails_on_a_guide_link_gives_one_warning(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    with (root / "README.md").open("a", encoding="utf-8") as readme:
        readme.write("\n[a](./a.md?sig=secret) and [b](./b.md)\n")

    class DeadForGuides(StatusProber):
        def head(self, url: str) -> ProbeResponse:
            if url.endswith((".json", "S.md", "README.md")):
                return super().head(url)
            raise OSError(f"{url}: connection refused")

    report = _check_url(root, live=True, live_prober=DeadForGuides())
    failed = [f for f in report.findings if "guide link " in f.message]
    assert [f.rule_id for f in failed] == ["PTL-LIV-000"]
    assert "secret" not in failed[0].message
    assert findings_for(report, "PTL-FIL-006") == []
