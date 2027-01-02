"""URL mode: reading a published catalog by following its links, served from disk by a fake.

A test can drop a document from the host but not the tree, the fault URL mode exists to catch.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote, urlsplit

import pytest
from click.testing import CliRunner

from rashid_core import ValidationOptions, validate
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
from rashid_core.remote import (
    Crawl,
    Fetched,
    FetchError,
    _StoreFetcher,
    crawl,
)
from rashid_core.report import Report
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder, mutate_json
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
        rel = unquote(urlsplit(url[len(self.base) :]).path)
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
    from tests.conftest import write_language_trees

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
    assert [f.rule_id for f in findings if f.actual == href] == ["PTL-LNK-006"]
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


def test_url_mode_says_that_a_refused_sidecar_was_not_found(catalog: CatalogBuilder) -> None:
    """A host can refuse a file that is there, so no message says that it does not exist."""
    root = _nested(catalog)
    report = _check_url(root, DirFetcher(root, broken={"sector-1/AGENTS.md"}), live=False)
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
    assert [f.severity for f in notes if "stopped at 3 documents" in f.message] == [
        Severity.WARNING
    ]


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
