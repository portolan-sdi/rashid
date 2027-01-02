"""Pure policy contracts for the href owner; behavioral cases use the CLI."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core._href import (
    crawl_prefix,
    href_host,
    is_absolute_href,
    is_catalog_url,
    is_https_href,
    live_host_href,
    location_key,
    normalize_live_base,
    object_location,
    redirect_url,
    relative_path,
    resolve_live_base,
    safe_crawl_path,
    self_link_base,
    split_catalog_url,
    structural_prefix,
)
from rashid_core.catalog import CatalogGraph
from tests.conftest import CatalogBuilder, nest_items_under_organizing_catalog

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("href", "absolute", "https", "catalog"),
    [
        ("./file.json", False, False, False),
        ("/file.json", True, False, False),
        ("//host/file.json", True, False, False),
        ("s3://bucket/file", True, False, False),
        ("https://host/file", True, True, True),
        ("HTTPS://host/file", True, True, True),
        ("https:///file", True, True, False),
    ],
)
def test_absolute_and_fetch_policies(href: str, absolute: bool, https: bool, catalog: bool) -> None:
    assert is_absolute_href(href) is absolute
    assert is_https_href(href) is https
    assert is_catalog_url(href) is catalog


@pytest.mark.parametrize(
    ("href", "structural", "crawled", "live"),
    [
        ("../catalog.json", "../catalog.json", "catalog.json", "https://h/cat/catalog.json"),
        ("https://h/cat/a", "a", "a", "https://h/cat/a"),
        ("https://h/else/a", None, None, "https://h/else/a"),
        ("https://else/cat/a", None, None, None),
        ("http://h/cat/a", None, None, None),
        ("/a", None, None, None),
        ("../../outside.json", "../../outside.json", None, None),
    ],
)
def test_three_containment_policies(
    href: str, structural: str | None, crawled: str | None, live: str | None
) -> None:
    base = "https://h/cat/"
    assert structural_prefix(href, base) == structural
    assert crawl_prefix(base, "roads", href) == crawled
    assert live_host_href("roads", href, base) == live


def test_structural_prefix_allows_non_https_self_bases() -> None:
    assert structural_prefix("http://h/cat/a", "http://h/cat/") == "a"
    assert crawl_prefix("http://h/cat/", "", "http://h/cat/a") is None
    assert structural_prefix("https://h/cat/a", None) is None
    assert live_host_href("roads", "./a", None) is None
    assert live_host_href("roads", "#license", "https://h/cat/") is None
    assert live_host_href("roads", "?v=1", "https://h/cat/") is None
    assert live_host_href("roads", "https://h/a", None) == "https://h/a"
    assert live_host_href("roads", "https://H/a", "https://h/cat/") == "https://H/a"


@pytest.mark.parametrize("candidate", ["", ".", "..", "../a", "/a", "a\\b", "a\x00b"])
def test_crawl_filesystem_safety(candidate: str) -> None:
    assert safe_crawl_path(candidate) is None


def test_graph_and_crawl_keep_their_path_policies() -> None:
    # The crawl also rejects separators that could escape the temporary tree on Windows.
    assert relative_path(".", "..hidden/a") == "..hidden/a"
    assert relative_path("roads", "../..a.md") == "..a.md"
    assert relative_path(".", "..") is None
    assert relative_path(".", "..\\a") is None
    assert relative_path("roads", "../../a") is None
    assert safe_crawl_path("..hidden/a") == "..hidden/a"
    assert relative_path("roads", "../catalog.json") == "catalog.json"
    assert relative_path("roads", "https://h/a") is None
    assert relative_path(".", "") is None
    assert relative_path(".", "./") is None
    assert safe_crawl_path("a/../b") == "b"


@pytest.mark.parametrize(
    ("explicit", "crawled", "claimed", "expected"),
    [
        (None, None, None, (None, False)),
        ("https://explicit", "https://crawl/", "https://self/", ("https://explicit/", True)),
        (None, "https://crawl///", "https://self/", ("https://crawl/", True)),
        (None, None, "https://self/", ("https://self/", False)),
        (None, None, "http://self/", (None, False)),
        (None, None, "https:///missing-host", (None, False)),
    ],
)
def test_live_base_precedence(
    explicit: str | None,
    crawled: str | None,
    claimed: str | None,
    expected: tuple[str | None, bool],
) -> None:
    assert resolve_live_base(explicit, crawled, claimed) == expected


def test_live_base_validation_and_location_normalization() -> None:
    assert normalize_live_base("HTTPS://H/cat///") == "HTTPS://H/cat/"
    with pytest.raises(ValueError, match="live base_url must be an https URL"):
        resolve_live_base("http://explicit/", "https://crawl/", "https://self/")
    with pytest.raises(ValueError, match="live base_url must be an https URL"):
        normalize_live_base("https:///missing-host")
    assert location_key("https://H:443/a/../b//") == location_key("https://h/b/")
    assert location_key("https://h:8443/b") != location_key("https://h/b")
    assert split_catalog_url("HTTPS://H/cat/catalog.json?q#f") == (
        "https://h/cat/",
        "https://h/cat/catalog.json",
    )


def test_self_base_requires_the_root_filename(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    graph = CatalogGraph.load(root)
    node = graph.root
    assert node is not None
    assert self_link_base(None) is None
    for links in (
        None,
        [None],
        [{"rel": "root"}],
        [{"rel": "self", "href": "./catalog.json"}],
        [{"rel": "self", "href": "https://h/other.json"}],
    ):
        node.data["links"] = links
        assert self_link_base(node) is None
    node.data["links"] = [{"rel": "self", "href": "https://h/cat/catalog.json"}]
    assert self_link_base(node) == "https://h/cat/"


def test_rebuilding_graph_indexes_from_source_is_order_independent(catalog: CatalogBuilder) -> None:
    collection = catalog.collection("roads")
    for name in ("a", "b", "c"):
        collection.item(name)
    root = catalog.write()
    nest_items_under_organizing_catalog(root, root / "roads")
    loaded = CatalogGraph.load(root)
    paths = list(loaded.nodes)
    expected = [PurePosixPath(f"roads/2024/{name}/{name}.json") for name in ("a", "b", "c")]
    # Exhaust all rotations and their reversals; every cache is rebuilt from
    # the original nodes rather than patched after building another index.
    for offset in range(len(paths)):
        order = paths[offset:] + paths[:offset]
        for permutation in (order, order[::-1]):
            rebuilt = CatalogGraph(root, nodes={path: loaded.nodes[path] for path in permutation})
            owner = rebuilt.nodes[PurePosixPath("roads/collection.json")]
            assert [n.path for n in rebuilt.items_of(owner)] == expected
            before = [n.path for n in rebuilt.children_of(owner)]
            assert [n.path for n in rebuilt.items_of(owner)] == expected
            assert [n.path for n in rebuilt.children_of(owner)] == before
            assert all(rebuilt.enclosing_collection_of(n) is owner for n in rebuilt.items_of(owner))
            # The href owner must give an idempotent path when rebuilding links.
            for path in expected:
                assert relative_path(".", str(path)) == str(path)


@pytest.mark.parametrize("suffix", ["?token=x#piece", "#piece", "?token=%3F%23", "?#", "?"])
def test_suffix_is_ignored_for_containment_and_retained_for_wire_and_live(suffix: str) -> None:
    from rashid_core._href import containment_href, href_suffix, wire_url

    href = "./a%20b.parquet" + suffix
    assert containment_href(href) == "./a%20b.parquet"
    assert href_suffix(href) == suffix
    assert relative_path("roads", href) == "roads/a%20b.parquet"
    assert crawl_prefix("https://h/cat/", "roads", href) == "roads/a%20b.parquet" + suffix
    assert live_host_href("roads", href, "https://h/cat/") == (
        "https://h/cat/roads/a%20b.parquet" + suffix
    )
    assert wire_url("https://h/cat/", "roads/a%20b.parquet" + suffix) == (
        "https://h/cat/roads/a%20b.parquet" + suffix
    )
    assert wire_url("https://h/cat/", "a b.parquet" + suffix) == (
        "https://h/cat/a%20b.parquet" + suffix
    )


def test_uri_reference_grammar_preserves_encoded_and_reserved_characters() -> None:
    from rashid_core._href import is_uri_reference

    for href in (
        "",
        "?",
        "#",
        "./a%20b.parquet",
        "../file;v=1",
        "https://h/a?x=%23%3F#fragment",
        "https://user:password@h:443/a",
        "https://[::1]/a",
        "mailto:a@example.org",
        "urn:example:animal:ferret:nose",
        "//host/path",
        "/absolute/path",
        "./x:y",
    ):
        assert is_uri_reference(href), href
    for href in (
        "./a b",
        "./a%",
        "./a%2x",
        "./a\\b",
        "./café",
        "./a[0]",
        "./a?q=[x]",
        "./a#one#two",
        "1scheme:path",
        ":path",
        "https://[broken",
        "https://h:port/a",
        "\nhttps://h/a",
        "https://h/a\r",
        "https://h/a\x7f",
        "https://h/a\x00",
    ):
        assert not is_uri_reference(href), href


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        ("https://HOST:443/a", "https://host/a#fragment", True),
        ("http://host:80/a", "http://host/a", True),
        ("https://[::1]:443/a", "https://[::1]/a", True),
        ("https://host:444/a", "https://host/a", False),
        ("https://host:bad/a", "https://host/a", False),
        ("https://host/%61", "https://host/a", True),
        ("https://host/a%2fb", "https://host/a%2Fb", False),
        ("https://host/a%3Bb", "https://host/a;b", True),
        ("https://host/a%20b", "https://host/a b", True),
        ("https://host/%E6%9D%B1%E4%BA%AC", "https://host/東京", True),
        ("https://host/a%3Bb?x=1", "https://host/a;b?x=1", False),
        ("https://host/%61?x=1", "https://host/a?x=1", False),
        ("https://host/a%2Fb", "https://host/a/b", False),
        ("https://host/a%3Fb", "https://host/a?b", False),
        ("https://host/a%23b", "https://host/a#b", False),
        ("https://host/a//b", "https://host/a/b", False),
        ("https://host/a/../b", "https://host/b", False),
        ("https://host/a/%2e/b", "https://host/a/./b", False),
        ("https://host/a?x=1", "https://host/a?x=2", False),
    ],
)
def test_object_location(left: str, right: str, equal: bool) -> None:
    assert (object_location(left) == object_location(right)) is equal


def test_file_location(tmp_path: Path) -> None:
    path = tmp_path / "a b.json"
    assert object_location(path.as_uri()) == object_location(
        str(tmp_path.as_uri()) + "/x/../a%20b.json"
    )


@pytest.mark.parametrize("href", ["https://[broken/a", "https://host／a"])
def test_malformed_authorities_are_safe_at_every_href_entry_point(href: str) -> None:
    from rashid_core._href import is_uri_reference, split_href

    assert split_href(href) is None
    assert is_absolute_href(href)
    assert not is_catalog_url(href)
    assert not is_https_href(href)
    assert not is_uri_reference(href)
    assert relative_path("roads", href) is None
    assert crawl_prefix("https://h/", "roads", href) is None
    assert live_host_href("roads", href, "https://h/") is None
    assert live_host_href("roads", "./a", href) is None
    assert resolve_live_base(None, None, href) == (None, False)
    assert location_key(href) is None
    assert object_location(href) is None
    assert object_location("./a", base=href) is None
    with pytest.raises(ValueError, match="catalog URL must be https"):
        split_catalog_url(href)
    with pytest.raises(ValueError, match="live base_url must be an https URL"):
        normalize_live_base(href)
    assert location_key("https://h:bad/a") is None


def test_local_resolution_decodes_once_and_keeps_request_spelling() -> None:
    from rashid_core._href import local_path, request_target

    directory = "my%20%2520%20roads"
    href = "./a%20b%2520.parquet?token=x#piece"
    assert relative_path(directory, href) == "my%20%2520%20roads/a%20b%2520.parquet"
    assert local_path(directory, href) == "my %20 roads/a b%20.parquet"
    assert request_target(directory, href) == (
        "my%20%2520%20roads/a%20b%2520.parquet?token=x#piece"
    )
    for unsafe in ("%2e%2e/%2e%2e/outside", "%2Foutside", "a%5Cb", "a%00b"):
        assert local_path("roads", unsafe) is None
        assert request_target("roads", unsafe) == "roads/" + unsafe


# Real hrefs from tokyo-open-data and barcelona-open-data (rashid#338).
_TOKYO = "./2017年度ツバメの巣分布マップ.parquet"
_TOKYO_WIRE = (
    "2017%E5%B9%B4%E5%BA%A6%E3%83%84%E3%83%90%E3%83%A1%E3%81%AE"
    "%E5%B7%A3%E5%88%86%E5%B8%83%E3%83%9E%E3%83%83%E3%83%97.parquet"
)
_BARCELONA = "./0601040100_Parcel·lari_POL_v.parquet"
_BARCELONA_WIRE = "0601040100_Parcel%C2%B7lari_POL_v.parquet"


def test_iri_reference_grammar_follows_rfc_3987() -> None:
    from rashid_core._href import is_iri_reference, is_uri_reference

    for href in (
        _TOKYO,
        _BARCELONA,
        "./café",
        "../東京/collection.json",
        "./%E6%9D%B1/東京",
        "./\U00020000.json",
        "./a?q=",
        "https://例え.テスト/パス?クエリ=値#断片",
    ):
        assert is_iri_reference(href), href
    for href in (
        "./Linee impianto a fune.parquet",
        "./東京 駅.parquet",
        "./東京[0]",
        "./東京%",
        "./a\x85b",
        "./a",
        "./a#",
        "./a﷐",
        "./a￾",
        "./a\ud800",
        "./a\u200eb",
        "./a\u202eb",
        "https://h/東京\x7f",
        "\nhttps://h/東京",
    ):
        assert not is_iri_reference(href), href
    assert not is_uri_reference(_TOKYO)


@pytest.mark.parametrize(
    ("href", "wire"),
    [(_TOKYO, _TOKYO_WIRE), (_BARCELONA, _BARCELONA_WIRE)],
    ids=["tokyo", "barcelona"],
)
def test_wire_url_maps_an_iri_to_its_utf8_uri(href: str, wire: str) -> None:
    from rashid_core._href import wire_url

    assert wire_url("https://h/cat/", href[2:]) == "https://h/cat/" + wire
    assert wire_url("", "https://h/cat/" + href[2:]) == "https://h/cat/" + wire


def test_wire_url_maps_an_iri_query_and_fragment_to_utf8() -> None:
    from rashid_core._href import wire_url

    assert wire_url("https://h/", "東.parquet?name=東&x=%20#東") == (
        "https://h/%E6%9D%B1.parquet?name=%E6%9D%B1&x=%20#%E6%9D%B1"
    )


# --- redirects and authorities ---------------------------------------------------


@pytest.mark.parametrize(
    ("location", "target"),
    [
        ("a//b", "https://h/d/a//b"),
        ("/a//b", "https://h/a//b"),
        ("./a//b/../c", "https://h/d/a//c"),
        ("../x", "https://h/x"),
        ("../../x", "https://h/x"),
        ("a//", "https://h/d/a//"),
        ("..", "https://h/"),
        ("", "https://h/d/e?q=1"),
        ("?p=//x/../y", "https://h/d/e?p=//x/../y"),
        ("x?", "https://h/d/x?"),
        ("//other/a//b", "https://other/a//b"),
        ("https://other/a//b", "https://other/a//b"),
        ("//other/a/../b//c", "https://other/b//c"),
        ("https://other", "https://other"),
        ("https:///cdn.example/file", "https://cdn.example/file"),
        ("https:x", "https://h/d/x"),
        ("2026-01-01T12:00:00Z.parquet", "https://h/d/2026-01-01T12:00:00Z.parquet"),
        ("x y", "https://h/d/x%20y"),
    ],
)
def test_a_redirect_keeps_every_segment_of_its_location(location: str, target: str) -> None:
    assert redirect_url("https://h/d/e?q=1", location) == target


_SEGMENTS = st.lists(st.sampled_from(["", "", "a", "b.c", "%2F", "..x"]), min_size=1, max_size=6)


@given(segments=_SEGMENTS, rooted=st.booleans(), climb=st.integers(0, 3))
def test_a_relative_redirect_differs_from_its_location_by_dots_alone(
    segments: list[str], *, rooted: bool, climb: int
) -> None:
    """A climb drops one directory each time, and nothing else of the path changes."""
    path = "/".join(["x", *segments])
    base = ["d", "e"][: max(0, 2 - climb)]
    location = ("/" if rooted else "../" * climb) + path
    expected = "/".join([] if rooted else base)
    assert (
        redirect_url("https://h/d/e/f", location)
        == f"https://h/{expected}{'/' if expected else ''}{path}"
    )


@given(
    port=st.integers(1, 65535),
    zeros=st.integers(0, 3),
    host=st.sampled_from(["h.org", "H.ORG", "[::1]", "u:1@h.org"]),
)
def test_one_port_has_one_authority(port: int, zeros: int, host: str) -> None:
    spelled = f"https://{host}:{'0' * zeros}{port}/x"
    plain = host.lower()
    bare = plain.rpartition("@")[2]  # a host has no user
    assert href_host(spelled) == (bare if port == 443 else f"{bare}:{port}")


@pytest.mark.parametrize("host", ["h.org", "[::1]", "u:1@h.org"])
def test_an_empty_port_is_the_default_port(host: str) -> None:
    assert href_host(f"https://{host}:/x") == host.rpartition("@")[2]


@pytest.mark.parametrize("authority", ["h:99999", "h:port"])
def test_an_invalid_port_stays_as_written(authority: str) -> None:
    assert href_host(f"https://{authority}/x") == authority


@pytest.mark.parametrize(
    ("location", "target"),
    [("", "a//../b?"), ("#x", "a//../b?#x"), ("?y", "a//../b?y")],
)
def test_a_reference_without_a_path_keeps_the_base_path(location: str, target: str) -> None:
    assert redirect_url("https://h.example/a//../b?", location) == f"https://h.example/{target}"


@pytest.mark.parametrize("claimed", ["https://h.example:99999/c/", "https://h.example:x/c/"])
def test_a_self_link_with_a_bad_port_gives_no_base(claimed: str) -> None:
    assert resolve_live_base(None, None, claimed) == (None, False)


@pytest.mark.parametrize(
    ("location", "target"),
    [
        ("%2e%2E/x", "https://h.example/x"),
        (".%2e/x%2ey", "https://h.example/x%2ey"),
        ("%2e", "https://h.example/d/"),
        ("\\\\cdn.example\\file?a\\b", "https://cdn.example/file?a\\b"),
    ],
)
def test_a_redirect_is_read_as_a_browser_reads_it(location: str, target: str) -> None:
    assert redirect_url("https://h.example/d/e", location) == target


def test_a_crawled_base_with_a_space_is_a_base() -> None:
    crawled = "https://pub.example/my catalog/"  # the transport encodes the space
    assert resolve_live_base(None, crawled, None) == (crawled, True)


@pytest.mark.parametrize("host", ["bad host", "a<b", "", ":443", "h:port"])
def test_a_publish_base_needs_a_host_that_a_url_can_name(host: str) -> None:
    with pytest.raises(ValueError, match="live base_url must be an https URL"):
        normalize_live_base(f"https://{host}/c/")


def test_an_escaped_slash_does_not_change_how_a_path_compares() -> None:
    """Such a path stays encoded, and a raw character in it is its own escape."""
    raw, escaped = (f"https://pub.example/{name}%2Fv/x" for name in ("東", "%E6%9D%B1"))
    assert object_location(raw) == object_location(escaped)


@pytest.mark.parametrize(
    ("raw", "escaped"),
    [
        ("https://h/x?v=\u6771", "https://h/x?v=%E6%9D%B1"),
        ("https://h/my catalog%2Fv/x", "https://h/my%20catalog%2Fv/x"),
    ],
)
def test_a_location_is_compared_as_the_request_sends_it(raw: str, escaped: str) -> None:
    assert object_location(raw) == object_location(escaped) is not None


def test_a_url_that_no_request_can_hold_has_no_location() -> None:
    assert object_location("https://h/\ud800.json?v=1") is None


def test_a_fragment_that_no_url_can_hold_does_not_hide_the_file() -> None:
    assert object_location("https://h/x#\ud800") == object_location("https://h/x")


def test_a_publish_base_needs_a_path_that_a_url_can_hold() -> None:
    with pytest.raises(ValueError, match="live base_url must be"):
        normalize_live_base("https://h/\ud800/")


@pytest.mark.parametrize(
    ("host", "ascii_host"),
    [
        ("münchen.example", "xn--mnchen-3ya.example"),
        ("MÜNCHEN.Example:443", "xn--mnchen-3ya.example"),
        ("mu\u0308nchen.example", "xn--mnchen-3ya.example"),
        ("www.straße.example:8443", "www.xn--strae-oqa.example:8443"),
        ("\uff48.example", "h.example"),
        ("münchen\u3002example", "xn--mnchen-3ya.example"),
        ("\uff3b.example", "\uff3b.example"),
        ("\u039f\u0394\u039f\u03a3-1.example", "xn---1-k9b7bby.example"),
        (".".join(["u\u0308" * 45] * 3), ".".join(["xn--tda" + "a" * 44] * 3)),
        ("XN--MNCHEN-3YA.example", "xn--mnchen-3ya.example"),
        ("[::1]:8443", "[::1]:8443"),
    ],
)
def test_both_spellings_of_an_international_host_are_one_host(host: str, ascii_host: str) -> None:
    url = f"https://{host}/a"
    assert href_host(url) == ascii_host
    assert object_location(url) == object_location(f"https://{ascii_host}/a")
    assert live_host_href("", url, f"https://{ascii_host}/") == url
    assert href_host(split_catalog_url(url)[0]) == ascii_host


@given(st.text(max_size=80))
def test_any_host_gets_one_stable_spelling(host: str) -> None:
    once = href_host(f"https://{host}/")
    assert href_host(f"https://{once}/") == once
