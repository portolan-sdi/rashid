"""Unit tests for rashid_core._json: each case parses exactly as ``json.loads`` does.

A parse failure keeps the stdlib's message, which ``CatalogGraph.load`` quotes in its finding.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

from rashid_core import ValidationOptions, _json, validate
from rashid_core.catalog import CatalogGraph
from rashid_core.model import Finding, Severity
from rashid_core.rules.catalogs import SubcatalogFanoutRule
from rashid_core.rules.links import ChildLinkCompletenessRule
from tests.conftest import (
    CatalogBuilder,
    add_catalog_beside_collection,
    default_asset,
    findings_for,
    mirror_providers,
    mutate_json,
    rule_ids,
    thumbnail_asset,
    write_language_trees,
)


@pytest.mark.parametrize(
    "raw",
    [
        b'{"a": NaN}',
        b'{"a": Infinity}',
        b'{"a": -Infinity}',
        b'{"a": "\\ud800"}',
    ],
    ids=["nan", "infinity", "negative-infinity", "lone-surrogate"],
)
def test_nonstandard_values_parse_as_the_stdlib_parses_them(raw: bytes) -> None:
    expected = json.loads(raw)
    actual = _json.loads(raw)
    if isinstance(expected, dict) and isinstance(expected["a"], float):
        assert math.isnan(actual["a"]) == math.isnan(expected["a"])
        if not math.isnan(expected["a"]):
            assert actual == expected
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "raw",
    [
        b'\xef\xbb\xbf{"a": 1}',
        '{"a": 1}'.encode("utf-16"),
        '{"a": 1}'.encode("utf-16-le"),
        '{"a": 1}'.encode("utf-32"),
    ],
    ids=["utf8-bom", "utf16-bom", "utf16-no-bom", "utf32"],
)
def test_bytes_in_another_json_encoding_parse_as_the_stdlib_parses_them(raw: bytes) -> None:
    assert _json.loads(raw) == json.loads(raw) == {"a": 1}


@pytest.mark.parametrize(
    "raw",
    [b"", b'{"a": 1},', b'{"a": }', b"\xef\xbb\xbf{"],
    ids=["empty", "extra-data", "missing-value", "utf8-bom-truncated"],
)
@pytest.mark.parametrize("as_text", [False, True], ids=["bytes", "str"])
def test_invalid_json_fails_with_the_stdlib_message(raw: bytes, as_text: bool) -> None:
    document = raw.decode("utf-8") if as_text else raw
    with pytest.raises(json.JSONDecodeError) as expected:
        json.loads(document)
    with pytest.raises(ValueError, match=re.escape(str(expected.value))) as actual:
        _json.loads(document)
    assert str(actual.value) == str(expected.value)


def test_a_str_with_a_byte_order_mark_still_fails() -> None:
    """``CatalogGraph.load`` passes a ``str`` so that a BOM stays a parse error."""
    with pytest.raises(ValueError, match="BOM"):
        _json.loads("\ufeff{}")


def test_bytes_that_are_not_utf8_fail_as_a_decode_error() -> None:
    with pytest.raises(UnicodeDecodeError, match="'utf-8' codec"):
        _json.loads(b'{"a": "\xff"}')


def test_str_input_is_accepted() -> None:
    assert _json.loads('{"a": [1, 2.5, null, true]}') == {"a": [1, 2.5, None, True]}


def test_an_integer_beyond_64_bits_stays_an_exact_integer() -> None:
    value = _json.loads(b'{"a": 18446744073709551617}')["a"]
    assert isinstance(value, int)
    assert value == 2**64 + 1


@pytest.mark.parametrize(
    "raw",
    [b"", b'{"type": "Catalog",}', b"\xef\xbb\xbf{}", b'{"a": "\xff"}'],
    ids=["empty", "trailing-comma", "utf8-bom", "not-utf8"],
)
def test_a_catalog_that_fails_to_parse_keeps_its_parse_error(tmp_path: Path, raw: bytes) -> None:
    (tmp_path / "catalog.json").write_bytes(raw)
    try:
        json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        expected = str(exc)
    else:
        pytest.fail("the fixture bytes must not parse")

    graph = CatalogGraph.load(tmp_path)

    (node,) = graph.nodes.values()
    assert node.parse_error == expected


@pytest.mark.parametrize("beside", [False, True])
def test_an_item_with_nan_belongs_to_its_collection(catalog: CatalogBuilder, beside: bool) -> None:
    catalog.collection("roads")
    root = catalog.write()
    if beside:
        text = '{"type": "Catalog", "id": "r", "links": []}'
        (root / "roads" / "catalog.json").write_text(text, encoding="utf-8")
    text = '{"type": "Feature", "stac_version": "1.1.0", "x": NaN}'
    (root / "roads" / "seg.json").write_text(text, encoding="utf-8")
    graph = CatalogGraph.load(root)
    parent = graph.parent_of(graph.nodes[PurePosixPath("roads/seg.json")])
    assert parent is not None
    assert parent.path == PurePosixPath("roads/collection.json")


def test_an_item_with_nan_still_counts_as_an_item(catalog: CatalogBuilder) -> None:
    """A collection of two items is no single-file collection when one item is unparseable."""
    roads = catalog.collection("roads", assets={"thumbnail": thumbnail_asset()})
    for name in ("seg1", "seg2"):
        roads.item(name)
    root = catalog.write()
    item = root / "roads" / "seg1" / "seg1.json"
    mutate_json(item, lambda data: data.__setitem__("x", float("nan")))
    rules = {f.rule_id for f in validate(root, options=ValidationOptions(data=False)).findings}
    assert "PTL-GEN-001" in rules
    assert "PTL-COL-001" not in rules


def test_a_deep_value_becomes_json() -> None:
    value: object = math.inf
    for _ in range(700):
        value = [value]
    finding = Finding("PTL-GEN-000", Severity.ERROR, "deep", ".", actual=value)
    assert '"inf"' in json.dumps(finding.to_dict(), allow_nan=False)


def test_a_value_with_too_many_levels_is_reported_as_text() -> None:
    deep: list[Any] = []
    for _ in range(200_000):
        deep = [deep]
    text = "a value with too many levels to show"
    finding = Finding("X", Severity.ERROR, "m", "p", actual=deep, data={"deep": deep, "count": 1})
    report = json.loads(json.dumps(finding.to_dict()))
    assert (report["actual"], report["data"]) == (text, {"deep": text, "count": 1})


@pytest.mark.parametrize(
    "text",
    ["{", "[" * 5_000_000, "null", "[]", '{"type": "Feature", "x": NaN}'],
    ids=["syntax", "deep", "null", "array", "constant"],
)
def test_an_item_that_does_not_parse_still_counts_as_an_item(
    catalog: CatalogBuilder, text: str
) -> None:
    roads = catalog.collection("roads", assets={})
    for name in ("seg1", "seg2"):
        roads.item(name)
    root = catalog.write()
    (root / "roads" / "seg1" / "seg1.json").write_text(text, encoding="utf-8")
    (root / "roads" / "other.json").write_text(text, encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert [f.path for f in findings_for(report, "PTL-GEN-001")] == ["roads/seg1/seg1.json"]
    assert findings_for(report, "PTL-COL-001") == []
    graph = CatalogGraph.load(root)
    parent = graph.parent_of(graph.nodes[PurePosixPath("roads/seg1/seg1.json")])
    assert parent is not None
    assert parent.path == PurePosixPath("roads/collection.json")


@pytest.mark.parametrize("value", [None, [], "text"])
def test_an_item_that_is_no_object_is_kept_in_memory_too(tmp_path: Path, value: object) -> None:
    link = {"rel": "item", "href": "./seg.json"}
    documents: dict[str, object] = {
        "catalog.json": {"type": "Catalog", "links": []},
        "roads/collection.json": {"type": "Collection", "links": [link]},
        "roads/seg.json": value,
        "roads/other.json": value,
    }
    for name, data in documents.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    built = CatalogGraph.from_documents(tmp_path, documents)
    assert built.nodes == CatalogGraph.load(tmp_path).nodes
    assert PurePosixPath("roads/seg.json") in built.nodes
    assert PurePosixPath("roads/other.json") not in built.nodes


def test_a_malformed_item_named_catalog_json_belongs_to_its_collection(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    (root / "roads" / "catalog.json").write_text("{", encoding="utf-8")
    link = {"rel": "item", "href": "./catalog.json", "type": "application/geo+json"}
    mutate_json(root / "roads" / "collection.json", lambda data: data["links"].append(link))
    graph = CatalogGraph.load(root)
    parent = graph.parent_of(graph.nodes[PurePosixPath("roads/catalog.json")])
    assert parent is graph.nodes[PurePosixPath("roads/collection.json")]


def test_a_file_that_cannot_be_read_is_reported(
    catalog: CatalogBuilder, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    whole = Path.read_text

    def refuse(path: Path, *args: Any, **kwargs: Any) -> str:
        if path.name == "collection.json":
            raise PermissionError(13, "Permission denied", str(path))
        return whole(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refuse)
    [finding] = findings_for(validate(root, options=ValidationOptions(data=False)), "PTL-GEN-001")
    assert finding.message == "rashid cannot read the file: Permission denied"
    report = validate(root, options=ValidationOptions(data=False))
    [link] = [f for f in findings_for(report, "PTL-LNK-006") if f.path == "catalog.json"]
    assert link.message.endswith("resolves to an unreadable file")
    assert link.fix_hint == "let rashid read roads/collection.json"


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_a_catalog_with_a_constant_that_is_not_json_is_unparseable(
    tmp_path: Path, constant: str
) -> None:
    head = '{"type": "Catalog", "id": "c", "description": "d", "links": [], "x": '
    text = head + constant + "}"
    (tmp_path / "catalog.json").write_text(text, encoding="utf-8")

    graph = CatalogGraph.load(tmp_path)

    (node,) = graph.nodes.values()
    assert node.parse_error == f"{constant} is not valid JSON"


@pytest.mark.parametrize("linked", [True, False])
def test_an_unparseable_item_named_collection_json_contains_nothing(
    tmp_path: Path, linked: bool
) -> None:
    names = ["./first/second/second.json", *(["./first/collection.json"] if linked else [])]
    links = [{"rel": "item", "href": href} for href in names]
    documents = {
        "catalog.json": {"type": "Catalog"},
        "roads/collection.json": {"type": "Collection", "links": links},
        "roads/first/collection.json": {
            "type": "Feature",
            "stac_version": "1.1.0",
            "x": float("nan"),
        },
        "roads/first/second/second.json": {"type": "Feature", "stac_version": "1.1.0"},
    }
    for name, document in documents.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    graph = CatalogGraph.load(tmp_path)
    assert graph.nodes[PurePosixPath("roads/first/collection.json")].parse_error is not None
    roads = graph.nodes[PurePosixPath("roads/collection.json")]
    assert graph.parent_of(graph.nodes[PurePosixPath("roads/first/second/second.json")]) is roads
    assert not graph.is_incomplete(roads, containers=True)


@pytest.mark.parametrize("text", ["{", '{"type": "Catalog", "x": NaN}'], ids=["syntax", "nan"])
def test_an_unparseable_catalog_is_no_ungrouped_child(catalog: CatalogBuilder, text: str) -> None:
    for index in range(19):
        catalog.collection(f"roads-{index}")
    catalog.subcatalog("sub")
    root = catalog.write()
    (root / "sub" / "catalog.json").write_text(text, encoding="utf-8")
    assert findings_for(validate(root), "PTL-GEN-001")
    assert findings_for(validate(root), "PTL-CAT-001") == []


def test_an_unparseable_translation_makes_no_duplicate_id(catalog: CatalogBuilder) -> None:
    root = write_language_trees(catalog)
    (root / "ro" / "catalog.json").write_text("{", encoding="utf-8")
    assert findings_for(validate(root), "PTL-COL-003") == []


def test_an_item_below_an_unparseable_collection_needs_no_geoparquet(
    catalog: CatalogBuilder,
) -> None:
    catalog.collection("roads").item("seg1", assets={"tiles": _TILES})
    root = catalog.write()
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    assert findings_for(validate(root), "PTL-AST-009") == []


_TILES = {"href": "./x.pmtiles", "type": "application/vnd.pmtiles", "roles": ["visual"]}


def test_an_unparseable_file_excuses_no_tiles_that_it_cannot_explain(
    catalog: CatalogBuilder,
) -> None:
    """An item contains nothing, and a collection contains nothing of another language."""
    root = write_language_trees(catalog)
    (root / "collection.json").write_text("{", encoding="utf-8")
    item = {"type": "Feature", "stac_version": "1.1.0", "assets": {"tiles": _TILES}}
    (root / "ro" / "tiles.json").write_text(json.dumps(item), encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert [f.path for f in findings_for(report, "PTL-AST-009")] == ["ro/tiles.json"]


def test_an_unparseable_item_excuses_no_tiles(catalog: CatalogBuilder) -> None:
    root = catalog.write()
    links = [
        {"rel": "item", "href": href, "type": "application/geo+json"}
        for href in ("./a/collection.json", "./a/tiles.json")
    ]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))
    (root / "a").mkdir()
    (root / "a" / "collection.json").write_text("{", encoding="utf-8")
    item = {"type": "Feature", "stac_version": "1.1.0", "assets": {"tiles": _TILES}}
    (root / "a" / "tiles.json").write_text(json.dumps(item), encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert [f.path for f in findings_for(report, "PTL-AST-009")] == ["a/tiles.json"]


def test_an_unparseable_collection_excuses_no_link_to_another_language(
    catalog: CatalogBuilder,
) -> None:
    root = write_language_trees(catalog)
    (root / "ro" / "roads" / "collection.json").write_text("{", encoding="utf-8")
    source = {"type": "Collection", "id": "all", "links": []}
    (root / "collection.json").write_text(json.dumps(source), encoding="utf-8")
    link = {"rel": "collection", "href": "../../collection.json", "type": "application/json"}
    item = {"type": "Feature", "stac_version": "1.1.0", "links": [link]}
    (root / "ro" / "roads" / "seg.json").write_text(json.dumps(item), encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    found = [f.message for f in findings_for(report, "PTL-LNK-006") if f.path.endswith("seg.json")]
    assert len(found) == 1
    assert "must point to the item's enclosing collection" in found[0]


@pytest.mark.parametrize("own", [True, False])
def test_an_unparseable_translation_root_says_nothing_about_the_source(
    catalog: CatalogBuilder, own: bool
) -> None:
    root = write_language_trees(catalog)
    synced = {"providers": mirror_providers(), "updated": "2026-07-01T00:00:00Z"}
    for name in ("roads", "ro/roads"):
        mutate_json(root / name / "collection.json", lambda data: data.update(synced))
    if not own:
        (root / "roads" / "collection.json").unlink()
    (root / "ro" / "catalog.json").write_text("{", encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    found = [f.path for f in findings_for(report, "PTL-PRO-003")]
    assert found == (["catalog.json"] if own else [])


def test_an_unparseable_collection_beside_a_catalog_keeps_its_items(
    catalog: CatalogBuilder,
) -> None:
    roads = catalog.collection("roads")
    for name in ["a", *(f"seg{index}" for index in range(20))]:
        roads.item(name)
    root = catalog.write()
    add_catalog_beside_collection(root, root / "roads")
    (root / "roads" / "collection.json").write_text("{", encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert not {"PTL-LNK-002", "PTL-CAT-001"} & rule_ids(report)


@pytest.mark.parametrize("bad", ["roads/2024/b/b.json", "roads/2024/a/a.json"])
def test_an_item_that_does_not_parse_keeps_its_organizer_in_the_collection(
    catalog: CatalogBuilder, bad: str
) -> None:
    catalog.collection("roads")
    root = catalog.write()
    year = {"type": "Catalog", "links": []}
    items = ("a", "b") if "b/b" in bad else ("a",)
    links = [{"rel": "item", "href": f"./{name}/{name}.json"} for name in items]
    (root / "roads" / "2024").mkdir()
    (root / "roads" / "2024" / "catalog.json").write_text(
        json.dumps({**year, "links": links}), encoding="utf-8"
    )
    item = {"type": "Feature", "stac_version": "1.1.0", "id": "a", "links": []}
    for name in items:
        (root / "roads" / "2024" / name).mkdir()
        path = root / "roads" / "2024" / name / f"{name}.json"
        path.write_text(json.dumps(item), encoding="utf-8")
    (root / bad).write_text("{", encoding="utf-8")
    add_catalog_beside_collection(root, root / "roads")
    link = {"rel": "child", "href": "./2024/catalog.json", "type": "application/json"}
    mutate_json(root / "roads" / "catalog.json", lambda data: data["links"].append(link))
    graph = CatalogGraph.load(root)
    organizer = graph.nodes[PurePosixPath("roads/2024/catalog.json")]
    assert graph.parent_of(organizer) is graph.nodes[PurePosixPath("roads/collection.json")]


def test_an_unparseable_catalog_keeps_the_collections_it_can_link(tmp_path: Path) -> None:
    documents: dict[str, object] = {
        "catalog.json": {"type": "Catalog", "links": []},
        "collection.json": {"type": "Collection", "links": []},
        "sub/catalog.json": None,
        "sub/collection.json": {"type": "Collection", "links": []},
        **{f"sub/c{i}/collection.json": {"type": "Collection", "links": []} for i in range(20)},
    }
    graph = CatalogGraph.from_documents(tmp_path, documents)
    roads = graph.nodes[PurePosixPath("sub/collection.json")]
    for rule in (ChildLinkCompletenessRule(), SubcatalogFanoutRule()):
        assert list(rule.check(roads, graph)) == []


def test_a_catalog_with_a_collection_is_no_organizer(tmp_path: Path) -> None:
    link = {"rel": "child", "href": "./years/catalog.json"}
    item = {"rel": "item", "href": "./bad.json"}
    documents: dict[str, object] = {
        "catalog.json": {"type": "Catalog", "links": []},
        "roads/catalog.json": {"type": "Catalog", "links": []},
        "roads/collection.json": {"type": "Collection", "links": [link]},
        "roads/years/catalog.json": {"type": "Catalog", "links": [item]},
        "roads/years/bad.json": None,
        "roads/years/a/collection.json": {"type": "Collection", "links": []},
    }
    graph = CatalogGraph.from_documents(tmp_path, documents)
    years = graph.nodes[PurePosixPath("roads/years/catalog.json")]
    assert graph.parent_of(years) is graph.nodes[PurePosixPath("roads/catalog.json")]


def test_an_item_named_catalog_json_makes_no_translation(tmp_path: Path) -> None:
    alternate = {"rel": "alternate", "href": "./roads/a/catalog.json", "type": "application/json"}
    item = {"rel": "item", "href": "./a/catalog.json"}
    documents: dict[str, object] = {
        "catalog.json": {"type": "Catalog", "links": [alternate]},
        "roads/collection.json": {"type": "Collection", "links": [item]},
        "roads/a/catalog.json": None,
        "roads/a/b.json": {"type": "Feature", "stac_version": "1.1.0", "links": []},
    }
    graph = CatalogGraph.from_documents(tmp_path, documents)
    other = graph.nodes[PurePosixPath("roads/a/b.json")]
    assert (
        graph.enclosing_collection_of(other) is graph.nodes[PurePosixPath("roads/collection.json")]
    )


def test_a_collection_beside_a_lost_translation_root_is_not_in_the_source(tmp_path: Path) -> None:
    alternate = {"rel": "alternate", "href": "./ro/catalog.json", "type": "application/json"}
    documents: dict[str, object] = {
        "catalog.json": {"type": "Catalog", "links": [alternate]},
        "ro/catalog.json": None,
        "ro/collection.json": {"type": "Collection", "links": []},
        **{f"c{i}/collection.json": {"type": "Collection", "links": []} for i in range(19)},
    }
    graph = CatalogGraph.from_documents(tmp_path, documents)
    root = graph.nodes[PurePosixPath("catalog.json")]
    assert len(list(ChildLinkCompletenessRule().check(root, graph))) == 19
    assert list(SubcatalogFanoutRule().check(root, graph)) == []


def test_an_unparseable_collection_hides_no_child_collection(catalog: CatalogBuilder) -> None:
    for index in range(20):
        catalog.collection(f"roads-{index}")
    root = catalog.write()
    (root / "collection.json").write_text("{", encoding="utf-8")

    def drop_one(data: dict[str, Any]) -> None:
        data["links"].remove(next(link for link in data["links"] if link["rel"] == "child"))

    mutate_json(root / "catalog.json", drop_one)
    report = validate(root, options=ValidationOptions(data=False))
    assert {"PTL-LNK-002", "PTL-CAT-001"} <= rule_ids(report)


def test_an_item_of_a_lost_translation_is_not_in_the_source_collection(
    catalog: CatalogBuilder,
) -> None:
    root = write_language_trees(catalog)
    item = {"type": "Feature", "stac_version": "1.1.0", "id": "seg", "links": []}
    (root / "ro" / "seg.json").write_text(json.dumps(item), encoding="utf-8")
    (root / "collection.json").write_text('{"type": "Collection", "links": []}', encoding="utf-8")
    (root / "ro" / "catalog.json").write_text("{", encoding="utf-8")
    graph = CatalogGraph.load(root)
    seg = graph.nodes[PurePosixPath("ro/seg.json")]
    assert graph.enclosing_collection_of(seg) is None
    assert graph.items_of(graph.nodes[PurePosixPath("collection.json")]) == []


def test_an_item_that_does_not_parse_counts_as_a_child(catalog: CatalogBuilder) -> None:
    roads = catalog.collection("roads")
    for index in range(20):
        roads.item(f"seg{index}")
    root = catalog.write()
    text = '{"type": "Feature", "stac_version": "1.1.0", "x": NaN}'
    (root / "roads" / "seg3" / "seg3.json").write_text(text, encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert [f.actual for f in findings_for(report, "PTL-CAT-001")] == [20]


@pytest.mark.parametrize("name", ["catalog.json", "collection.json"])
def test_only_a_lost_collection_can_hold_the_data_of_an_orphan(
    catalog: CatalogBuilder, name: str
) -> None:
    tiles = {**default_asset(), "type": "application/vnd.pmtiles", "roles": ["visual"]}
    catalog.subcatalog("sub").collection("roads").item(
        "seg", assets={"data": default_asset(), "tiles": tiles}
    )
    root = catalog.write()
    (root / "sub" / "roads" / "collection.json").unlink()
    (root / "sub" / name).write_text("{", encoding="utf-8")
    report = validate(root, options=ValidationOptions(data=False))
    assert len(findings_for(report, "PTL-AST-009")) == (name == "catalog.json")


def test_an_unread_translation_leaves_the_source_complete(catalog: CatalogBuilder) -> None:
    graph = CatalogGraph.load(write_language_trees(catalog))
    graph.unread = frozenset({PurePosixPath("ro/roads/seg.json")})
    found = {str(node.path): graph.is_incomplete(node) for node in graph.iter("catalog")}
    assert found == {"catalog.json": False, "ro/catalog.json": True}
