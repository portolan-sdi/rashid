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
from tests.conftest import CatalogBuilder, findings_for, mutate_json, thumbnail_asset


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
