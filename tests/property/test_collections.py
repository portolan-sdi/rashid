"""``--collection`` limits the data and live passes, and no other finding."""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from hypothesis import example, given, settings
from hypothesis import strategies as st

from rashid_core import NotChecked, ValidationOptions, validate
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.cli import main
from rashid_core.data.reader import FilesystemHttpReader, Locator
from rashid_core.ids import LIV_UNAVAILABLE
from rashid_core.live import ProbeResponse
from rashid_core.model import Finding
from tests.conftest import CatalogBuilder, add_catalog_beside_collection, mutate_json
from tests.property.data_live import BASE_URL, Spec, TreeProber, live_options, write_catalog
from tests.unit.test_remote import DirFetcher

_IDS = ("raster-a", "vector-b", "vector-c", "zarr-d")


@cache
def _faulty() -> Path:
    """Four collections, each with a wrong title and a wrong size on one asset."""
    root = Path(tempfile.mkdtemp(prefix="rashid-collections-"))
    specs = [Spec("raster", "a"), Spec("vector", "b"), Spec("vector", "c", items=2)]
    specs.append(Spec("zarr", "d", items=0))
    write_catalog(root, specs)
    for directory in _IDS:
        mutate_json(root / directory / "collection.json", partial(_add_hosted, directory))
        for document in (root / directory).rglob("*.json"):
            if "assets" in json.loads(document.read_text(encoding="utf-8")):
                mutate_json(document, _break)
    return root


def _add_hosted(name: str, data: dict[str, Any]) -> None:
    """A file that no probe reaches, a PMTiles link, and a page on another host."""
    data["assets"]["bucket"] = {"href": f"s3://bucket/{name}.csv", "roles": ["data"]}
    data["links"].append({"rel": "pmtiles", "href": f"./{name}.pmtiles"})
    data["links"].append({"rel": "via", "href": f"https://pages.example.org/{name}"})


def _break(data: dict[str, Any]) -> None:
    data["description"] = ""
    for asset in data["assets"].values():
        asset["file:size"] = 7


class _Reader(FilesystemHttpReader):
    """Records the object of each read."""

    read: set[str]

    def locate(self, node: Node, href: str) -> Locator | None:
        self.read.add(node.path.parts[0])
        return super().locate(node, href)

    def stream(self, node: Node, href: str) -> Iterator[bytes] | None:
        self.read.add(node.path.parts[0])
        return super().stream(node, href)


class _Prober(TreeProber):
    """Records the URL of each request."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.urls: set[str] = set()

    def get_range(self, url: str) -> ProbeResponse:
        self.urls.add(url)
        return super().get_range(url)

    def head(self, url: str) -> ProbeResponse:
        self.urls.add(url)
        return super().head(url)

    def request(self, method: str, url: str, headers: dict[str, str]) -> ProbeResponse:
        self.urls.add(url)
        return super().request(method, url, headers)

    request_external = request

    def preflight(self, url: str) -> ProbeResponse:
        self.urls.add(url)
        return super().preflight(url)


def _of_passes(findings: list[Finding], *, files: bool) -> list[Finding]:
    return [f for f in findings if f.rule_id.startswith(("PTL-DAT", "PTL-LIV")) is files]


@settings(max_examples=12)
@given(chosen=st.sets(st.sampled_from(_IDS), min_size=1), data=st.booleans(), live=st.booleans())
@example(chosen={"vector-c"}, data=True, live=True)
@example(chosen=set(_IDS), data=True, live=False)
def test_only_the_named_collections_are_read_and_probed(
    chosen: set[str], data: bool, live: bool
) -> None:
    if not data and not live:
        data = True
    root = _faulty()
    prober = _Prober(root)
    read: set[str] = set()

    def factory(graph: CatalogGraph) -> _Reader:
        reader = _Reader(graph)
        reader.read = read
        return reader

    everything = replace(
        live_options(prober, data=data), live=live, rules=None, data_reader_factory=factory
    )
    full = validate(root, options=everything)
    read.clear()
    prober.urls.clear()
    part = validate(root, options=replace(everything, collections=sorted(chosen)))
    assert _of_passes(part.findings, files=False) == _of_passes(full.findings, files=False)
    assert read == (chosen if data else set())
    named = {name for name in _IDS if any(name in url for url in prober.urls)}
    assert named == (chosen if live else set())
    if part.live is not None:
        held = [
            node.data["assets"]
            for node in CatalogGraph.load(root).iter("collection", "item")
            if node.path.parts[0] in chosen
        ]
        assert part.live.declared == sum(map(len, held))
        (note,) = [
            f.message
            for f in part.findings
            if f.rule_id == LIV_UNAVAILABLE and "link(s) not probed" in f.message
        ]
        assert {name for name in _IDS if name in note} == chosen
    if data:
        sizes = {f.path for f in full.findings if f.rule_id == "PTL-DAT-002"}
        found = {f.path for f in part.findings if f.rule_id == "PTL-DAT-002"}
        assert found == {path for path in sizes if path.split("/")[0] in chosen}
    left_out = [entry for entry in part.not_checked if entry.reason == "collection"]
    rest = NotChecked("collections", len(_IDS) - len(chosen), "collection", total=len(_IDS))
    expected = (rest, NotChecked("catalogs", int(live), "collection"))
    assert left_out == [entry for entry in expected if entry.count]


def _catalog(root: Path) -> Path:
    builder = CatalogBuilder(root)
    for name in ("roads", "parks", "trees"):
        builder.collection(name, assets={"data": {"href": "https://data.example.net/a.csv"}})
    return builder.write()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--collection", "road"], "no collection with the id 'road'; it has 3, such as 'roads'"),
        (["--collection", "roads", "--collection", "x"], "with the id 'x'; it has 3, such as"),
        (["--collection", "roads", "--no-data"], "--no-data without --live runs neither"),
    ],
)
def test_a_choice_that_checks_nothing_is_a_usage_error(
    tmp_path: Path, arguments: list[str], message: str
) -> None:
    result = CliRunner().invoke(main, ["check", str(_catalog(tmp_path / "c")), *arguments])
    assert result.exit_code == 2
    assert message in " ".join(result.output.split())


def test_the_api_refuses_the_same_choices(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "c")
    with pytest.raises(ValueError, match="no collection with the id 'road'"):
        validate(root, options=ValidationOptions(collections=["road"]))
    with pytest.raises(ValueError, match="neither of them is on"):
        validate(root, options=ValidationOptions(collections=["roads"], data=False))


@pytest.mark.parametrize(
    ("text", "rule"), [("{", "PTL-GEN-001"), ('{"type": "Dataset", "id": "roads"}', None)]
)
def test_a_collection_that_was_not_read_keeps_the_report(
    tmp_path: Path, text: str, rule: str | None
) -> None:
    """The report says why, which an unknown id would hide."""
    root = _catalog(tmp_path / "c")
    (root / "roads" / "collection.json").write_text(text, encoding="utf-8")
    options = ["--collection", "roads", "--offline", "--json"]
    result = CliRunner().invoke(main, ["check", str(root), *options])
    assert result.exit_code == 1
    found = [f for f in json.loads(result.output)["findings"] if f["severity"] == "error"]
    assert any("roads/collection.json" in str(f) for f in found)
    assert rule is None or rule in {f["rule_id"] for f in found}


def test_a_document_that_a_crawl_cannot_read_keeps_the_report(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "c")
    fetcher = DirFetcher(root, base=BASE_URL, broken={"roads/collection.json"})
    options = ValidationOptions(
        fetcher=fetcher, live=False, data_validator=lambda *_: [], collections=["roads"]
    )
    report = validate(BASE_URL, options=options)
    assert any("could not be read" in f.message for f in report.findings)
    assert report.not_checked[0] == NotChecked("collections", 2, "collection", total=2)


def test_a_guide_that_a_crawl_cannot_read_hides_no_unknown_id(tmp_path: Path) -> None:
    root = _catalog(tmp_path / "c")
    fetcher = DirFetcher(root, base=BASE_URL, broken={"roads/README.md"})
    options = ValidationOptions(fetcher=fetcher, live=False, collections=["raods"])
    with pytest.raises(ValueError, match="no collection with the id 'raods'"):
        validate(BASE_URL, options=options)


def test_an_id_that_no_readable_collection_has_is_listed(tmp_path: Path) -> None:
    """The file that is not read need not be the one that the caller means."""
    root = write_catalog(tmp_path / "c", [Spec("vector", "a"), Spec("vector", "b")])
    (root / "vector-b" / "collection.json").write_text("{", encoding="utf-8")
    arguments = ["check", str(root), "--collection", "vector-a", "--collection", "vectr-a"]
    output = CliRunner().invoke(main, arguments).output
    line = "Not checked: the collection with 1 id (vectr-a), because no file that rashid could read has it."
    assert line in output


def test_an_id_names_its_collection_in_each_language_tree(tmp_path: Path) -> None:
    """The trees share their ids, and each has the file of its own asset."""
    root = _catalog(tmp_path / "c")
    shutil.copytree(root / "roads", root / "es" / "roads")
    options = ValidationOptions(collections=["roads"], data_validator=lambda *_: [])
    report = validate(root, options=options)
    assert report.not_checked == [NotChecked("collections", 2, "collection", total=4)]


@pytest.mark.parametrize(
    ("arguments", "lines"),
    [
        (
            ["--data-scope", "local"],
            [
                "the files of 2 of 3 collections, because --collection names 1.",
                "1 remote asset, because --data-scope local reads only local files.",
            ],
        ),
    ],
)
def test_the_text_report_says_what_was_left_out(
    tmp_path: Path, arguments: list[str], lines: list[str]
) -> None:
    root = _catalog(tmp_path / "c")
    result = CliRunner().invoke(main, ["check", str(root), "--collection", "roads", *arguments])
    for line in lines:
        assert f"Not checked: {line}" in result.output


@pytest.mark.parametrize(
    ("data", "words"), [(False, "the hosting"), (True, "the files and the hosting")]
)
def test_the_text_report_says_which_checks_left_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data: bool, words: str
) -> None:
    root = write_catalog(tmp_path / "c", [Spec("vector", "a"), Spec("vector", "b")])
    report = validate(
        root,
        options=replace(live_options(TreeProber(root), data=data), collections=["vector-a"]),
    )
    monkeypatch.setattr("rashid_core.cli.validate", lambda *_args, **_kwargs: report)
    flags = ["--live"] if data else ["--live", "--no-data"]
    result = CliRunner().invoke(main, ["check", str(root), "--collection", "vector-a", *flags])
    links = " and the hosted links of 1 catalog"
    assert f"{words} of 1 of 2 collections{links}, because --collection names 1." in result.output


def test_a_crawl_asks_only_for_the_guide_links_of_the_named_collections(tmp_path: Path) -> None:
    root = write_catalog(tmp_path / "c", [Spec("vector", "a"), Spec("vector", "b")])
    add_catalog_beside_collection(root, root / "vector-b")  # both have the same guide
    for guide in (root / "README.md", *root.glob("*/README.md")):
        with guide.open("a", encoding="utf-8") as text:
            text.write("\n[gone](./gone.md)\n")
    options = replace(
        live_options(TreeProber(root)),
        live_base_url=None,
        rules=None,
        fetcher=DirFetcher(root, base=BASE_URL),
    )
    report = validate(BASE_URL, options=options)
    found = {f.path for f in report.findings if f.rule_id == "PTL-FIL-006"}
    assert found == {"catalog.json", "vector-a/collection.json", "vector-b/catalog.json"}
    for name in ("vector-a", "vector-b"):
        report = validate(BASE_URL, options=replace(options, collections=[name]))
        found = {f.path for f in report.findings if f.rule_id == "PTL-FIL-006"}
        assert found == {f"{name}/collection.json"}


def test_a_guide_link_that_only_another_object_declares_is_asked_for(tmp_path: Path) -> None:
    """The link check of the root does not run then, and a directory can answer 404."""
    root = write_catalog(tmp_path / "c", [Spec("vector", "a"), Spec("vector", "b")])
    links = [
        {"rel": "license", "href": f"./{name}"}
        for name in ("LICENSE", "LICENSE.md", "census-v1.0/a.csv")
    ]
    mutate_json(root / "catalog.json", lambda data: data["links"].extend(links))

    def declare(data: dict[str, Any]) -> None:
        data["partition:glob"] = "./parts/year=*/*.parquet"
        store = {"type": "application/vnd.zarr; version=3", "roles": ["data"]}
        data["assets"].update(
            {
                "a": {"href": "./cube", **store},
                "b": {
                    "href": "s3://bucket/b.zarr",
                    "alternate": {"web": {"href": f"{BASE_URL}vector-b/b.zarr"}},
                    **store,
                },
            }
        )

    mutate_json(root / "vector-b" / "collection.json", declare)
    with (root / "vector-a" / "README.md").open("a", encoding="utf-8") as text:
        text.write("\n[terms](../LICENSE.md) [all](../LICENSE) [b](../vector-b)\n")
        text.write(
            "[dotted](../census-v1.0) [store](../vector-b/b.zarr) [cube](../vector-b/cube) [parts](../vector-b/parts)\n"
        )
    options = replace(
        live_options(TreeProber(root)),
        live_base_url=None,
        rules=None,
        fetcher=DirFetcher(root, base=BASE_URL),
        collections=["vector-a"],
    )
    report = validate(BASE_URL, options=options)
    (finding,) = [f for f in report.findings if f.rule_id == "PTL-FIL-006"]
    assert finding.data is not None
    assert [link["href"] for link in finding.data["links"]] == ["../LICENSE.md", "../LICENSE"]
