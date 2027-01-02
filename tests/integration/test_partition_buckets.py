"""Bucket partition globs: anonymous listing, sampling, and refusals by policy.

End-to-end tests list a local HTTPS server as ``custom-s3`` storage, with real obstore requests.
"""

from __future__ import annotations

import threading
import time
from email.message import Message
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.error import HTTPError

import pytest

pytest.importorskip("pyarrow")

from hypothesis import given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, _store, _trace, validate
from rashid_core import data as data_pass
from rashid_core._href import bucket_glob
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data import _reads_remote
from rashid_core.data.checks import unchecked
from rashid_core.data.formats import partitions
from rashid_core.data.formats._files import glob_regex, listing_prefix
from rashid_core.data.formats.geoparquet import check_geoparquet
from rashid_core.data.reader import Locator
from rashid_core.ids import (
    DAT_GEOMETRY_TYPES,
    DAT_GEOPARQUET_VERSION,
    DAT_PARTITION_SCHEMA,
    DAT_STORAGE_SCHEME,
    DAT_UNAVAILABLE,
    DAT_VECTOR_COLUMNS,
)
from rashid_core.model import Severity
from tests._https import HttpsServer, Route
from tests.conftest import CatalogBuilder, mutate_json
from tests.integration import _data_assets as assets

# --- glob helpers ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "key", "matches"),
    [
        ("a/*/*.parquet", "a/x/y.parquet", True),
        ("a/*/*.parquet", "a/x/z/y.parquet", False),
        ("a/**/*.parquet", "a/y.parquet", True),
        ("a/**/*.parquet", "a/x/z/y.parquet", True),
        ("a/**", "a/x/z/y.parquet", True),
        ("a/p?.parquet", "a/p1.parquet", True),
        ("a/p?.parquet", "a/p/.parquet", False),
        ("a/[!x]*.parquet", "a/y.parquet", True),
        ("a/[!x]*.parquet", "a/x.parquet", False),
        ("a/b=[0-9].parquet", "a/b=3.parquet", True),
        ("a/b.parquet", "a/bXparquet", False),
        ("a/[x.parquet", "a/[x.parquet", True),
    ],
)
def test_glob_regex(pattern: str, key: str, *, matches: bool) -> None:
    assert bool(glob_regex(pattern).fullmatch(key)) is matches


@pytest.mark.parametrize(
    ("pattern", "prefix"),
    [
        ("andalusia/buildings/*/*.parquet", "andalusia/buildings"),
        ("*.parquet", ""),
        ("parts/b=[0-9]/x.parquet", "parts"),
        ("parts/one.parquet", "parts"),
    ],
)
def test_listing_prefix_stops_before_the_first_wildcard(pattern: str, prefix: str) -> None:
    assert listing_prefix(pattern) == prefix


@pytest.mark.parametrize(
    ("glob", "expected"),
    [
        ("s3://bkt/parts/*.parquet", ("s3", "bkt", "parts/*.parquet")),
        ("GS://bkt/*.parquet", ("gs", "bkt", "*.parquet")),
        ("az://container/a/**/*.parquet", ("az", "container", "a/**/*.parquet")),
        ("https://host/parts/*.parquet", None),
        ("parts/*.parquet", None),
        ("s3://bkt/", None),
        ("s3:///parts/*.parquet", None),
        # ? is a wildcard and # a key character, not a query or a fragment.
        ("s3://bkt/parts/part-?.parquet", ("s3", "bkt", "parts/part-?.parquet")),
        ("s3://bkt/parts/*.parquet?x=1", ("s3", "bkt", "parts/*.parquet?x=1")),
        ("s3://bkt/a#b/*.parquet", ("s3", "bkt", "a#b/*.parquet")),
        (" s3://bkt/*.parquet", ("s3", "bkt", "*.parquet")),
        ("s3://user@bkt/*.parquet", None),
        ("s3://?/*.parquet", None),
        ("s3://bkt:port/parts/*.parquet", None),
    ],
)
def test_bucket_glob(glob: str, expected: tuple[str, str, str] | None) -> None:
    assert bucket_glob(glob) == expected


def test_local_globs_match_recursively(tmp_path: Path) -> None:
    (tmp_path / "parts" / "a").mkdir(parents=True)
    assets.write_geoparquet(tmp_path / "parts" / "a" / "x.parquet")
    node = Node(
        path=PurePosixPath("collection.json"),
        abs_path=tmp_path / "collection.json",
        kind="collection",
        id="c",
        data={"partition:glob": "parts/**/*.parquet"},
    )
    assert [match for match, _ in partitions.partition_files(node)] == ["parts/a/x.parquet"]


def test_evenly_spaced_keeps_the_ends() -> None:
    items = list(range(100))
    picked = partitions._evenly_spaced(items, 4)
    assert picked == [0, 33, 66, 99]
    assert partitions._evenly_spaced(items, 1) == [0]
    assert partitions._evenly_spaced(items[:3], 4) == [0, 1, 2]


# --- listing a bucket end to end -------------------------------------------------


def _serve(
    server: HttpsServer, tmp_path: Path, names: list[str], **variants: dict[str, Any]
) -> None:
    """Serve one GeoParquet file per name under ``/bkt/parts/`` and list them."""
    listed = []
    for name in names:
        path = tmp_path / f"{name}.parquet"
        assets.write_geoparquet(path, **variants.get(name, {}))
        body = path.read_bytes()
        server.routes[f"/bkt/parts/{name}.parquet"] = Route(body=body)
        listed.append((f"parts/{name}.parquet", len(body)))
    server.buckets["/bkt"] = listed


def _bucket_catalog(tmp_path: Path, base: str, **fields: Any) -> Path:
    return _bucket_collections(tmp_path, base, 1, fields)


def _bucket_collections(tmp_path: Path, base: str, count: int, fields: dict[str, Any]) -> Path:
    catalog = CatalogBuilder(tmp_path / "catalog")
    scheme = {"type": "custom-s3", "platform": base, "bucket": "bkt", "region": "us-east-1"}
    for index in range(count):
        catalog.collection(
            f"buildings{index or ''}",
            assets={},
            **{
                "partition:glob": "s3://bkt/parts/*.parquet",
                "storage:schemes": {"local": scheme},
                **fields,
            },
        )
    return catalog.write()


def _dat(root: Path, **options: Any) -> list[Any]:
    report = validate(root, options=ValidationOptions(**options))
    return [f for f in report.findings if f.rule_id.startswith("PTL-DAT")]


def test_a_bucket_glob_is_listed_and_its_files_checked(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    _serve(https_server, tmp_path, ["a", "b"], b={"version": "1.0.0"})
    root = _bucket_catalog(tmp_path, https_server.base)
    with _trace.counting() as counts:
        findings = _dat(root)
    version = [f for f in findings if f.rule_id == DAT_GEOPARQUET_VERSION]
    assert len(version) == 1
    assert "parts/b.parquet" in version[0].message
    assert version[0].json_pointer == "/partition:glob"
    # One listing and one ranged GET per footer; the listing gave each size, so no HEAD.
    assert counts.get("http.lists") == 1
    assert counts.get("http.ranges") == 2
    assert "http.heads" not in counts
    assert [seen.method for seen in https_server.seen] == ["GET"] * 3
    assert https_server.seen[0].path == "/bkt?list-type=2&prefix=parts%2F"


def test_sampled_partition_files_feed_the_collection_columns_check(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """PORTO-FMT-046: a vector partitioned collection documents its columns."""
    _serve(https_server, tmp_path, ["a"])
    root = _bucket_catalog(tmp_path, https_server.base)
    columns = [f for f in _dat(root) if f.rule_id == DAT_VECTOR_COLUMNS]
    assert [(f.severity, f.json_pointer) for f in columns] == [
        (Severity.WARNING, "/partition:glob")
    ]


def test_sampled_partition_schemas_are_compared(https_server: HttpsServer, tmp_path: Path) -> None:
    _serve(https_server, tmp_path, ["a", "b"], b={"columns": {"height": [1.0] * 6}})
    root = _bucket_catalog(tmp_path, https_server.base)
    assert DAT_PARTITION_SCHEMA in {f.rule_id for f in _dat(root)}


def test_a_large_listing_is_sampled(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = [f"p{i:02}" for i in range(10)]
    _serve(https_server, tmp_path, names)
    monkeypatch.setattr(partitions, "_FOOTER_SAMPLE", 4)
    monkeypatch.setattr(partitions, "_ROW_SAMPLE", 2)
    monkeypatch.setattr(partitions, "_LIST_CAP", 8)
    root = _bucket_catalog(tmp_path, https_server.base)
    with _trace.counting() as counts:
        notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert [(f.severity, f.message) for f in notes] == [
        (
            Severity.INFO,
            "partition:glob: read the footers of 4 of 8 matched partition files and the"
            " rows of 2, and the listing stopped at 8",
        )
    ]
    assert counts.get("http.ranges") == 4
    read = sorted(s.path for s in https_server.seen if s.path.startswith("/bkt/parts/"))
    assert read == [f"/bkt/parts/{n}.parquet" for n in ("p00", "p02", "p05", "p07")]


_WRONG = {"geo_column": {"geometry_types": ["Polygon"]}}


def test_a_full_scan_reads_each_file_of_the_bucket(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two wrong files are in neither sample, so a normal run does not open them."""
    names = [f"p{i:02}" for i in range(20)]
    _serve(https_server, tmp_path, names, p07=_WRONG, p12=_WRONG)
    monkeypatch.setattr(partitions, "_FOOTER_SAMPLE", 2)
    monkeypatch.setattr(partitions, "_ROW_SAMPLE", 1)
    monkeypatch.setattr(partitions, "_LIST_CAP", 10)
    root = _bucket_catalog(tmp_path, https_server.base)
    assert DAT_GEOMETRY_TYPES not in {f.rule_id for f in _dat(root)}
    found = {f.rule_id: f.message for f in _dat(root, full_scan=True)}
    assert DAT_UNAVAILABLE not in found
    assert found[DAT_GEOMETRY_TYPES].startswith(
        "2 of 20 partition files fail this check, in 12 rows; e.g. partition file"
        " 'parts/p07.parquet' declares the geometry types Polygon"
    )


def test_a_full_scan_limits_the_files_whose_row_order_it_reads(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """That check can hold a whole geometry column in memory, as the scan can."""
    _serve(https_server, tmp_path, list("abcdef"))
    root = _bucket_catalog(tmp_path, https_server.base)
    check, running, most = check_geoparquet, [0], [0]

    def counted(*args: Any, **options: Any) -> Any:
        running[0] += 1
        most[0] = max(most[0], running[0])
        time.sleep(0.05)
        defects = check(*args, **options)
        running[0] -= 1
        return defects

    monkeypatch.setattr(partitions, "check_geoparquet", counted)
    monkeypatch.setattr(partitions, "AT_ONCE", threading.BoundedSemaphore(1))
    _dat(root, full_scan=True)
    assert most == [1]


def test_a_full_scan_counts_the_files_with_one_schema_difference(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    """A bucket of thousands of files would otherwise give as many findings."""
    other = {"columns": {"height": [1.0] * 6}}
    _serve(https_server, tmp_path, ["a", "b", "c", "d"], b=other, c=other)
    root = _bucket_catalog(tmp_path, https_server.base)
    (finding,) = (f for f in _dat(root, full_scan=True) if f.rule_id == DAT_PARTITION_SCHEMA)
    assert finding.message.startswith("partition file 'parts/b.parquet' does not share 'parts/a")
    assert finding.message.endswith("; 2 files differ in this way")
    assert len([f for f in _dat(root) if f.rule_id == DAT_PARTITION_SCHEMA]) == 2


def test_a_full_scan_says_which_files_it_did_not_read(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve(https_server, tmp_path, ["a", "b", "c", "d"])
    for name in ("b", "c"):
        https_server.routes[f"/bkt/parts/{name}.parquet"] = Route(status=403)
    root = _bucket_catalog(tmp_path, https_server.base)
    (unread,) = (f for f in _dat(root, full_scan=True) if f.rule_id == DAT_UNAVAILABLE)
    assert unread.severity is Severity.WARNING
    assert unread.message.startswith("2 of 4 partition files could not be checked in full; e.g.")
    monkeypatch.setattr(partitions, "_SCAN_LIST_CAP", 1)
    stopped = [f for f in _dat(root, full_scan=True) if "stopped" in f.message]
    assert [(f.severity, f.message) for f in stopped] == [
        (
            Severity.WARNING,
            "partition:glob: scanned 1 partition files, but the listing stopped at 1 objects, so"
            " an unknown number of files after them was not scanned",
        )
    ]


def test_a_full_scan_counts_an_unread_file_once(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check of the row order and the scan can both fail on one page."""
    _serve(https_server, tmp_path, ["a", "b"])
    root = _bucket_catalog(tmp_path, https_server.base)

    def unread(key: str, *_files: Any, subject: str, **_options: Any) -> list[Any]:
        return [unchecked(subject, key, "a page is damaged")]

    monkeypatch.setattr(partitions, "check_geoparquet", unread)
    (found,) = (f for f in _dat(root, full_scan=True) if f.rule_id == DAT_UNAVAILABLE)
    assert found.message.startswith("2 of 2 partition files could not be checked in full; e.g.")


def test_a_listing_stops_when_the_pass_has_ended(https_server: HttpsServer, tmp_path: Path) -> None:
    class Ended(BaseException):
        pass

    def ended() -> None:
        raise Ended

    _serve(https_server, tmp_path, ["a"])
    config = {"endpoint": https_server.base, "region": "auto"}
    with pytest.raises(Ended):
        _store.list_objects("s3", "bkt", "parts", limit=9, config=config, check_ended=ended)


def test_full_scans_of_more_buckets_than_threads_finish(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each collection waits for its files on the pool that it runs on itself."""
    monkeypatch.setattr(data_pass, "_REMOTE_WORKERS", 2)
    names = [f"p{i:02}" for i in range(20)]
    _serve(https_server, tmp_path, names, **dict.fromkeys(names, _WRONG))
    root = _bucket_collections(tmp_path, https_server.base, 6, {})
    found = [f for f in _dat(root, full_scan=True) if f.rule_id == DAT_GEOMETRY_TYPES]
    assert [f.message.split(";")[0] for f in found] == [
        "20 of 20 partition files fail this check, in 120 rows"
    ] * 6


@pytest.mark.parametrize(("status", "why"), [(403, "denied"), (404, "not found"), (400, "failed")])
def test_a_failed_listing_warns(
    https_server: HttpsServer, tmp_path: Path, status: int, why: str
) -> None:
    https_server.routes["/bkt?list-type=2&prefix=parts%2F"] = Route(status=status)
    root = _bucket_catalog(tmp_path, https_server.base)
    notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert len(notes) == 1
    assert notes[0].severity is Severity.WARNING
    assert notes[0].message.startswith(f"partition:glob: listing the glob {why}:")


def test_a_glob_that_matches_nothing_warns(https_server: HttpsServer, tmp_path: Path) -> None:
    https_server.buckets["/bkt"] = [("parts/readme.txt", 3)]
    root = _bucket_catalog(tmp_path, https_server.base)
    notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert [(f.severity, f.message) for f in notes] == [
        (
            Severity.WARNING,
            "partition:glob: the glob matches none of the 1 object(s) listed under it",
        )
    ]


def test_a_capped_listing_with_no_match_says_it_stopped(
    https_server: HttpsServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    https_server.buckets["/bkt"] = [("parts/a.txt", 1), ("parts/b.txt", 1)]
    monkeypatch.setattr(partitions, "_LIST_CAP", 1)
    root = _bucket_catalog(tmp_path, https_server.base)
    notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert [f.message for f in notes] == [
        "partition:glob: the glob matches none of the 1 object(s) listed under it,"
        " and the listing stopped there"
    ]


def test_an_unreadable_sampled_file_is_reported(https_server: HttpsServer, tmp_path: Path) -> None:
    https_server.buckets["/bkt"] = [("parts/a.parquet", 100)]
    https_server.routes["/bkt/parts/a.parquet"] = Route(body=b"x" * 100)
    root = _bucket_catalog(tmp_path, https_server.base)
    notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert len(notes) == 1
    assert "partition file 'parts/a.parquet' data validation could not run" in notes[0].message


# --- where a bucket is, and refusals by policy -----------------------------------


class _Remote:
    """A reader that reads remote files, as ``--data-scope all`` does."""

    def locate(self, _node: Node, href: str) -> Locator | None:
        return Locator(is_remote=True, source=href)

    def stream(self, _node: Node, _href: str) -> None:
        return None


def _node(**fields: Any) -> Node:
    return Node(
        path=PurePosixPath("collection.json"),
        abs_path=Path("/nowhere/collection.json"),
        kind="collection",
        id="c",
        data=fields,
    )


def _access(scheme: str, entry: dict[str, Any] | None) -> Any:
    schemes = {"x": {"bucket": "bkt", **entry}} if entry is not None else None
    node = _node(**({"storage:schemes": schemes} if schemes else {}))
    return partitions._bucket_access(node, None, scheme, "bkt", _Remote())


@pytest.mark.parametrize(
    ("scheme", "entry", "config", "base"),
    [
        (
            "s3",
            {"type": "aws-s3", "region": "eu-west-1"},
            {"region": "eu-west-1"},
            "https://s3.eu-west-1.amazonaws.com/bkt/",
        ),
        ("gs", None, {}, "https://storage.googleapis.com/bkt/"),
        (
            "az",
            {"type": "ms-azure", "account": "acct"},
            {"account_name": "acct"},
            "https://acct.blob.core.windows.net/bkt/",
        ),
        (
            "s3",
            {"type": "custom-s3", "platform": "https://{bucket}.{region}.r2.dev", "region": "eu"},
            {
                "endpoint": "https://bkt.eu.r2.dev",
                "region": "eu",
                "virtual_hosted_style_request": True,
            },
            "https://bkt.eu.r2.dev/",
        ),
        (
            "s3",
            {"type": "custom-s3", "platform": "https://minio.example/"},
            {"endpoint": "https://minio.example"},
            "https://minio.example/bkt/",
        ),
    ],
)
def test_bucket_access(
    scheme: str, entry: dict[str, Any] | None, config: dict[str, Any], base: str
) -> None:
    access = _access(scheme, entry)
    assert (access.config, access.base) == (config, base)


@pytest.mark.parametrize(
    ("scheme", "entry", "reason"),
    [
        ("s3", {"type": "aws-s3", "requester_pays": True}, "the bucket is requester pays"),
        ("az", {"type": "ms-azure"}, "the ms-azure storage scheme names no account"),
        (
            "s3",
            {"type": "custom-s3", "platform": "https://{account}.example"},
            "the custom-s3 platform 'https://{account}.example' does not resolve to an https URL",
        ),
        (
            "s3",
            {"type": "custom-s3", "platform": "http://minio.example"},
            "the custom-s3 platform 'http://minio.example' does not resolve to an https URL",
        ),
        ("az", None, "rashid cannot list a az glob with no storage:schemes entry"),
        (
            "gs",
            {"type": "aws-s3"},
            "rashid cannot list a gs glob with a storage scheme of type 'aws-s3'",
        ),
    ],
)
def test_bucket_access_refusals_are_infos(
    scheme: str, entry: dict[str, Any] | None, reason: str
) -> None:
    refusal = _access(scheme, entry)
    assert (refusal.rule_id, refusal.severity) == (DAT_UNAVAILABLE, Severity.INFO)
    assert refusal.message == f"partition:glob: not listed: {reason}"


def test_an_s3_region_comes_from_the_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_store, "bucket_region", lambda bucket: "ap-south-1")
    access = _access("s3", None)
    assert access.config == {"region": "ap-south-1"}
    monkeypatch.setattr(_store, "bucket_region", lambda bucket: None)
    warning = _access("s3", None)
    assert warning.severity is Severity.WARNING
    assert warning.message.endswith("no S3 region found for bkt")


def test_a_storage_scheme_on_a_parent_names_the_bucket(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("buildings", **{"partition:glob": "s3://bkt/parts/*.parquet"})
    root = catalog.write()
    entry = {"type": "aws-s3", "bucket": "bkt", "region": "eu-west-3"}
    mutate_json(root / "catalog.json", lambda data: data.update({"storage:schemes": {"e": entry}}))
    graph = CatalogGraph.load(root)
    node = next(graph.iter("collection"))
    access = partitions._bucket_access(node, graph, "s3", "bkt", _Remote())
    assert isinstance(access, partitions._Bucket)
    assert access.config == {"region": "eu-west-3"}


@pytest.mark.parametrize("scheme", ["s3", "az"])
@pytest.mark.parametrize("lost", [True, False])
def test_a_bucket_below_a_catalog_that_was_not_read_is_not_listed(
    tmp_path: Path, lost: bool, scheme: str
) -> None:
    """An entry without a bucket is no proof, because a lost one that names the bucket wins."""
    catalog = CatalogBuilder(tmp_path)
    sub = catalog.subcatalog("sub")
    unnamed = {"x": {"type": "ms-azure", "account": "other"}}
    fields: dict[str, Any] = {"storage:schemes": unnamed} if scheme == "az" else {}
    sub.collection("buildings", **{"partition:glob": f"{scheme}://bkt/p/*.parquet"}, **fields)
    root = catalog.write()
    if lost:
        (root / "sub" / "catalog.json").unlink()
    else:
        (root / "sub" / "catalog.json").write_text("{", encoding="utf-8")
    graph = CatalogGraph.load(root)
    graph.unread = frozenset({PurePosixPath("sub/catalog.json")} if lost else ())
    access = partitions._bucket_access(
        next(graph.iter("collection")), graph, scheme, "bkt", _Remote()
    )
    assert access is not None
    assert not isinstance(access, partitions._Bucket)
    assert "was not read" in access.message


def test_an_unparseable_collection_beside_the_root_hides_no_bucket(tmp_path: Path) -> None:
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("buildings", **{"partition:glob": "s3://bkt/parts/*.parquet"})
    root = catalog.write()
    (root / "collection.json").write_text("{", encoding="utf-8")
    graph = CatalogGraph.load(root)
    assert not partitions._is_cut_off(next(graph.iter("collection")), graph)


# --- the bucket region lookup ------------------------------------------------------


def _message(**values: str) -> Message:
    message = Message()
    for name, value in values.items():
        message[name.replace("_", "-")] = value
    return message


def test_bucket_region_reads_the_header(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[tuple[str, str]] = []

    def answer(url: str, method: str, _headers: dict[str, str]) -> list[_store.Hop]:
        sent.append((method, url))
        return [_store.Hop(url, None, 200, [("x-amz-bucket-region", "eu-north-1")])]

    monkeypatch.setattr(_store, "probe", answer)
    assert _store.bucket_region("my bucket") == "eu-north-1"
    assert sent == [("HEAD", "https://s3.amazonaws.com/my%20bucket")]


def test_bucket_region_reads_a_denied_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    denied = HTTPError("", 403, "Forbidden", _message(x_amz_bucket_region="us-west-2"), None)

    def refuse(_request: object, *, timeout: float) -> None:  # noqa: ARG001 - network opener signature
        raise denied

    monkeypatch.setattr(_store._probe_opener(), "open", refuse)
    assert _store.bucket_region("bkt") == "us-west-2"


def test_bucket_region_is_none_without_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable(*_: object) -> None:
        raise OSError("no route")

    monkeypatch.setattr(_store, "probe", unreachable)
    assert _store.bucket_region("bkt") is None
    monkeypatch.setattr(_store, "probe", lambda url, *_: [_store.Hop(url, None, 200, [])])
    assert _store.bucket_region("bkt") is None


def _answer_with(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """Amazon S3 answers each bucket HEAD with ``status``, and a region if the bucket exists."""

    def answer(url: str, _method: str, _headers: dict[str, str]) -> list[_store.Hop]:
        headers = [] if status in {404, 500} else [("x-amz-bucket-region", "eu-west-1")]
        return [_store.Hop(url, None, status, headers)]

    monkeypatch.setattr(_store, "probe", answer)


def test_a_bucket_that_amazon_s3_does_not_have_needs_a_storage_scheme(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PORTO-FMT-066: a client reads s3:// as Amazon S3 unless an entry names the service."""
    _answer_with(monkeypatch, 404)
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("fires", assets={}, **{"partition:glob": "s3://portolan-mirrors/*.parquet"})
    (finding,) = _dat(catalog.write())
    assert (finding.rule_id, finding.severity) == (DAT_STORAGE_SCHEME, Severity.WARNING)
    assert finding.json_pointer == "/partition:glob"
    assert "the Amazon S3 endpoint has no bucket 'portolan-mirrors'" in finding.message
    assert '"type": "custom-s3"' in (finding.fix_hint or "")
    assert '"bucket": "portolan-mirrors"' in (finding.fix_hint or "")
    # The global endpoint answers 404 for a bucket of these two, which have their own endpoints.
    assert all(f"AWS {where}" in (finding.fix_hint or "") for where in ("China", "GovCloud"))


def test_an_aws_entry_for_a_bucket_that_does_not_exist_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _answer_with(monkeypatch, 404)
    warning = _access("s3", {"type": "aws-s3"})
    assert warning.rule_id == DAT_STORAGE_SCHEME
    assert "its storage:schemes entry has the type aws-s3" in warning.message


@pytest.mark.parametrize(
    ("status", "rule_id"),
    [(404, DAT_STORAGE_SCHEME), (403, DAT_UNAVAILABLE), (None, DAT_UNAVAILABLE)],
)
def test_a_region_in_the_entry_does_not_hide_an_absent_bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int | None, rule_id: str
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise _store.StoreError("listing failed", status)

    monkeypatch.setattr(_store, "list_objects", refuse)
    entry = {"type": "aws-s3", "bucket": "bkt", "region": "us-east-1"}
    fields = {"partition:glob": "s3://bkt/*.parquet", "storage:schemes": {"e": entry}}
    catalog = CatalogBuilder(tmp_path)
    catalog.collection("fires", assets={}, **fields)  # type: ignore[arg-type]
    (finding,) = _dat(catalog.write())
    assert finding.rule_id == rule_id


@given(
    status=st.sampled_from([200, 301, 400, 403, 404, 500]),
    entry=st.sampled_from([None, "aws-s3", "custom-s3"]),
    bucket=st.from_regex(r"[a-z0-9][a-z0-9.-]{1,20}[a-z0-9]", fullmatch=True),
)
def test_only_a_bucket_that_amazon_s3_does_not_have_is_reported(
    status: int, entry: str | None, bucket: str
) -> None:
    fields = {"type": entry, "platform": "https://s3.example.org", "bucket": bucket}
    node = _node(**({"storage:schemes": {"e": fields}} if entry else {}))
    with pytest.MonkeyPatch.context() as patch:
        _answer_with(patch, status)
        access = partitions._bucket_access(node, None, "s3", bucket, _Remote())
    reported = getattr(access, "rule_id", None) == DAT_STORAGE_SCHEME
    assert reported == (status == 404 and entry != "custom-s3")


# --- review fixes ------------------------------------------------------------------


def test_an_az_glob_uses_an_ms_azure_entry_that_names_no_container() -> None:
    """Storage v2.0.0's ms-azure entry has a platform and an account, and no bucket."""
    entry = {
        "type": "ms-azure",
        "platform": "https://{account}.blob.core.windows.net",
        "account": "acct",
    }
    node = _node(**{"storage:schemes": {"azure": entry}})
    access = partitions._bucket_access(node, None, "az", "container", _Remote())
    assert isinstance(access, partitions._Bucket)
    assert access.base == "https://acct.blob.core.windows.net/container/"


def test_an_entry_that_names_the_container_wins() -> None:
    schemes = {
        "any": {"type": "ms-azure", "account": "other"},
        "named": {"type": "ms-azure", "account": "acct", "container": "container"},
    }
    access = partitions._bucket_access(
        _node(**{"storage:schemes": schemes}), None, "az", "container", _Remote()
    )
    assert isinstance(access, partitions._Bucket)
    assert access.config == {"account_name": "acct"}


def test_an_unnamed_azure_entry_is_not_used_for_an_s3_glob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_store, "bucket_region", lambda bucket: "eu-west-1")
    node = _node(**{"storage:schemes": {"azure": {"type": "ms-azure", "account": "acct"}}})
    access = partitions._bucket_access(node, None, "s3", "bkt", _Remote())
    assert isinstance(access, partitions._Bucket)
    assert access.config == {"region": "eu-west-1"}  # Amazon S3, not the Azure entry


def test_a_bucket_named_like_the_platform_host_stays_path_style() -> None:
    access = _access("s3", {"type": "custom-s3", "platform": "https://bkt.example.org"})
    assert access.config == {"endpoint": "https://bkt.example.org"}
    assert access.base == "https://bkt.example.org/bkt/"


def test_an_invalid_glob_pattern_warns_before_any_request(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    root = _bucket_catalog(
        tmp_path, https_server.base, **{"partition:glob": "s3://bkt/parts/[z-a].parquet"}
    )
    notes = [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE]
    assert [(f.severity, f.json_pointer) for f in notes] == [(Severity.WARNING, "/partition:glob")]
    assert notes[0].message.startswith("partition:glob: the glob is not a valid pattern:")
    assert https_server.seen == []


def test_a_key_with_url_characters_reads_its_own_object(
    https_server: HttpsServer, tmp_path: Path
) -> None:
    path = tmp_path / "a.parquet"
    assets.write_geoparquet(path, version="1.0.0")
    body = path.read_bytes()
    https_server.buckets["/bkt"] = [("parts/50%?#x.parquet", len(body))]
    https_server.routes["/bkt/parts/50%25%3F%23x.parquet"] = Route(body=body)
    root = _bucket_catalog(tmp_path, https_server.base)
    version = [f for f in _dat(root) if f.rule_id == DAT_GEOPARQUET_VERSION]
    assert len(version) == 1
    assert "parts/50%?#x.parquet" in version[0].message


def test_a_bucket_glob_sends_the_collection_to_the_remote_pool() -> None:
    node = _node(**{"partition:glob": "s3://bkt/parts/*.parquet"})
    assert _reads_remote(node, _Remote())
    assert not _reads_remote(_node(**{"partition:glob": "parts/*.parquet"}), _Remote())

    class _Local(_Remote):
        def locate(self, _node: Node, _href: str) -> None:
            return None

    assert not _reads_remote(node, _Local())


@pytest.mark.parametrize(
    ("glob", "keys", "read"),
    [
        ("s3://bkt/parts/p?.parquet", ["parts/p1.parquet", "parts/p22.parquet"], ["p1"]),
        ("s3://bkt/parts/a#*.parquet", ["parts/a#1.parquet", "parts/b1.parquet"], ["a%231"]),
    ],
)
def test_a_glob_with_a_question_mark_or_a_hash_is_listed(
    https_server: HttpsServer, tmp_path: Path, glob: str, keys: list[str], read: list[str]
) -> None:
    path = tmp_path / "x.parquet"
    assets.write_geoparquet(path)
    body = path.read_bytes()
    https_server.buckets["/bkt"] = [(key, len(body)) for key in keys]
    for name in read:
        https_server.routes[f"/bkt/parts/{name}.parquet"] = Route(body=body)
    root = _bucket_catalog(tmp_path, https_server.base, **{"partition:glob": glob})
    assert [f for f in _dat(root) if f.rule_id == DAT_UNAVAILABLE] == []
    got = [s.path for s in https_server.seen if s.path.startswith("/bkt/parts/")]
    assert got == [f"/bkt/parts/{name}.parquet" for name in read]
