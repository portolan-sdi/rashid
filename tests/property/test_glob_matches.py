"""A plain partition glob selects the same files on disk and in a bucket."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import ValidationOptions, _store, validate
from rashid_core._media import PARQUET_MEDIA_TYPE
from rashid_core.catalog import Node
from rashid_core.data.formats import partitions
from rashid_core.data.formats._files import remote_partition_files
from rashid_core.ids import DAT_CONSISTENCY, DAT_VECTOR_COLUMNS
from tests._https import HttpsServer, Route, serving
from tests.conftest import CatalogBuilder
from tests.integration import _data_assets as assets

_FOLDERS = st.sampled_from(["a", "ab", "b", "k=1"])
_FILES_BELOW = st.sampled_from(["a.parquet", "ab.parquet", "b.parquet", "a.txt"])
_PATHS = st.tuples(st.lists(_FOLDERS, max_size=3), _FILES_BELOW).map(
    lambda parts: "/".join([*parts[0], parts[1]])
)
_SEGMENTS = st.sampled_from(["*", "**", "a", "?", "a*", "k=*", "[ab]"])
_LAST = st.sampled_from(["*.parquet", "a.parquet", "a*.parquet", "?.parquet", "[ab].parquet"])
_GLOBS = st.tuples(st.lists(_SEGMENTS, max_size=3), _LAST).map(
    lambda parts: "/".join([*parts[0], parts[1]])
)


def _names(pattern: list[str], path: list[str]) -> bool:
    """Match segment by segment: only a whole ``**`` takes any number of them."""
    if not pattern:
        return not path
    if pattern[0] == "**":
        return any(_names(pattern[1:], path[skip:]) for skip in range(len(path)))
    return bool(path) and fnmatchcase(path[0], pattern[0]) and _names(pattern[1:], path[1:])


def _on_disk(glob: str, files: set[str]) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        for name in files:
            path = Path(tmp) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        node = Node(
            PurePosixPath("collection.json"),
            Path(tmp) / "collection.json",
            "collection",
            "parts",
            {"partition:glob": f"./{glob}"},
        )
        return [name for name, _path in partitions.partition_files(node)]


def _in_bucket(glob: str, keys: set[str]) -> list[str]:
    def listed(_scheme: str, _bucket: str, prefix: str, **_limits: Any) -> Any:
        under = f"{prefix}/" if prefix else ""
        return [(key, 1) for key in sorted(keys) if key.startswith(under)], False

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_store, "list_objects", listed)
        found, _count, _stopped = remote_partition_files(
            "s3", "bkt", glob, limit=99, config={}, check_ended=lambda: None
        )
    return [key for key, _size in found]


@given(_GLOBS, st.lists(_PATHS, max_size=8))
@example("a/**/*.parquet", ["a/b/a.parquet", "a/a.parquet"])
def test_a_glob_selects_the_same_files_on_disk_and_in_a_bucket(glob: str, paths: list[str]) -> None:
    files = set(paths)
    expected = sorted(name for name in files if _names(glob.split("/"), name.split("/")))
    assert _on_disk(glob, files) == expected
    assert _in_bucket(glob, files) == expected


# --- one file by each route ----------------------------------------------------


@pytest.fixture(scope="module")
def bucket_server() -> Iterator[HttpsServer]:
    with serving() as server:
        yield server


def _by_each_route(server: HttpsServer, root: Path, body: bytes) -> Path:
    """A catalog with the file as an asset, as a local partition, and as a bucket partition."""
    catalog = CatalogBuilder(root)
    asset = {"href": "./data.parquet", "type": PARQUET_MEDIA_TYPE, "roles": ["data"]}
    scheme = {"type": "custom-s3", "platform": server.base, "bucket": "bkt", "region": "x"}
    catalog.collection("asset", assets={"data": asset})
    catalog.collection("local", assets={}, **{"partition:glob": "./*.parquet"})
    remote = {"partition:glob": "s3://bkt/*.parquet", "storage:schemes": {"s": scheme}}
    catalog.collection("bucket", assets={}, **remote)  # type: ignore[arg-type]
    catalog.write()
    for name in ("asset", "local"):
        (root / name / "data.parquet").write_bytes(body)
    server.buckets["/bkt"] = [("data.parquet", len(body))]
    server.routes["/bkt/data.parquet"] = Route(body=body)
    return root


_POINTS = {
    "few": assets.ordered_points(6),
    "sorted": assets.hilbert_sorted(assets.scattered_points(240)),
    "shuffled": assets.scattered_points(240),
}
_ENTRIES: list[dict[str, object]] = [
    {},
    {"geometry_types": ["Polygon"]},
    {"bbox": [0.0, 0.0, 1.0, 1.0]},
]
_FILES = st.fixed_dictionaries(
    {
        "points": st.sampled_from(sorted(_POINTS)),
        "version": st.sampled_from(["1.0.0", "1.1.0", "2.0.0"]),
        "covering": st.booleans(),
        "compression": st.sampled_from(["zstd", "none"]),
        "row_group_size": st.sampled_from([24, 240]),
        "geo_column": st.sampled_from(_ENTRIES),
    }
)


def _of_the_file(messages: list[tuple[str, str]], subject: str) -> dict[str, list[str]]:
    """The messages of each rule about the file itself, without the name of the route."""
    found: dict[str, list[str]] = {}
    for rule_id, message in messages:
        found.setdefault(rule_id, []).append(message.replace(subject, "the file"))
    return found


@given(_FILES, st.booleans())
def test_each_route_to_a_file_gives_the_same_findings(
    bucket_server: HttpsServer, options: dict[str, Any], full_scan: bool
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.parquet"
        assets.write_geoparquet(path, **{**options, "points": _POINTS[options["points"]]})
        root = _by_each_route(bucket_server, Path(tmp) / "catalog", path.read_bytes())
        report = validate(root, options=ValidationOptions(full_scan=full_scan))
    by_route = {}
    for route in ("asset", "local", "bucket"):
        subject = "asset 'data'" if route == "asset" else "partition file 'data.parquet'"
        # Only an asset has a collection extent to fill.
        found = [
            f
            for f in report.findings
            if f.object_id == route
            and f.rule_id.startswith("PTL-DAT-")
            and f.rule_id != DAT_CONSISTENCY
        ]
        by_route[route] = (
            {(f.rule_id, f.severity) for f in found},
            _of_the_file([(f.rule_id, f.message) for f in found], subject),
        )
    assert by_route["local"] == by_route["bucket"]
    rules, messages = by_route["asset"]
    assert by_route["local"][0] == rules
    for rule_id, said in by_route["local"][1].items():
        if rule_id != DAT_VECTOR_COLUMNS:  # it is about the collection, and names the route
            assert all(message in "; ".join(said) for message in messages[rule_id])
