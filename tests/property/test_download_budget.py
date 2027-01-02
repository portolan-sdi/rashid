"""The download budget, for any mix of remote assets, claims, and hosts."""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import Finding, Severity, _store, validate_data
from rashid_core.catalog import CatalogGraph
from rashid_core.report import IntegrityCoverage
from tests._https import HttpsServer, Route, serving
from tests.conftest import CatalogBuilder
from tests.unit.test_data_zarr import STORES, zarr_asset

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def server() -> Iterator[HttpsServer]:
    with serving() as state:
        yield state


@dataclass(frozen=True)
class _File:
    """One remote file, what its asset says about it, and how its host answers."""

    size: int
    claim: int | None  # the distance of file:size from the size; None leaves the field out
    checksum: str  # right, wrong, or absent
    head: str  # right, refused, or short: the HEAD states half the length
    length: bool  # whether the GET states its length
    query: str  # a query sends the request over urllib, not obstore
    ranges: bool = True  # whether the host honors a range request


_FILES = st.lists(
    st.builds(
        _File,
        size=st.integers(0, 300) | st.integers(60_000, 200_000),
        claim=st.sampled_from([0, 0, 0, None, -7, 5, -100_000]),
        checksum=st.sampled_from(["right", "right", "wrong", "absent"]),
        head=st.sampled_from(["right", "right", "refused", "short"]),
        length=st.booleans(),
        query=st.sampled_from(["", "?sig=secret"]),
        ranges=st.booleans(),
    ),
    min_size=1,
    max_size=6,
)
_BUDGETS = st.integers(0, 1000) | st.integers(0, 600_000)


def _serve(server: HttpsServer, files: list[_File], *, collections: int = 1) -> CatalogGraph:
    server.routes.clear()
    assets: dict[str, Any] = {}
    for index, file in enumerate(files):
        body = (b"\x89PNG\r\n\x1a\n" + bytes([index])).ljust(file.size, b"x")[: file.size]
        path = f"/{index}.png{file.query}"
        server.routes[path] = Route(body=body, length=file.length, honor_range=file.ranges)
        if file.head != "right":
            short = Route(body=body[: file.size // 2])
            server.routes[f"HEAD {path}"] = Route(405) if file.head == "refused" else short
        asset: dict[str, Any] = {"href": server.url(path), "type": "image/png", "roles": ["data"]}
        if file.claim is not None:
            asset["file:size"] = file.size + file.claim
        if file.checksum != "absent":
            digest = hashlib.sha256(body + (b"!" if file.checksum == "wrong" else b""))
            asset["file:checksum"] = "1220" + digest.hexdigest()
        assets[f"a{index}"] = asset
    builder = CatalogBuilder(Path("catalog"))
    names = ["t", "u", "v"][:collections]
    for start, name in enumerate(names):
        keys = list(assets)[start::collections]
        builder.collection(name, assets={key: assets[key] for key in keys})
    made = zip(names, builder.collections, strict=True)
    documents = {f"{name}/collection.json": collection.build() for name, collection in made}
    return CatalogGraph.from_documents(
        Path("catalog"), {"catalog.json": builder.build(), **documents}
    )


def _run(graph: CatalogGraph, budget: int | None) -> tuple[list[Finding], int]:
    """The findings, and the bytes that the full reads took off the wire."""
    taken: list[int] = []
    real = _store.stream

    def counted(url: str, chunk_size: int, limit: int | None = None) -> Iterator[bytes]:
        for chunk in real(url, chunk_size, limit):
            taken.append(len(chunk))
            yield chunk

    with mock.patch.object(_store, "stream", counted):
        return validate_data(graph, download_budget=budget), sum(taken)


_Key = tuple[str, str | None]


def _errors(findings: list[Finding]) -> set[_Key]:
    return {(f.rule_id, f.json_pointer) for f in findings if f.severity is Severity.ERROR}


@given(files=_FILES, budget=_BUDGETS)
@example([_File(200_000, -199_990, "right", "refused", True, "")], 10)
@example([_File(200_000, -199_990, "right", "refused", False, "?sig=secret")], 10)
@example([_File(100, None, "right", "short", True, "")], 60)
def test_full_reads_stay_within_the_budget(
    server: HttpsServer, files: list[_File], budget: int
) -> None:
    graph = _serve(server, files)
    server.seen.clear()

    findings, taken = _run(graph, budget)

    assert taken <= budget
    honest = all(file.head == "right" and file.length for file in files)
    whole = [s for s in server.seen if s.method == "GET" and "range" not in s.headers]
    assert not honest or sum(s.sent for s in whole) <= budget
    assert "secret" not in "".join(f.message for f in findings)


@given(files=_FILES, budget=_BUDGETS, slow=st.sets(st.integers(0, 5)))
def test_the_report_does_not_depend_on_timing(
    server: HttpsServer, files: list[_File], budget: int, slow: set[int]
) -> None:
    """Each collection has a thread of its own, and they share the budget."""
    graph = _serve(server, files, collections=3)
    first, _taken = _run(graph, budget)
    for path, route in server.routes.items():
        if any(path.startswith((f"/{i}.", f"HEAD /{i}.")) for i in slow):
            route.latency = 0.01

    assert _run(graph, budget)[0] == first


@given(files=_FILES, budget=_BUDGETS)
@example(files=[_File(100, 0, "right", "short", True, "")], budget=5)
@example(files=[_File(100, 0, "right", "short", True, "", ranges=False)], budget=5)
def test_a_budget_adds_no_error_and_hides_none_in_silence(
    server: HttpsServer, files: list[_File], budget: int
) -> None:
    """Without an error that an unlimited run gives, a finding names the asset."""
    graph = _serve(server, files)
    full, _taken = _run(graph, None)
    limited, _taken = _run(graph, budget)

    assert _errors(limited) <= _errors(full)
    headers = {
        f"/assets/a{i}/file:size"
        for i, f in enumerate(files)
        if f.head == "right" and f.length and f.ranges
    }
    lost = {pointer for rule, pointer in _errors(full) - _errors(limited) if rule == "PTL-DAT-002"}
    assert not lost & headers
    note = "".join(f"{f.message}," for f in limited if f.path == ".")
    for _rule, pointer in _errors(full) - _errors(limited):
        key = str(pointer).split("/")[2]
        assert f"#/assets/{key}," in note or any(
            f.json_pointer is not None and f.json_pointer.startswith(f"/assets/{key}")
            for f in limited
        )


@given(files=_FILES, budget=_BUDGETS)
def test_no_status_says_more_than_the_bytes(
    server: HttpsServer, files: list[_File], budget: int
) -> None:
    graph = _serve(server, files)
    integrity = IntegrityCoverage(budget)
    findings = validate_data(graph, download_budget=budget, integrity=integrity)

    assert [found.asset for found in integrity.assets] == [f"a{i}" for i in range(len(files))]
    for file, found in zip(files, integrity.assets, strict=True):
        assert found.size_declared is (file.claim is not None)
        assert found.checksum_declared is (file.checksum != "absent")
        assert not found.size_verified or file.claim == 0
        assert not found.checksum_verified or file.checksum == "right"
        pointers = {f.json_pointer for f in findings if f.severity is Severity.ERROR}
        fields = (f"/assets/{found.asset}/file:size", f"/assets/{found.asset}/file:checksum")
        if found.status == "verified":
            assert found.checksum_verified
            assert not pointers & set(fields)
        elif found.status == "size_mismatch":
            assert file.claim != 0
            assert fields[0] in pointers
        elif found.status == "digest_mismatch":
            assert file.checksum == "wrong"
            assert fields[1] in pointers
        elif found.status == "deferred":
            assert file.checksum != "absent"
            assert not pointers & set(fields)
    rows = integrity.by_subtree()
    assert [row["assets"] for row in rows] == [len(files)]
    for name in ("size_declared", "size_verified", "checksum_declared", "checksum_verified"):
        assert rows[0][name] == sum(getattr(found, name) for found in integrity.assets)


@given(files=_FILES)
@example([_File(0, None, "absent", "right", True, "")])
def test_a_budget_for_every_file_loses_nothing(server: HttpsServer, files: list[_File]) -> None:
    sized = [file for file in files if file.claim is not None or file.length]
    files = [
        file
        for file in sized
        if file.head != "short"
        and (file.claim is None or file.claim >= 0)
        and (file.claim is not None or file.head == "right")
        and (file.ranges or file.claim is not None or file.checksum != "absent")
    ]
    graph = _serve(server, files)
    full, taken = _run(graph, None)
    budget = taken + 5 * len(files)

    assert _run(graph, budget)[0] == full


@given(
    store=st.sampled_from(["pyramid", "two-variables", "no-crs"]),
    consolidated=st.booleans(),
    crs_on_arrays=st.booleans(),
    budget=st.integers(0, 12_000),
)
@example(store="two-variables", consolidated=False, crs_on_arrays=True, budget=1500)
def test_a_store_read_in_part_gets_no_finding_that_the_whole_store_does_not(
    server: HttpsServer, store: str, consolidated: bool, crs_on_arrays: bool, budget: int
) -> None:
    server.routes.clear()
    root = json.loads((STORES / store / "zarr.json").read_text(encoding="utf-8"))
    members = root["consolidated_metadata"]["metadata"]
    if not consolidated:
        del root["consolidated_metadata"]
    for path, document in {"": root, **members}.items():
        attributes = document.setdefault("attributes", {})
        if crs_on_arrays and document["node_type"] == "array":
            attributes["proj:code"] = "EPSG:4326"
        elif crs_on_arrays:
            attributes.pop("proj:code", None)
        name = f"/s.zarr/{path}/zarr.json".replace("//", "/")
        server.routes[name] = Route(body=json.dumps(document).encode())
    builder = CatalogBuilder(Path("catalog"))
    variables: dict[str, Any] = {"temp": {"type": "data"}, "prec": {"type": "data"}}
    fields: dict[str, Any] = {"cube:variables": variables}
    builder.collection("t", assets={"z": zarr_asset(href=server.url("s.zarr"))}, **fields)
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }
    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    full = validate_data(graph)
    server.seen.clear()

    limited = validate_data(graph, download_budget=budget)

    assert sum(seen.sent for seen in server.seen) <= budget
    judged = [f for f in limited if f.severity is not Severity.INFO]
    assert all(f in full for f in judged)
    assert limited == full or any("download budget" in f.message for f in limited)


def _stated(code: str, body: bytes, kind: str) -> str:
    """What an honest host writes for ``body``, or something that is no digest of the whole body."""
    whole = hashlib.new(code, body).digest()
    parts = hashlib.new(code, hashlib.new(code, body[:9]).digest()).digest()
    text = base64.b64encode(whole if kind == "whole" else parts).decode()
    return {"suffixed": f"{text}-2", "cut": text[:-5], "text": "no digest"}.get(kind, text)


_HOST = st.fixed_dictionaries(
    {
        "amz": st.sampled_from(["absent", "whole", "composite", "suffixed", "cut", "text"]),
        "repr": st.sampled_from(["absent", "whole", "cut", "text"]),
        "etag": st.sampled_from(["absent", "declared"]),
        "coding": st.sampled_from(["", "gzip", "identity"]),
    }
)


@given(
    body=st.binary(min_size=1, max_size=60),
    right=st.booleans(),
    code=st.sampled_from([("sha256", "sha-256", "1220"), ("sha512", "sha-512", "1340")]),
    host=_HOST,
)
def test_a_stated_digest_never_contradicts_a_download(
    server: HttpsServer, body: bytes, right: bool, code: tuple[str, str, str], host: dict[str, str]
) -> None:
    """Past the budget the checksum is deferred, or it gets the answer that the bytes give."""
    algo, repr_name, prefix = code
    declared = hashlib.new(algo, body if right else body + b"!").hexdigest()
    headers = {"Content-Encoding": host["coding"]}
    if host["amz"] != "absent":
        headers[f"x-amz-checksum-{algo}"] = _stated(algo, body, host["amz"])
        kind = "COMPOSITE" if host["amz"] == "composite" else "FULL_OBJECT"
        headers["x-amz-checksum-type"] = kind
    if host["repr"] != "absent":
        headers["Repr-Digest"] = f"{repr_name}=:{_stated(algo, body, host['repr'])}:"
    if host["etag"] != "absent":
        headers["ETag"] = f'"{declared}"'
    server.routes.clear()
    server.routes["/x.csv"] = Route(body=body, headers=headers)
    asset = {"href": server.url("x.csv"), "type": "text/csv", "roles": ["data"]}
    builder = CatalogBuilder(Path("catalog"))
    builder.collection("t", assets={"x": {**asset, "file:checksum": prefix + declared}})
    documents = {
        "catalog.json": builder.build(),
        "t/collection.json": builder.collections[0].build(),
    }

    graph = CatalogGraph.from_documents(Path("catalog"), documents)
    found = {f.rule_id for f in validate_data(graph, download_budget=0)}

    plain = host["repr"] in {"absent", "whole"} and "whole" in {host["amz"], host["repr"]}
    if plain and host["coding"] != "gzip":
        assert found == (set() if right else {"PTL-DAT-001"})
    else:
        assert found == {"PTL-DAT-000"}
