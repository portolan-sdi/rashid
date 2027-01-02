"""Partition enumeration, local and in a bucket, and schema comparisons."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote

from rashid_core import _store
from rashid_core._href import bucket_glob, is_absolute_href, is_https_href, shown_text, split_href
from rashid_core._stac import assets_of, is_source_asset
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.checks import unchecked
from rashid_core.data.formats import _files
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats._footer import UnsafeFooterError
from rashid_core.data.formats.columns import partition_columns
from rashid_core.data.formats.geoparquet import check_geoparquet, partitioned_vector_columns
from rashid_core.data.formats.scan import check_geometries
from rashid_core.data.reader import BUCKET_PROBE, AssetReader, Locator, check_ended
from rashid_core.data.storage import expected_format
from rashid_core.ids import DAT_ORDERING, DAT_PARTITION_SCHEMA, DAT_STORAGE_SCHEME, DAT_UNAVAILABLE
from rashid_core.model import Severity, json_pointer
from rashid_core.registry import SCAN_CHECKS

_T = TypeVar("_T")

# --- partition schema consistency ------------------------------------------


def partition_files(node: Node) -> list[tuple[str, Path]]:
    """Local files the collection's relative ``partition:glob`` matches, sorted, as (match, path).

    Absolute and escaping patterns yield nothing; PTL-PRT-002 reports the relative glob.
    """
    pattern = node.data.get("partition:glob")
    if not isinstance(pattern, str) or not pattern.strip():
        return []
    if is_absolute_href(pattern):
        return []  # remote or absolute: not listable from here
    normalized = posixpath.normpath(pattern)
    if normalized.startswith(".."):
        return []  # escapes the catalog tree
    base = node.abs_path.parent
    return _files.partition_files(base, normalized)


def check_partitions(
    node: Node, reader: AssetReader, graph: CatalogGraph | None = None, *, full_scan: bool = False
) -> tuple[list[DataDefect], list[tuple[list[DataDefect], int]]]:
    """Read each partition's schema and GeoParquet checks through one handle.

    Returns collection findings and (findings, file count) groups; a bucket glob is sampled.
    """
    glob = node.data.get("partition:glob")
    target = bucket_glob(glob) if isinstance(glob, str) else None
    if target is not None:
        return _check_bucket_glob(node, reader, graph, target, full_scan=full_scan)
    files = partition_files(node)
    if not files:
        return [], []
    already_read = _asset_paths(node, reader)
    sources = [
        (match, Locator(is_remote=False, source=str(path)), already_read.get(str(path)))
        for match, path in files
    ]
    collection, found = _read_partitions(
        node, sources, rows=None, reader=reader, full_scan=full_scan
    )
    return collection, [(found, len(files))]


def _read_partitions(
    node: Node,
    sources: list[tuple[str, Locator, bool | None]],
    *,
    rows: set[str] | None,
    reader: AssetReader,
    full_scan: bool,
) -> tuple[list[DataDefect], list[DataDefect]]:
    """Collection-level findings and per-file findings for ``sources``.

    ``rows`` limits the files whose rows are read (None: all).
    """
    # The last item of a source is its value in `_asset_paths`, or None when no asset has the file.
    schemas: list[tuple[str, dict[str, str]]] = []
    found: list[DataDefect] = []
    documented: list[DataDefect] | None = None  # None until one file says whether it is vector
    declared_columns: list[DataDefect] | None = None
    ask = partial(check_ended, reader)
    scan = partial(check_geometries, node, check_ended=ask) if full_scan else None
    for match, located, checked in sources:
        check_ended(reader)
        try:
            with AssetFiles(located) as opened:
                parquet = opened.parquet()
                schemas.append(
                    (match, {field.name: str(field.type) for field in parquet.schema_arrow})
                )
                if declared_columns is None:
                    declared_columns = partition_columns(node, parquet, match)
                if documented is None:
                    documented = partitioned_vector_columns(node, parquet)
                if checked is None:
                    read_rows = rows is None or match in rows
                    found += _check_file(match, opened, rows=read_rows, scan=scan)
        except Exception as exc:  # one odd file must not hide the others' findings
            if checked and isinstance(exc, UnsafeFooterError):
                continue  # the asset's own checks report it
            found.append(unchecked(f"partition file '{match}'", match, shown_text(str(exc), match)))
    collection = (documented or []) + (declared_columns or [])
    return collection + _partition_schema_defects(schemas), found


def _check_file(
    match: str, opened: AssetFiles, *, rows: bool, scan: Callable[..., list[DataDefect]] | None
) -> list[DataDefect]:
    """The GeoParquet checks of one partition file. ``scan`` reads each row, if ``rows`` allows it."""
    subject = f"partition file '{match}'"
    found = check_geoparquet(match, opened, subject=subject, rows=rows)
    return found + (scan(match, opened, subject=subject) if scan and rows else [])


# --- bucket globs --------------------------------------------------------------

# The most objects one listing returns, and how many matched files are read:
# the footers of a spread-out sample, and the rows of a smaller one.
_LIST_CAP = 10_000
_FOOTER_SAMPLE = 64
_ROW_SAMPLE = 4

_TEMPLATE_FIELD = re.compile(r"\{(\w+)\}")


@dataclass(frozen=True)
class _Bucket:
    """How to list a bucket anonymously, and the https URL its keys sit under."""

    config: dict[str, Any]
    base: str


def _check_bucket_glob(
    node: Node,
    reader: AssetReader,
    graph: CatalogGraph | None,
    target: tuple[str, str, str],
    *,
    full_scan: bool,
) -> tuple[list[DataDefect], list[tuple[list[DataDefect], int]]]:
    """List an ``s3://``, ``gs://``, or ``az://`` glob anonymously and check a sample of its files.

    Footers of up to ``_FOOTER_SAMPLE`` files (first and last included), rows of ``_ROW_SAMPLE``.
    """
    scheme, bucket, pattern = target
    access = _bucket_access(node, graph, scheme, bucket, reader)
    if access is None:
        return [], []  # the reader is scoped to local files
    if isinstance(access, DataDefect):
        return [access], []
    try:
        matched, listed, truncated = _files.remote_partition_files(
            scheme, bucket, pattern, limit=_LIST_CAP, config=access.config
        )
    except _store.StoreError as exc:
        return [_listing_failed(scheme, bucket, access, exc)], []
    except re.error as exc:
        return [_glob_note(Severity.WARNING, f"the glob is not a valid pattern: {exc}")], []
    if not matched:
        return [
            _glob_note(
                Severity.WARNING,
                f"the glob matches none of the {listed} object(s) listed under it"
                + (", and the listing stopped there" if truncated else ""),
            )
        ], []
    stopped_at = listed if truncated else None
    sources: list[tuple[str, Locator, bool | None]] = [
        (key, Locator(is_remote=True, source=access.base + quote(key, safe="/"), size=size), None)
        for key, size in matched
    ]
    return _check_sample(node, reader, sources, stopped_at, full_scan=full_scan)


def _listing_failed(
    scheme: str, bucket: str, access: _Bucket, exc: _store.StoreError
) -> DataDefect:
    on_amazon = scheme == "s3" and "endpoint" not in access.config
    if on_amazon and exc.status == HTTPStatus.NOT_FOUND:
        return _no_such_bucket(bucket, has_entry=True)  # only an entry gives a region unasked
    why = {401: "denied", 403: "denied", 404: "not found"}.get(exc.status or 0, "failed")
    return _glob_note(Severity.WARNING, f"listing the glob {why}: {exc}")


def _check_sample(
    node: Node,
    reader: AssetReader,
    matched: list[tuple[str, Locator, bool | None]],
    stopped_at: int | None,
    *,
    full_scan: bool,
) -> tuple[list[DataDefect], list[tuple[list[DataDefect], int]]]:
    """Read the sampled footers and rows; one info says how much was read.

    ``stopped_at`` is the listing's size when it stopped at its cap.
    """
    footers = _evenly_spaced(matched, _FOOTER_SAMPLE)
    rows = {key for key, _located, _checked in _evenly_spaced(footers, _ROW_SAMPLE)}
    notes = []
    sampled = len(footers) < len(matched) or (full_scan and len(rows) < len(matched))
    if stopped_at is not None or sampled:
        stopped = "" if stopped_at is None else f", and the listing stopped at {stopped_at}"
        notes.append(
            _glob_note(
                Severity.INFO,
                f"read the footers of {len(footers)} of {len(matched)} matched partition"
                f" files and the rows of {len(rows)}{stopped}",
            )
        )
    collection, found = _read_partitions(
        node, footers, rows=rows, reader=reader, full_scan=full_scan
    )
    of_rows = {DAT_ORDERING, *SCAN_CHECKS}
    by_row = [d for d in found if d.rule_id in of_rows]
    footer = [d for d in found if d.rule_id not in of_rows]
    return notes + collection, [(footer, len(footers)), (by_row, len(rows))]


def _bucket_access(
    node: Node, graph: CatalogGraph | None, scheme: str, bucket: str, reader: AssetReader
) -> _Bucket | DataDefect | None:
    """How to list ``bucket``, from the ``storage:schemes`` entry that names it.

    Default ``s3`` is S3, ``gs`` is GCS. A policy refusal is an info; None if nothing remote is read.
    """
    if reader.locate(node, BUCKET_PROBE) is None:
        return None
    entry = _storage_scheme(node, graph, scheme, bucket)
    named = entry is not None and bucket in (entry.get("bucket"), entry.get("container"))
    if not named and graph is not None and _is_cut_off(node, graph):
        return _glob_note(
            Severity.INFO,
            "not listed: a catalog above, which can describe the bucket, was not read",
        )
    kind = entry.get("type") if entry else _DEFAULT_TYPES.get(scheme)
    if entry and entry.get("requester_pays") is True:
        return _glob_note(Severity.INFO, "not listed: the bucket is requester pays")
    build = _ACCESS.get((scheme, str(kind)))
    if build is None:
        what = f"a storage scheme of type '{kind}'" if kind else "no storage:schemes entry"
        return _glob_note(
            Severity.INFO, f"not listed: rashid cannot list a {scheme} glob with {what}"
        )
    return build(entry or {}, bucket)


def _aws_s3(entry: dict[str, Any], bucket: str) -> _Bucket | DataDefect:
    """Amazon S3: the region comes from the entry, or from the bucket itself."""
    region = entry.get("region")
    try:
        region = region if isinstance(region, str) else _store.bucket_region(bucket)
    except _store.StoreError:
        return _no_such_bucket(bucket, has_entry=bool(entry))
    if region is None:
        return _glob_note(
            Severity.WARNING, f"listing the glob failed: no S3 region found for {bucket}"
        )
    return _Bucket({"region": region}, f"https://s3.{region}.amazonaws.com/{bucket}/")


def _no_such_bucket(bucket: str, *, has_entry: bool) -> DataDefect:
    """A client reads ``s3://`` as Amazon S3, unless an entry names another service."""
    why = (
        "its storage:schemes entry has the type aws-s3"
        if has_entry
        else "no storage:schemes entry names another service for it"
    )
    return DataDefect(
        DAT_STORAGE_SCHEME,
        Severity.WARNING,
        f"partition:glob: the Amazon S3 endpoint has no bucket '{bucket}', and {why}",
        "",
        json_pointer=json_pointer("partition:glob"),
        fix_hint="if the bucket is on another S3-compatible service, or in AWS China, give"
        " storage:schemes the entry"
        f' {{"type": "custom-s3", "platform": "<https URL of the service>", "bucket": "{bucket}"}};'
        " if it is in AWS GovCloud, give an aws-s3 entry its region; otherwise correct the name",
    )


def _gcs(_entry: dict[str, Any], bucket: str) -> _Bucket | DataDefect:
    return _Bucket({}, f"https://storage.googleapis.com/{bucket}/")


def _azure(entry: dict[str, Any], bucket: str) -> _Bucket | DataDefect:
    """Azure Blob Storage: the container sits under the entry's account."""
    account = entry.get("account")
    if not isinstance(account, str) or not account:
        return _glob_note(Severity.INFO, "not listed: the ms-azure storage scheme names no account")
    return _Bucket({"account_name": account}, f"https://{account}.blob.core.windows.net/{bucket}/")


def _custom_s3(entry: dict[str, Any], bucket: str) -> _Bucket | DataDefect:
    """An S3-compatible service: its endpoint is the expanded ``platform`` template."""
    platform = entry.get("platform")
    fields = {**entry, "bucket": bucket}
    endpoint = _TEMPLATE_FIELD.sub(
        lambda m: str(fields[m[1]]) if fields.get(m[1]) is not None else m[0],
        platform if isinstance(platform, str) else "",
    ).rstrip("/")
    if not is_https_href(endpoint) or _TEMPLATE_FIELD.search(endpoint):
        return _glob_note(
            Severity.INFO,
            f"not listed: the custom-s3 platform {platform!r} does not resolve to an https URL",
        )
    region = entry.get("region")
    config: dict[str, Any] = {"endpoint": endpoint}
    if isinstance(region, str):
        config["region"] = region
    template = split_href(str(platform))
    if template is not None and "{bucket}" in template.netloc:
        config["virtual_hosted_style_request"] = True
        return _Bucket(config, f"{endpoint}/")
    return _Bucket(config, f"{endpoint}/{bucket}/")


# Without a storage:schemes entry, an s3 bucket is Amazon S3 and a gs bucket is
# Google Cloud Storage. "gcs" is rashid's own name; the extension has no type for it.
_DEFAULT_TYPES = {"s3": "aws-s3", "gs": "gcs"}
_ACCESS = {
    ("s3", "aws-s3"): _aws_s3,
    ("s3", "custom-s3"): _custom_s3,
    ("gs", "gcs"): _gcs,
    ("az", "ms-azure"): _azure,
}


def _storage_scheme(
    node: Node, graph: CatalogGraph | None, scheme: str, bucket: str
) -> dict[str, Any] | None:
    """The ``storage:schemes`` entry for ``bucket``, on ``node`` or an ancestor.

    A named bucket wins; for ``az``, a Storage v2 ``ms-azure`` entry with no bucket is the fallback.
    """
    fallback = None
    current: Node | None = node
    while current is not None:
        schemes = current.data.get("storage:schemes")
        entries = schemes.values() if isinstance(schemes, dict) else ()
        for entry in (e for e in entries if isinstance(e, dict)):
            if bucket in (entry.get("bucket"), entry.get("container")):
                return entry
            unnamed = "bucket" not in entry and "container" not in entry
            if fallback is None and scheme == "az" and unnamed and entry.get("type") == "ms-azure":
                fallback = entry
        current = graph.parent_of(current) if graph is not None else None
    return fallback


def _is_cut_off(node: Node, graph: CatalogGraph) -> bool:
    """True when a container above ``node`` was not read or parsed, so its fields are unknown."""
    top, parent = node, graph.parent_of(node)
    while parent is not None:
        if parent.parse_error is not None:
            return True
        top, parent = parent, graph.parent_of(parent)
    return graph.is_below_unread(top.path)


def _evenly_spaced(items: list[_T], count: int) -> list[_T]:
    """``count`` items spread across ``items``, always the first and the last."""
    if len(items) <= count:
        return items
    if count == 1:
        return items[:1]
    picks = sorted({round(i * (len(items) - 1) / (count - 1)) for i in range(count)})
    return [items[i] for i in picks]


def _glob_note(severity: Severity, message: str) -> DataDefect:
    return DataDefect(
        DAT_UNAVAILABLE,
        severity,
        f"partition:glob: {message}",
        "",
        json_pointer=json_pointer("partition:glob"),
    )


def _partition_schema_defects(schemas: list[tuple[str, dict[str, str]]]) -> list[DataDefect]:
    """Every listed partition MUST share the first readable file's schema."""
    if len(schemas) <= 1:
        return []  # nothing to compare
    reference_name, reference = schemas[0]
    defects: list[DataDefect] = []
    for name, schema in schemas[1:]:
        difference = _schema_difference(reference, schema)
        if difference is None:
            continue
        defects.append(
            DataDefect(
                DAT_PARTITION_SCHEMA,
                Severity.ERROR,
                f"partition file '{name}' does not share '{reference_name}'s "
                f"Parquet schema: {difference}",
                "",
                json_pointer=json_pointer("partition:glob"),
            )
        )
    return defects


def _asset_paths(node: Node, reader: AssetReader) -> dict[str, bool]:
    """Local paths the per-asset loop reads, so a wide glob does not fault a file twice.

    The value says whether that loop runs the Parquet checks on the file.
    """
    paths: dict[str, bool] = {}
    for _pointer, _key, asset in assets_of(node):
        href = asset.get("href")
        if not isinstance(href, str) or not href:
            continue
        located = _located(node, href, reader)
        if located is not None and not located.is_remote:
            media_type = asset.get("type")
            parquet = isinstance(media_type, str) and expected_format(media_type) == "parquet"
            checked = parquet and not is_source_asset(asset)
            paths[located.source] = checked or paths.get(located.source, False)
    return paths


def _located(node: Node, href: str, reader: AssetReader) -> Locator | None:
    try:
        return reader.locate(node, href)
    except Exception:  # the asset's own checks report it
        return None


def _schema_difference(reference: dict[str, str], other: dict[str, str]) -> str | None:
    """A one-line description of how two column maps diverge, or None if equal."""
    missing = sorted(set(reference) - set(other))
    extra = sorted(set(other) - set(reference))
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing column(s) {missing}")
        if extra:
            parts.append(f"extra column(s) {extra}")
        return ", ".join(parts)
    for name, expected in reference.items():
        if expected != other[name]:
            return f"column '{name}' is {other[name]}, expected {expected}"
    return None
