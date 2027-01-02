"""Storage, Zarr, and table metadata checks without the geospatial stack."""

from __future__ import annotations

from typing import Any

from rashid_core import _trace
from rashid_core._href import shown_text
from rashid_core._media import is_zarr_store_asset
from rashid_core._stac import (
    asset_refers_to_self,
    assets_of,
    https_alternate,
    is_source_asset,
    roles_of,
    table_declarations,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect
from rashid_core.data.budget import check_within_budget
from rashid_core.data.reader import AssetReader, plan_of
from rashid_core.data.storage import expected_format
from rashid_core.data.zarr import check_zarr
from rashid_core.ids import DAT_COLUMN_DESCRIPTIONS, DAT_UNAVAILABLE
from rashid_core.model import Severity, json_pointer

# Bare columns one defect names before it counts the rest.
_SHOWN = 5


def check_node(
    node: Node, reader: AssetReader, graph: CatalogGraph | None = None
) -> list[DataDefect]:
    """Verify storage, Zarr assets, and table metadata on one object."""
    defects = check_collection_column_descriptions(node)
    for _pointer, key, asset in assets_of(node):
        href = asset.get("href")
        if not isinstance(href, str) or not href or asset_refers_to_self(node, href, graph):
            continue
        with _trace.span("data.asset"):
            _trace.count("data.assets")
            try:
                check_asset(node, key=key, asset=asset, reader=reader, defects=defects)
            except Exception as exc:  # one odd asset must not hide the others' findings
                defects.append(unchecked(f"asset '{key}'", key, asset_error(exc, asset)))
    return defects


def asset_error(exc: Exception, asset: dict[str, Any]) -> str:
    """What ``exc`` says, without the query of a URL that the asset declares."""
    text = str(exc)
    for url in (asset.get("href"), https_alternate(asset)):
        text = shown_text(text, url) if isinstance(url, str) else text
    return text


def unchecked(subject: str, key: str, reason: str) -> DataDefect:
    """The ``PTL-DAT-000`` warning for one file whose checks raised."""
    message = f"{subject} data validation could not run: {reason}"
    return DataDefect(DAT_UNAVAILABLE, Severity.WARNING, message, key)


def check_asset(
    node: Node,
    *,
    key: str,
    asset: dict[str, Any],
    reader: AssetReader,
    defects: list[DataDefect],
) -> None:
    """Check one asset's bytes, or the metadata inside a Zarr prefix.

    Appends to ``defects``, so a check that raises keeps the findings before it.
    """
    plan = plan_of(reader)
    if is_zarr_store_asset(asset) and not is_source_asset(asset):
        # A prefix has no bytes of its own; read the zarr.json documents inside it.
        if plan is not None:
            plan.cut.discard(node.path)
        defects.extend(check_zarr(node, key=key, asset=asset, reader=reader))
        if plan is not None and node.path in plan.cut:
            plan.cut.remove(node.path)
            plan.withheld.add((node.path, key))
        return
    media_type = asset.get("type")
    expected = expected_format(media_type) if isinstance(media_type, str) else None
    defects.extend(
        check_within_budget(key, asset=asset, expected=expected, node=node, reader=reader)
    )
    if expected == "parquet":
        # Metadata only: an unreachable file still gets this check.
        defects.extend(check_column_descriptions(node, key, asset))


def check_column_descriptions(node: Node, key: str, asset: dict[str, Any]) -> list[DataDefect]:
    """Every ``table:columns`` entry of a data asset has a description (PORTO-FMT-077).

    Presence only, so placeholders pass (PORTO-FMT-079); a mirror whose README notes the gap (PORTO-FMT-078) still warns.
    """
    if "data" not in roles_of(asset):
        return []
    # Every declaration counts: object, properties, and the asset itself.
    columns = [
        column
        for holder in table_declarations(node, asset)
        if isinstance(holder.get("table:columns"), list)
        for column in holder["table:columns"]
    ]
    return _bare_columns(columns, f"asset '{key}'", key)


def check_collection_column_descriptions(node: Node) -> list[DataDefect]:
    """PTL-DAT-020 for the ``table:columns`` a collection declares on itself (PORTO-FMT-046).

    Only for a collection with no data asset; otherwise the per-asset check owns the finding.
    """
    columns = node.data.get("table:columns")
    if node.kind != "collection" or not isinstance(columns, list):
        return []
    if has_data_asset(node):
        return []
    subject = (
        "partitioned collection"
        if isinstance(node.data.get("partition:glob"), str)
        else "collection"
    )
    return _bare_columns(columns, subject, "", json_pointer("table:columns"))


def has_data_asset(node: Node) -> bool:
    """Whether any asset on ``node`` has the ``data`` role."""
    return any("data" in roles_of(asset) for _pointer, _key, asset in assets_of(node))


def _bare_columns(
    columns: list[Any], subject: str, key: str, pointer: str | None = None
) -> list[DataDefect]:
    bare = [
        str(column.get("name", "?"))
        for column in columns
        if isinstance(column, dict)
        and not (isinstance(text := column.get("description"), str) and text.strip())
    ]
    if not bare:
        return []  # also no declaration: PTL-DAT-015 and PTL-DAT-017 own it
    shown = ", ".join(bare[:_SHOWN])
    more = f", and {len(bare) - _SHOWN} more" if len(bare) > _SHOWN else ""
    return [
        DataDefect(
            DAT_COLUMN_DESCRIPTIONS,
            Severity.WARNING,
            f"{subject}: {len(bare)} of {len(columns)} table:columns entries carry "
            f"no description ({shown}{more}). If the dataset is a mirror and the "
            "source has no descriptions, note this in the collection README.",
            key,
            json_pointer=pointer,
        )
    ]
