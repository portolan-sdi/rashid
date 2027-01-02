"""Byte-level checks (``PTL-DAT-001`` to ``021``): does an asset's data match its metadata?

Only :func:`rashid_core.data.default_validator` imports it. Unverifiable checks degrade to INFO; ``rashid_core.registry`` cites the spec.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from functools import partial
from typing import Any

import rasterio

from rashid_core import _trace
from rashid_core._href import shown_url
from rashid_core._media import is_zarr_store_asset
from rashid_core._stac import (
    asset_refers_to_self,
    assets_of,
    is_mirror_asset,
    is_source_asset,
    read_target,
)
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.data._results import DataDefect, DataResults
from rashid_core.data.checks import (
    asset_error,
    check_asset,
    check_collection_column_descriptions,
    unchecked,
)
from rashid_core.data.formats._files import AssetFiles, error_text
from rashid_core.data.formats.columns import DeclaredColumns
from rashid_core.data.formats.geoparquet import (
    check_geoparquet,
    check_tabular,
    check_vector_columns,
    geo_from_parquet,
)
from rashid_core.data.formats.mirror import check_mirror
from rashid_core.data.formats.mirror_layout import check_mirror_layout
from rashid_core.data.formats.partitions import check_partitions
from rashid_core.data.formats.raster import (
    check_base_pixels,
    check_display,
    check_raster,
    geo_from_raster,
)
from rashid_core.data.formats.scan import check_geometries
from rashid_core.data.formats.spatial import (
    Geo,
    Wgs84Bounds,
    bbox_mismatch_message,
    bbox_within,
    check_collection_extent,
    declared_bbox,
    declared_epsg,
    epsg_defect,
    geo_from_pmtiles,
    horizontal_code,
    unreadable_spatial_metadata,
    wgs84_bounds,
)
from rashid_core.data.reader import AssetReader, check_ended
from rashid_core.data.storage import expected_format
from rashid_core.ids import DAT_CONSISTENCY
from rashid_core.model import Severity

# GDAL options for a remote raster (https://gdal.org/en/stable/user/configoptions.html): they cut
# requests, not bytes. Local files keep GDAL's defaults; rasterio sets these per worker thread.
_REMOTE_GDAL = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # No sidecar probes; hides a remote .ovr.
    "VSI_CACHE": "TRUE",  # The reads of one open dataset share its fetched bytes.
    "GDAL_HTTP_MAX_RETRY": "3",  # A throttled 503 would fail a valid COG; GDAL's default is 0.
    "GDAL_HTTP_RETRY_DELAY": "0.5",
}


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Run:
    """What every asset check of one object shares."""

    reader: AssetReader
    graph: CatalogGraph | None
    full_scan: bool


def check_node(
    node: Node,
    reader: AssetReader,
    graph: CatalogGraph | None = None,
    *,
    full_scan: bool = False,
) -> list[DataDefect]:
    """Verify every asset on ``node`` against its declared metadata.

    Without ``graph``, the item-mirror check, which needs the object's children, is skipped.
    """
    run = _Run(reader, graph, full_scan)
    results = DataResults()
    bounds: list[Wgs84Bounds] = []
    extent_complete = True
    columns = DeclaredColumns(node, graph)
    collection, partitions = check_partitions(node, reader, graph, full_scan=full_scan)
    results.extend(collection)
    for found, total in partitions:
        results.extend(found, partition_total=total)
    results.extend(check_collection_column_descriptions(node))
    for _pointer, key, asset in assets_of(node):
        declared = asset.get("href")
        if not isinstance(declared, str) or not declared:
            extent_complete = extent_complete and not _has_bounds(asset)
            continue  # PTL-AST-001 reports a missing href
        if asset_refers_to_self(node, declared, graph):
            continue  # PTL-AST-003 requires both file metadata fields to be absent
        log.debug("data: %s asset %r: %s", node.path, key, shown_url(declared))
        with _trace.span("data.asset"):
            defects: list[DataDefect] = []
            try:
                actual, complete = _check_asset(
                    columns, key=key, asset=asset, run=run, defects=defects
                )
            except Exception as exc:  # one odd asset must not hide the others' findings
                actual, complete = None, not _has_bounds(asset)
                defects.append(unchecked(f"asset '{key}'", key, asset_error(exc, asset)))
            results.extend(defects)
            extent_complete = extent_complete and complete
            if actual is not None:
                bounds.append(actual)
    results.extend(columns.defects())
    results.extend(columns.clashes())
    results.extend(check_collection_extent(node, bounds, complete=extent_complete))
    return results.build()


def _has_bounds(asset: dict[str, Any]) -> bool:
    """Whether the collection extent must cover the asset's own footprint."""
    media_type = asset.get("type")
    return (
        not is_source_asset(asset)
        and isinstance(media_type, str)
        and expected_format(media_type) in {"parquet", "tiff", "pmtiles"}
    )


def _check_asset(
    columns: DeclaredColumns,
    *,
    key: str,
    asset: dict[str, Any],
    run: _Run,
    defects: list[DataDefect],
) -> tuple[Wgs84Bounds | None, bool]:
    """Append the asset's findings; return its bounds, and whether they are all it has."""
    node = columns.node
    # An s3 href is read through its https alternate (PORTO-CORE-087); with
    # none, the bytes are unreachable and validate_data lists the asset.
    href = read_target(asset) or asset["href"]
    _trace.count("data.assets")
    check_asset(node, key=key, asset=asset, reader=run.reader, defects=defects)
    media_type = asset.get("type")
    expected = expected_format(media_type) if isinstance(media_type, str) else None
    if is_zarr_store_asset(asset) and not is_source_asset(asset):
        return None, True

    located = run.reader.locate(node, href)
    if located is None or is_source_asset(asset):
        # PORTO-FMT-045: format rules bind the catalog's cloud-native assets, not a source asset,
        # which may be a Shapefile. Its checksum, size, and format are still verified above.
        return None, not _has_bounds(asset)
    bounds = None
    complete = True
    ask = partial(check_ended, run.reader)
    gdal_env = rasterio.Env(**_REMOTE_GDAL) if located.is_remote else contextlib.nullcontext()
    with gdal_env, AssetFiles(located) as files:
        if is_mirror_asset(asset):
            # An item mirror must reproduce its items (PORTO-FMT-042), then takes the GeoParquet
            # checks below (PORTO-FMT-043); the tabular SHOULDs skip it (no 'data' role).
            defects.extend(check_mirror(node, key, files, run.graph))
            defects.extend(check_mirror_layout(node, key, files, run.graph))
        if expected == "tiff":
            defects.extend(check_raster(key, asset, located, files))
            defects.extend(check_display(node, key, asset, files))
            if run.full_scan:
                defects.extend(check_base_pixels(key, files, check_ended=ask))
        if expected == "parquet":
            defects.extend(check_geoparquet(key, files))
            defects.extend(check_tabular(node, key, asset, files))
            defects.extend(check_vector_columns(node, key, asset, files))
            columns.add(key, asset, files)
        if expected in {"parquet", "tiff", "pmtiles"}:
            consistency, bounds, complete = _check_consistency(
                node, key=key, asset=asset, expected=expected, files=files
            )
            defects.extend(consistency)
        if expected == "parquet" and run.full_scan:
            found = check_geometries(node, key, files, subject=f"asset '{key}'", check_ended=ask)
            defects.extend(found)
    return bounds, complete


def _check_consistency(
    node: Node,
    *,
    key: str,
    asset: dict[str, Any],
    expected: str,
    files: AssetFiles,
) -> tuple[list[DataDefect], Wgs84Bounds | None, bool]:
    try:
        geo = _extract_geo(expected, files)
    except Exception as exc:  # unreadable header is advisory, not fatal
        return [unreadable_spatial_metadata(key, error_text(exc, files))], None, False
    if geo is None:
        return [], None, expected == "parquet"

    defects: list[DataDefect] = []
    # A PMTiles header gives its bounds in degrees, not the CRS of the tiles.
    if expected != "pmtiles" and geo.epsg is not None:
        for claim in declared_epsg(node, asset):
            if claim.value != geo.epsg and claim.value != horizontal_code(geo):
                defects.append(epsg_defect(node, key, claim, geo.epsg))
                break

    bbox_claim = declared_bbox(node)
    bounds = wgs84_bounds(geo)
    if (
        node.kind != "collection"
        and bbox_claim is not None
        and bounds is not None
        and not bbox_within(bbox_claim, bounds)
    ):
        message = bbox_mismatch_message(key, bbox_claim, bounds, geo.epsg)
        defects.append(DataDefect(DAT_CONSISTENCY, Severity.WARNING, message, key))
    return defects, bounds, bounds is not None


# --- spatial extraction ----------------------------------------------------


def _extract_geo(expected: str, files: AssetFiles) -> Geo | None:
    if expected == "parquet":
        return geo_from_parquet(files)
    if expected == "tiff":
        return geo_from_raster(files)
    if expected == "pmtiles":
        return geo_from_pmtiles(files.located)
    return None
