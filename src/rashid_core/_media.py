"""Media types and asset format intent."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any, Literal
from urllib.parse import unquote

from rashid_core._href import split_href
from rashid_core._stac import assets_of, is_source_asset, roles_of
from rashid_core.catalog import Node

PMTILES_MEDIA_TYPE = "application/vnd.pmtiles"
PARQUET_MEDIA_TYPE = "application/vnd.apache.parquet"
STYLE_MEDIA_TYPE = "application/vnd.mapbox.style+json"
COPC_MEDIA_TYPE = "application/vnd.laszip+copc"
# incubating/zarr.md, Access: a Zarr store asset has this media type with a version parameter,
# and MAY add more such as `profile=multiscales`. PTL-ZAR-004 judges the whole declaration.
ZARR_MEDIA_TYPE = "application/vnd.zarr"
# The filename suffix a Zarr store has, with or without a trailing slash.
ZARR_SUFFIX = ".zarr"
# Icechunk is its own format, not a Zarr store unless served as plain Zarr v3 under a Zarr media
# type, so the word is refused wherever "zarr" is matched loosely.
_ICECHUNK_MARKER = "icechunk"
# Media types that say nothing about the format, so an href may speak instead.
_UNTYPED = frozenset({"", "application/octet-stream", "binary/octet-stream"})
# core.md, Assets: Portolan raster data is COG, declared with this media type.
# A plain GeoTIFF may appear only as an upstream source, not as primary data.
COG_MEDIA_TYPE = "image/tiff; application=geotiff; profile=cloud-optimized"
_TIFF_MEDIA_TYPE = "image/tiff"
_COG_PARAMETERS = {"application=geotiff", "profile=cloud-optimized"}
# Filename suffixes of a raster scene; public because scene files are also counted off the
# directory listing, where no asset declares a media type.
TIFF_SUFFIXES = (".tif", ".tiff")


def media_type_essence(value: object) -> str | None:
    """A media type without its parameters, lowercased: ``text/html; charset=utf-8`` is ``text/html``."""
    if not isinstance(value, str):
        return None
    return value.split(";", 1)[0].strip().casefold()


def is_tiff_media_type(
    value: object, *, policy: Literal["base-type", "prefix", "literal-prefix"] = "base-type"
) -> bool:
    """TIFF intent under the metadata, byte-probe, or spatial-media policy.

    Metadata: normalized base type. Byte probe: case-blind prefix. Spatial media: literal prefix.
    """
    if not isinstance(value, str):
        return False
    if policy == "literal-prefix":
        return value.startswith(_TIFF_MEDIA_TYPE)
    if policy == "prefix":
        return value.lower().startswith(_TIFF_MEDIA_TYPE)
    return value.split(";", 1)[0].strip().lower() == _TIFF_MEDIA_TYPE


def media_parameters(value: str) -> dict[str, str]:
    """The parameters of a media type, lowercased, order and spacing ignored."""
    parameters: dict[str, str] = {}
    for part in value.split(";")[1:]:
        name, separator, raw = part.partition("=")
        if separator:
            parameters[name.strip().lower()] = raw.strip().strip('"').lower()
    return parameters


def media_base_type(value: object) -> str:
    """A media type's base type, lowercased and trimmed; empty when there is none."""
    if not isinstance(value, str):
        return ""
    return value.split(";", 1)[0].strip().lower()


# Names that servers use for one format, beside the JSON, XML, and plain-text families.
_SAME_FORMAT = (
    frozenset({PARQUET_MEDIA_TYPE, "application/parquet", "application/x-parquet"}),
    frozenset({"application/zip", "application/x-zip", "application/x-zip-compressed"}),
    frozenset({"application/gzip", "application/x-gzip"}),
    frozenset({"image/jpeg", "image/jpg"}),
    frozenset({_TIFF_MEDIA_TYPE, "image/tif"}),
    frozenset({"image/png", "image/x-png"}),
    frozenset({"text/csv", "application/csv"}),
    frozenset({"text/markdown", "text/x-markdown"}),
)


def _structured_syntax(base: str) -> str | None:
    """``json`` or ``xml`` for a base type of that syntax, by its name or its ``+`` suffix."""
    syntax = base.rpartition("/")[2].rpartition("+")[2]
    return syntax if syntax in ("json", "xml") else None


def names_a_format(value: object) -> bool:
    """Whether a media type says more than that the file holds bytes."""
    return media_base_type(value) not in _UNTYPED


def serves_declared_type(declared: object, served: str) -> bool:
    """Whether a Content-Type names the declared format; parameters such as the charset do not count.

    True as well when either side names no format. ``text/plain`` shows any text file as its text.
    """
    wanted, given = media_base_type(declared), media_base_type(served)
    if wanted in _UNTYPED or not given or wanted == given:
        return True
    if given == "text/plain" and wanted.startswith("text/"):
        return True
    if given == "application/xhtml+xml":  # a page, and no other XML format
        return wanted.endswith("/xml")
    family = _structured_syntax(wanted)
    if family is not None and family == _structured_syntax(given):
        return True
    return any({wanted, given} <= names for names in _SAME_FORMAT)


# The type of each filename suffix that stands for one format.
_SUFFIX_TYPES = {
    ".md": "text/markdown",
    ".json": "application/json",
    ".geojson": "application/geo+json",
    ".csv": "text/csv",
    ".parquet": PARQUET_MEDIA_TYPE,
    ".pmtiles": PMTILES_MEDIA_TYPE,
    ".tif": _TIFF_MEDIA_TYPE,
    ".tiff": _TIFF_MEDIA_TYPE,
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def suffix_media_type(href: str) -> str | None:
    """The type that the filename suffix of ``href`` stands for; None when it stands for none.

    A query can choose what the server sends, so its href has no suffix.
    """
    parsed = split_href(href)
    if parsed is None or parsed.scheme == "data" or "?" in href.partition("#")[0]:
        return None
    name = unquote(parsed.path.rpartition("/")[2])
    # An escaped slash at the end names a directory, as a plain one does.
    return None if name.endswith("/") else _SUFFIX_TYPES.get(PurePosixPath(name).suffix.lower())


def names_a_zarr_store(value: object) -> bool:
    """Whether a media type names a Zarr store, however it is spelled (Icechunk excluded).

    Loose spellings such as ``application/x-zarr`` count, so ``PTL-ZAR-004`` can report them.
    """
    base = media_base_type(value)
    return "zarr" in base and _ICECHUNK_MARKER not in base


def is_zarr_store_asset(asset: dict[str, Any]) -> bool:
    """Whether a non-``source`` asset publishes a Zarr store, so the profile's rules bind it.

    A named format decides; with no type or only bytes, a ``data`` asset at a ``.zarr`` href is one.
    """
    media_type = asset.get("type")
    if names_a_zarr_store(media_type):
        return True
    if is_source_asset(asset) or "data" not in roles_of(asset):
        return False
    if media_base_type(media_type) not in _UNTYPED:
        return False
    href = asset.get("href")
    parsed = split_href(href) if isinstance(href, str) else None
    return parsed is not None and parsed.path.rstrip("/").lower().endswith(ZARR_SUFFIX)


def is_cog_media_type(value: object) -> bool:
    """True when a media type names a cloud-optimized GeoTIFF.

    Needs the TIFF base type and both required parameters, in any order, case, or spacing.
    """
    if not isinstance(value, str):
        return False
    parts = [part.strip().lower() for part in value.split(";")]
    return bool(parts) and parts[0] == _TIFF_MEDIA_TYPE and _COG_PARAMETERS.issubset(parts[1:])


def is_partial_read_media_type(value: object) -> bool:
    """Whether clients read a file of this media type by byte range.

    core.md, Data Storage lists COG, Parquet, PMTiles, and COPC.
    """
    return is_cog_media_type(value) or value in (
        PARQUET_MEDIA_TYPE,
        PMTILES_MEDIA_TYPE,
        COPC_MEDIA_TYPE,
    )


# Files that a git-backed catalog keeps out of git, as the .gitignore of portolan-catalog-template does.
_DATA_MEDIA_TYPES = frozenset(
    {
        PARQUET_MEDIA_TYPE,
        PMTILES_MEDIA_TYPE,
        COPC_MEDIA_TYPE,
        _TIFF_MEDIA_TYPE,
        "application/vnd.las",
        "application/vnd.laszip",
        "application/geopackage+sqlite3",
        "application/geo+json-seq",
        "application/vnd.shp",
        "application/zip",
        "application/x-zip-compressed",
    }
)
_DATA_SUFFIXES = (
    *TIFF_SUFFIXES,
    *(".parquet", ".pmtiles", ".laz", ".geojsonl", ".gpkg", ".shp", ".zip"),
)


def is_data_link(link: dict[str, Any], path: PurePosixPath) -> bool:
    """Whether a link to ``path`` names a data file, by media type, else by file name."""
    base = media_base_type(link.get("type"))
    names = next((same for same in _SAME_FORMAT if base in same), {base})
    if names & _DATA_MEDIA_TYPES or "zarr" in base or link.get("rel") == "pmtiles":
        return True
    if any(part.lower().endswith(ZARR_SUFFIX) for part in path.parts):
        return True
    return base in _UNTYPED and path.name.lower().endswith(_DATA_SUFFIXES)


def is_raster_data_asset(asset: dict[str, Any]) -> bool:
    """Whether an asset declares primary raster intent: the data role plus a TIFF type or href.

    It ignores COG correctness, so a bad media type cannot hide the findings it should trigger.
    """
    if "data" not in roles_of(asset) or is_source_asset(asset):
        return False
    if is_tiff_media_type(asset.get("type")):
        return True
    href = asset.get("href")
    if not isinstance(href, str):
        return False
    parsed = split_href(href)
    if parsed is None or parsed.scheme == "data":  # a data URL holds the file, and no name
        return False
    return unquote(parsed.path).lower().endswith(TIFF_SUFFIXES)


def is_overview_asset(asset: dict[str, Any]) -> bool:
    """formats.md, Raster: an overview is a COG with the visual and overview roles.

    The ``overview`` role alone is STAC's generic preview image, often a PNG.
    """
    return {"visual", "overview"} <= set(roles_of(asset)) and is_cog_media_type(asset.get("type"))


def has_cog(node: Node) -> bool:
    """Whether any asset declares a COG, regardless of its roles or href."""
    return any(is_cog_media_type(asset.get("type")) for _pointer, _key, asset in assets_of(node))


def is_pmtiles_asset(asset: dict[str, Any]) -> bool:
    """Identify PMTiles by media type or href, including URL query strings."""
    href = asset.get("href")
    parsed = split_href(href) if isinstance(href, str) else None
    return asset.get("type") == PMTILES_MEDIA_TYPE or (
        parsed is not None and parsed.path.lower().endswith(".pmtiles")
    )
