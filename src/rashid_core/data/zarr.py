"""Incubating Zarr profile checks (``specs/incubating/zarr.md``), all capped at WARNING.

They read ``zarr.json`` metadata only, through the AssetReader; conventions match by UUID, not name.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import posixpath
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any, TypeGuard
from urllib.parse import unquote

from rashid_core import _json, _store, _trace
from rashid_core._href import shown_text, shown_url, store_member_href
from rashid_core._media import ZARR_MEDIA_TYPE, media_base_type, media_parameters
from rashid_core._stac import is_integer, read_target
from rashid_core.catalog import Node
from rashid_core.data._results import DataDefect
from rashid_core.data.reader import AssetReader
from rashid_core.ids import (
    ZAR_ASSET,
    ZAR_AXIS_ORDER,
    ZAR_CHUNK_SIZE,
    ZAR_CODECS,
    ZAR_CONVENTIONS,
    ZAR_CRS,
    ZAR_DISPLAY_RANGE,
    ZAR_LAYOUT_FIELDS,
    ZAR_LEVEL_STEP,
    ZAR_NODATA,
    ZAR_NONSPATIAL_CHUNK,
    ZAR_PYRAMID,
    ZAR_READ_AMPLIFICATION,
    ZAR_ROW_MAJOR,
    ZAR_SHAPE,
    ZAR_SHARD_SPAN,
    ZAR_STORE_VERSION,
    ZAR_TRANSFORM,
    ZAR_VARIABLES,
)
from rashid_core.model import Severity, json_pointer

log = logging.getLogger(__name__)

#: The Zarr version the profile accepts.
ZARR_FORMAT = 3

#: The media-type parameter that names it.
ZARR_VERSION_PARAMETER = "3"

#: Convention identity, UUID first then name. The UUID "MUST NOT change across versions", while
#: schema and spec URLs carry the version tag, so the UUID is the stable key.
SPATIAL_CONVENTION = ("689b58e2-cf7b-45e0-9fff-9cfc0883d6b4", "spatial")
PROJ_CONVENTION = ("f17cb550-5864-4468-aeb7-f3180cfb622f", "proj")
MULTISCALES_CONVENTION = ("d35379db-88df-4056-af3a-620245f8e347", "multiscales")

#: incubating/zarr.md, Codecs: the codecs with a JavaScript implementation.
JS_CODECS = frozenset(
    {
        "blosc",
        "lz4",
        "zstd",
        "gzip",
        "zlib",
        "numcodecs.shuffle",
        "numcodecs.delta",
        "scale_offset",
        "transpose",
        "bytes",
        "crc32c",
        "sharding_indexed",
    }
)

#: incubating/zarr.md, Overviews: the chunk count a level may cover its extent in.
COARSEST_CHUNKS = 4

#: incubating/zarr.md, Chunking: the read amplification ceiling, and the
#: sample range a chunk should span on X and Y.
MAX_READ_FACTOR = 8
MIN_CHUNK_SAMPLES = 256
MAX_CHUNK_SAMPLES = 1024

#: Metadata documents read per store, and bytes per document. Without consolidated metadata a store
#: costs a request per node, so the caps stop one asset from costing thousands of requests.
_MAX_DOCUMENTS = 64
_MAX_BYTES = 8 << 20
_MAX_DEPTH = 8

#: Names that mark the Y and X axes when no ``spatial:dimensions`` names them, so the grid rules
#: still have a subject; PTL-ZAR-002 reports the missing declaration.
_Y_NAMES = frozenset({"y", "lat", "latitude", "northing"})
_X_NAMES = frozenset({"x", "lon", "long", "longitude", "easting"})

#: Array names that mark a grid-mapping array. Axis names are absent: an array named after one of
#: its own dimensions is that dimension's coordinate, and real stores publish a data variable ``z``.
_COORDINATE_NAMES = frozenset({"spatial_ref", "spatial_reference", "crs", "grid_mapping"})

#: Dimension names that mark a band axis, for the display-range exemption.
_BAND_NAMES = frozenset({"band", "bands", "channel", "channels", "rgb", "rgba"})

#: Bands that make an 8-bit array a set of display values, and the band count
#: whose fourth position the profile reads as an alpha channel.
_DISPLAY_BANDS = 3
_ALPHA_BANDS = 4

#: 8-bit sample types, for the same exemption.
_EIGHT_BIT = frozenset({"uint8", "int8"})


@dataclass(frozen=True)
class _Meta:
    """One Zarr node's metadata document, with its path inside the store."""

    path: str
    data: dict[str, Any]

    @property
    def attributes(self) -> dict[str, Any]:
        raw = self.data.get("attributes")
        return raw if isinstance(raw, dict) else {}

    @property
    def is_array(self) -> bool:
        return self.data.get("node_type") == "array"

    @property
    def name(self) -> str:
        """The node's own name, without the path that leads to it."""
        return self.path.rsplit("/", 1)[-1]

    @property
    def subject(self) -> str:
        """How a finding names this node; an asset href may name the root itself."""
        return f"array '{self.path}'" if self.path else "the root array"

    @property
    def named(self) -> bool:
        """Whether the array declares ``dimension_names`` at all; v3 makes it optional."""
        return isinstance(self.data.get("dimension_names"), list)

    @property
    def dimensions(self) -> list[str]:
        """The dimension names, or one placeholder per axis when none are declared."""
        raw = self.data.get("dimension_names")
        if isinstance(raw, list):
            return [name if isinstance(name, str) else "" for name in raw]
        return [f"dim_{index}" for index in range(len(_shape(self)))]


@dataclass(frozen=True)
class _Fault:
    """One check's complaint about one array, before collapsing to a defect."""

    rule_id: str
    severity: Severity
    message: str


# The root documents of a Zarr v2 store, which has no zarr.json.
_V2_MARKERS = (".zgroup", ".zarray", ".zmetadata")


class _Store:
    """The metadata documents of one store, read once each and cached.

    ``unreadable`` says why the root failed; a 404 ``root_status`` means no ``zarr.json`` (Zarr v2).
    """

    def __init__(self, node: Node, href: str, reader: AssetReader) -> None:
        self._node = node
        self._href = href
        self._reader = reader
        self._cache: dict[str, _Meta | None] = {}
        self._fetched: set[str] = set()
        self._budget = _MAX_DOCUMENTS
        self.unreadable: str | None = None
        self.root_status: int | None = None
        self.exhausted = False
        self.cut = False  # a document was longer than the rest of the download budget
        self.failed = False  # a read gave no answer, so a node can exist that rashid did not find

    def read(self, path: str) -> _Meta | None:
        """The node at ``path``, from consolidated metadata or its own document."""
        if path in self._cache:
            return self._cache[path]
        budget = self._budget
        meta = self._fetch(path)
        if self._budget < budget:  # a path that was not asked for takes memory and says nothing
            self._cache[path] = meta
        if meta is not None:
            self._absorb(meta, 0)
        return meta

    def unread(self, path: str) -> bool:
        """Whether ``path`` went unread because the document or download budget ran out.

        Tells "the group says nothing" (a defect) from "rashid never asked" (rashid's limit).
        """
        return self.exhausted and self._cache.get(path) is None

    def _fetch(self, path: str) -> _Meta | None:
        if not _is_member_path(path):
            return None
        if self._budget <= 0:
            log.debug("zarr: %s: metadata budget spent before %r", shown_url(self._href), path)
            self.exhausted = True
            return None
        self._budget -= 1
        member = store_member_href(self._href, f"{path}/zarr.json" if path else "zarr.json")
        data: Any = None
        try:
            stream = self._reader.stream(self._node, member)
            if stream is not None:
                _trace.count("zarr.metadata_reads")
                data = _json.loads(_read_capped(stream))
        except (OSError, ValueError, RecursionError) as exc:
            # rashid_core._store raises an OSError that carries the HTTP status it
            # read; a local read raises one that does not.
            status = getattr(exc, "status", None)
            reason = shown_text(str(exc), member)
            if isinstance(exc, _store.TooLargeError):
                self.exhausted = self.cut = True
                self._budget = 0
                reason = "a full read would pass the download budget"
            self.failed = self.failed or status != HTTPStatus.NOT_FOUND
            self._note(path, reason, status)
            return None
        if stream is None:
            if not path and self._local_v2():
                # The local answer a remote host gives as a 404: no zarr.json here.
                self._note(path, "the store root holds no zarr.json", 404)
            else:
                self._note(path, "the store is not reachable from this catalog")
            return None
        if not isinstance(data, dict):
            self.failed = True
            self._note(path, "zarr.json is not a JSON object")
            return None
        self._fetched.add(path)
        return _Meta(path, data)

    def _local_v2(self) -> bool:
        """Whether the store is a local directory holding Zarr v2 metadata."""
        for marker in _V2_MARKERS:
            located = self._reader.locate(self._node, store_member_href(self._href, marker))
            if located is not None and not located.is_remote:
                return True
        return False

    def _note(self, path: str, reason: str, status: int | None = None) -> None:
        if path or self.unreadable is not None:
            return
        self.unreadable = reason
        self.root_status = status

    def _absorb(self, meta: _Meta, depth: int) -> None:
        """Cache every descendant that ``meta``'s consolidated metadata names."""
        if depth >= _MAX_DEPTH:
            return
        for child in _listed_members(meta):
            if child.path in self._cache:
                continue
            self._cache[child.path] = child
            self._absorb(child, depth + 1)

    def confirms(self, paths: Iterable[str]) -> bool:
        """Whether the own documents of these nodes, and of the groups above, give what rashid read.

        False without a read when the document budget does not cover them all.
        """
        needed: set[str] = set()
        for path in paths:
            needed.update((path, *_ancestors(path)))
            if len(needed) > _MAX_DOCUMENTS:
                return False
        listed = sorted(needed - self._fetched)
        return len(listed) <= self._budget and all(map(self._is_current, listed))

    def _is_current(self, path: str) -> bool:
        if path in self._cache and self._cache[path] is None:
            return False  # already tried
        own = self._fetch(path)
        if own is not None and own.is_array and path not in self._cache:
            return False  # its shape was not compared
        listed = self._cache.setdefault(path, own)
        if listed is None or own is None or (own.is_array and _rank(own) is None):
            return False
        if len(_listing(own)) > len(self._cache):
            return (
                False  # it lists a node that rashid does not know; the paths can take much memory
            )
        fields = ("node_type", "shape", "dimension_names", "attributes")
        members = {child.path for child in _listed_members(own)}
        return (
            all(own.data.get(field) == listed.data.get(field) for field in fields)
            and len(members) == len(_listing(own))
            and members <= self._cache.keys()
        )

    def holds_unlisted(self, path: str) -> bool:
        """Whether a local group holds an array that rashid did not find. A host lists nothing."""
        if not _is_member_path(path):
            return True
        marker = store_member_href(self._href, f"{path}/zarr.json" if path else "zarr.json")
        try:
            located = self._reader.locate(self._node, marker)
        except OSError:
            return True
        if located is None or located.is_remote:
            return False
        prefix = unquote(f"{path}/" if path else "")
        found = {unquote(meta.path) for meta in self.known()}  # an href encodes the name on disk
        members = Path(located.source).parent.glob("*/zarr.json")
        return any(f"{prefix}{member.parent.name}" not in found for member in members)

    def known(self) -> list[_Meta]:
        """Every node read so far, in path order."""
        return [meta for _path, meta in sorted(self._cache.items()) if meta is not None]


def _is_member_path(path: str) -> bool:
    """Whether an href with ``path`` stays in the store; the names come from the store itself."""
    decoded = unquote(path)  # an encoded delimiter is part of a name
    return not ({"?", "#"} & set(path) or "\\" in decoded or ".." in decoded.split("/"))


def _listing(meta: _Meta) -> dict[str, Any]:
    consolidated = meta.data.get("consolidated_metadata")
    members = consolidated.get("metadata") if isinstance(consolidated, dict) else None
    return members if isinstance(members, dict) else {}


def _listed_members(meta: _Meta) -> list[_Meta]:
    """The nodes that ``meta``'s own consolidated metadata lists."""
    return [
        _Meta(f"{meta.path}/{name}" if meta.path else name, child)
        for name, child in _listing(meta).items()
        if isinstance(child, dict)
    ]


def _read_capped(stream: Iterator[bytes]) -> bytes:
    """The document's bytes, refusing one larger than ``_MAX_BYTES``."""
    chunks: list[bytes] = []
    total = 0
    try:
        for chunk in stream:
            total += len(chunk)
            if total > _MAX_BYTES:
                raise OSError(f"zarr.json exceeds {_MAX_BYTES} bytes")
            chunks.append(chunk)
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()
    return b"".join(chunks)


# --- store shape -----------------------------------------------------------


@dataclass(frozen=True)
class _Level:
    """One resolution level: its layout entry, its group, and the arrays under it.

    ``variables`` is the subset of ``arrays`` that carries data; checks read ``variables``.
    """

    entry: dict[str, Any]
    path: str
    arrays: tuple[_Meta, ...] = ()
    variables: tuple[_Meta, ...] = ()

    @property
    def extent(self) -> tuple[int, int] | None:
        return _int_pair(self.entry.get("spatial:shape"))


def _layout(root: _Meta) -> list[dict[str, Any]]:
    """The multiscales layout entries declared on the store root.

    Only ``multiscales.layout`` counts, not a legacy ``datasets`` list; asset-less entries stay.
    """
    multiscales = root.attributes.get("multiscales")
    raw = multiscales.get("layout") if isinstance(multiscales, dict) else None
    if not isinstance(raw, list):
        return []
    return [entry for entry in raw if isinstance(entry, dict)]


def _layout_path(entry: dict[str, Any]) -> str | None:
    """The group an entry names, as consolidated metadata spells it; None when it names none."""
    asset = entry.get("asset")
    if not isinstance(asset, str) or not asset.strip("/"):
        return None
    return posixpath.normpath(asset.strip("/"))


def _variable_names(asset: dict[str, Any], declarations: list[dict[str, Any]]) -> list[str]:
    """Variable names the STAC object declares, for discovering arrays by name.

    ``cube:variables`` keys and ``bands`` names; ``reflectance[band=blue]`` yields ``reflectance``.
    """
    names: list[str] = []
    for holder in declarations:
        variables = holder.get("cube:variables")
        if isinstance(variables, dict):
            names.extend(name for name in variables if isinstance(name, str))
    for band in _bands(asset):
        name = band.get("name")
        if isinstance(name, str) and name:
            names.append(name.split("[", 1)[0])
    # A name is a member of the store, so it may not leave it: "/" would make
    # the member href absolute, and "." or ".." would walk out of the prefix.
    return list(
        dict.fromkeys(
            name for name in names if name and "/" not in name and name not in {".", ".."}
        )
    )


def _discover(
    store: _Store, root: _Meta, names: list[str], declarations: list[dict[str, Any]]
) -> list[_Level]:
    """The store's levels, finest first, with the arrays and variables under each.

    Arrays come from consolidated metadata, else one read per declared variable name per level.
    """
    entries = _layout(root)
    paths = [_layout_path(entry) for entry in entries] or [""]
    for path in paths:
        if path is None or store.read(path) is None:
            continue
        for name in names:
            store.read(f"{path}/{name}" if path else name)
    known = store.known()
    levels = []
    for entry, path in zip(entries or [{}], paths, strict=True):
        arrays = () if path is None else tuple(_arrays_under(known, path))
        level = _Level(entry, path or "", arrays)
        levels.append(
            _Level(entry, level.path, arrays, tuple(_data_variables(store, level, declarations)))
        )
    return sorted(levels, key=_level_rank, reverse=True)


def _arrays_under(known: list[_Meta], path: str) -> Iterator[_Meta]:
    return (meta for meta in _members(known, path) if meta.is_array)


def _members(known: list[_Meta], path: str) -> Iterator[_Meta]:
    """The nodes directly under the group ``path``, or every node for the root."""
    prefix = f"{path}/" if path else ""
    for meta in known:
        if not meta.path.startswith(prefix):
            continue
        if path and "/" in meta.path[len(prefix) :]:
            continue  # a deeper level's node, not this one's
        yield meta


def _level_rank(level: _Level) -> int:
    """How fine a level is, in samples, for ordering finest to coarsest.

    From the layout entry's ``spatial:shape``, else measured from the arrays.
    """
    extent = level.extent
    if extent is not None:
        return extent[0] * extent[1]
    shapes = [
        _spatial_shape(array, axes) for array in level.variables if (axes := _any_axes(array))
    ]
    return max((shape[0] * shape[1] for shape in shapes if shape is not None), default=0)


# --- metadata accessors ----------------------------------------------------


def _numbers(value: object, count: int) -> list[float] | None:
    """``count`` finite numbers, or None.

    JSON can yield ``inf`` (``1e999``) or ``nan``, and ``int(inf)`` raises, so both are refused.
    """
    if not isinstance(value, list) or len(value) != count:
        return None
    if any(isinstance(item, bool) or not isinstance(item, int | float) for item in value):
        return None
    if any(not math.isfinite(item) for item in value):
        return None
    return [float(item) for item in value]


def _int_pair(value: object) -> tuple[int, int] | None:
    pair = _numbers(value, 2)
    if pair is None or any(item <= 0 or item != int(item) for item in pair):
        return None
    return (int(pair[0]), int(pair[1]))


def _ancestors(path: str) -> Iterator[str]:
    """The nearest ancestor group paths of ``path``, then the root."""
    remaining = path
    for _ in range(min(path.count("/"), _MAX_DOCUMENTS)):  # no more can be read
        remaining = remaining.rpartition("/")[0]
        yield remaining
    yield ""


def _inherited(store: _Store, array: _Meta, key: str, entry: dict[str, Any]) -> Any:
    """A ``spatial:`` value for ``array``: its own, its level's, then a group's.

    A group value covers direct children only; ``spatial:dimensions`` walks every ancestor.
    """
    if key in array.attributes:
        return array.attributes[key]
    if key in entry:
        return entry[key]
    chain = _ancestors(array.path) if key == "spatial:dimensions" else [_parent(array.path)]
    for ancestor in chain:
        group = store.read(ancestor)
        if group is not None and key in group.attributes:
            return group.attributes[key]
    return None


def _parent(path: str) -> str:
    """The path of the group that holds ``path``; the root holds itself."""
    return next(_ancestors(path))


def _proj_value(store: _Store, array: _Meta, key: str) -> Any:
    """A ``proj:`` value for ``array``: its own, else its direct parent group's.

    The proj convention inherits from a group to its direct child arrays only.
    """
    if key in array.attributes:
        return array.attributes[key]
    group = store.read(_parent(array.path))
    return group.attributes.get(key) if group is not None else None


def _declared_axes(store: _Store, array: _Meta, entry: dict[str, Any]) -> tuple[str, str] | None:
    """The Y and X dimension names ``spatial:dimensions`` gives, when it matches.

    A repeated name resolves nothing; PTL-ZAR-002 reports it as malformed.
    """
    raw = _inherited(store, array, "spatial:dimensions", entry)
    if not _two_dimension_names(raw):
        return None
    dimensions = array.dimensions
    if raw[0] not in dimensions or raw[1] not in dimensions:
        return None
    return (raw[0], raw[1])


def _two_dimension_names(raw: object) -> TypeGuard[list[str]]:
    """Whether a value is two distinct dimension names, as the convention requires."""
    match raw:
        case [str() as first, str() as second] if isinstance(raw, list):
            return bool(first) and bool(second) and first != second
        case _:
            return False


def _guessed_axes(array: _Meta) -> tuple[str, str] | None:
    """The Y and X dimension names read off well-known spellings."""
    dimensions = array.dimensions
    y = next((name for name in dimensions if name.lower() in _Y_NAMES), None)
    x = next((name for name in dimensions if name.lower() in _X_NAMES), None)
    return (y, x) if y is not None and x is not None and y != x else None


def _is_ambiguous(
    store: _Store, array: _Meta, entry: dict[str, Any], axes: tuple[str, str]
) -> bool:
    """Whether another dimension can also be the Y axis, or the X axis, by its name."""
    if any(array.dimensions.count(axis) != 1 for axis in axes):
        return True
    if _declared_axes(store, array, entry) is not None:
        return False
    names = [name.lower() for name in array.dimensions]
    return any(sum(name in known for name in names) > 1 for known in (_Y_NAMES, _X_NAMES))


def _is_coordinate(store: _Store, array: _Meta) -> bool:
    """Whether ``array`` describes the grid rather than carrying data on it.

    Any of: an axis-like or own-dimension name, a CF ``coordinates`` mention, or a coordinate type.
    """
    name = array.name
    lowered = name.lower()
    if lowered in _Y_NAMES or lowered in _X_NAMES or lowered in _COORDINATE_NAMES:
        return True
    if name in array.dimensions and array.named:
        return True
    for ancestor in (_parent(array.path), array.path):
        group = store.read(ancestor)
        if group is None:
            continue
        declared = group.attributes.get("coordinates")
        if isinstance(declared, str) and name in declared.split():
            return True
        if isinstance(declared, list) and name in declared:
            return True
    return False


def _data_variables(
    store: _Store, level: _Level, declarations: list[dict[str, Any]]
) -> list[_Meta]:
    """The level's renderable arrays that carry data rather than describe the grid.

    A ``cube:variables`` ``type`` decides (``data`` keeps, others drop); else store metadata does.
    """
    typed = _variable_types(declarations)
    kept = []
    for array in _renderable(store, level):
        declared = typed.get(array.name)
        if declared is not None:
            if declared == "data":
                kept.append(array)
            continue
        if not _is_coordinate(store, array):
            kept.append(array)
    return kept


def _variable_types(declarations: list[dict[str, Any]]) -> dict[str, str]:
    """Variable name -> the ``type`` ``cube:variables`` gives it."""
    types: dict[str, str] = {}
    for holder in declarations:
        variables = holder.get("cube:variables")
        if not isinstance(variables, dict):
            continue
        for name, definition in variables.items():
            declared = definition.get("type") if isinstance(definition, dict) else None
            if isinstance(name, str) and isinstance(declared, str):
                types.setdefault(name, declared)
    return types


def _positional_axes(array: _Meta) -> tuple[str, str] | None:
    """The two trailing axes of an array that names no dimensions at all.

    Zarr v3 makes ``dimension_names`` optional, yet the grid rules bind; PTL-ZAR-006 cannot fail for such an array.
    """
    dimensions = array.dimensions
    if array.named or len(dimensions) <= 1:
        return None
    return (dimensions[-2], dimensions[-1])


def _axes(store: _Store, array: _Meta, entry: dict[str, Any]) -> tuple[str, str] | None:
    return _declared_axes(store, array, entry) or _guessed_axes(array) or _positional_axes(array)


def _renderable(store: _Store, level: _Level) -> list[_Meta]:
    """The level's arrays that carry both spatial dimensions.

    The axis test alone: 2-D ``lat``/``lon`` pass it too, and :func:`_data_variables` filters them.
    """
    return [array for array in level.arrays if _axes(store, array, level.entry) is not None]


def _shape(array: _Meta) -> list[int]:
    raw = array.data.get("shape")
    if not isinstance(raw, list):
        return []
    return [int(item) for item in raw if isinstance(item, int) and not isinstance(item, bool)]


def _rank(array: _Meta) -> int | None:
    """How many axes ``shape`` states; None when it is missing or malformed."""
    raw, sides = array.data.get("shape"), _shape(array)
    usable = isinstance(raw, list) and len(sides) == len(raw) and min(sides, default=0) >= 0
    return len(sides) if usable else None


def _shard_shape(array: _Meta) -> list[int]:
    """The chunk grid's chunk shape: the shard, when the array is sharded."""
    grid = array.data.get("chunk_grid")
    configuration = grid.get("configuration") if isinstance(grid, dict) else None
    raw = configuration.get("chunk_shape") if isinstance(configuration, dict) else None
    if not isinstance(raw, list):
        return []
    return [int(item) for item in raw if isinstance(item, int) and not isinstance(item, bool)]


def _codecs(array: _Meta) -> list[dict[str, Any]]:
    raw = array.data.get("codecs")
    if not isinstance(raw, list):
        return []
    return [codec for codec in raw if isinstance(codec, dict)]


def _sharding(array: _Meta) -> dict[str, Any] | None:
    """The ``sharding_indexed`` codec's configuration, when the array is sharded."""
    for codec in _codecs(array):
        if codec.get("name") == "sharding_indexed":
            configuration = codec.get("configuration")
            return configuration if isinstance(configuration, dict) else {}
    return None


def _chunk_shape(array: _Meta) -> list[int]:
    """The inner chunk shape: the profile's "chunk" for a sharded array."""
    configuration = _sharding(array)
    raw = configuration.get("chunk_shape") if configuration else None
    if isinstance(raw, list):
        inner = [int(i) for i in raw if isinstance(i, int) and not isinstance(i, bool)]
        if inner:
            return inner
    return _shard_shape(array)


def _spatial_shape(array: _Meta, axes: tuple[str, str]) -> tuple[int, int] | None:
    """The array's extent on ``axes``, Y then X."""
    shape = _shape(array)
    dimensions = array.dimensions
    if len(shape) != len(dimensions):
        return None
    return (shape[dimensions.index(axes[0])], shape[dimensions.index(axes[1])])


def _any_axes(array: _Meta) -> tuple[str, str] | None:
    """The array's spatial axes without a store to read a declaration from.

    Ranking a level needs no inherited ``spatial:dimensions``; the layout entry ranks the rest.
    """
    raw = array.attributes.get("spatial:dimensions")
    if _two_dimension_names(raw) and all(name in array.dimensions for name in raw):
        return (raw[0], raw[1])
    return _guessed_axes(array) or _positional_axes(array)


def _codec_names(array: _Meta) -> list[str]:
    """Every codec name in the chain, the sharded inner chain included."""
    names: list[str] = []
    for codec in _codecs(array):
        name = codec.get("name")
        if isinstance(name, str):
            names.append(name)
        configuration = codec.get("configuration")
        inner = configuration.get("codecs") if isinstance(configuration, dict) else None
        for nested in inner if isinstance(inner, list) else []:
            nested_name = nested.get("name") if isinstance(nested, dict) else None
            if isinstance(nested_name, str):
                names.append(nested_name)
    return names


def _transposes(array: _Meta) -> list[list[int]]:
    """Every ``transpose`` codec order in the chain."""
    orders: list[list[int]] = []
    for codec in _codecs(array):
        configuration = codec.get("configuration")
        nested = configuration.get("codecs") if isinstance(configuration, dict) else None
        chain = (
            [codec, *(c for c in nested if isinstance(c, dict))]
            if isinstance(nested, list)
            else [codec]
        )
        for member in chain:
            if member.get("name") != "transpose":
                continue
            member_config = member.get("configuration")
            order = member_config.get("order") if isinstance(member_config, dict) else None
            if isinstance(order, list):
                orders.append([int(i) for i in order if isinstance(i, int)])
    return orders


# --- STAC accessors --------------------------------------------------------


def _bands(asset: dict[str, Any]) -> list[dict[str, Any]]:
    raw = asset.get("bands")
    if not isinstance(raw, list):
        return []
    return [band for band in raw if isinstance(band, dict)]


def _band_for(asset: dict[str, Any], name: str) -> dict[str, Any] | None:
    """The ``bands`` entry whose ``name`` equals the variable name."""
    return next((band for band in _bands(asset) if band.get("name") == name), None)


def _declarations(node: Node, asset: dict[str, Any]) -> list[dict[str, Any]]:
    """Where a STAC field may be declared: the asset, the object, its properties."""
    holders = [asset, node.data]
    properties = node.data.get("properties")
    if isinstance(properties, dict):
        holders.append(properties)
    return holders


def _has_rescale(declarations: list[dict[str, Any]]) -> bool:
    """Whether any ``renders`` entry carries a ``rescale``.

    The render extension cannot tie an entry to one cube variable, so any entry counts.
    """
    for holder in declarations:
        renders = holder.get("renders")
        for entry in renders.values() if isinstance(renders, dict) else []:
            if isinstance(entry, dict) and entry.get("rescale") is not None:
                return True
    return False


# --- defect construction ---------------------------------------------------


def _defect(
    rule_id: str,
    severity: Severity,
    key: str,
    message: str,
    field: str | None = None,
) -> DataDefect:
    """One Zarr defect, capped at WARNING because the spec marks the profile incubating.

    The registry and :func:`rashid_core.runner.cap_incubating` catch a bypass of this function too.
    """
    capped = Severity.WARNING if severity is Severity.ERROR else severity
    return DataDefect(rule_id, capped, f"asset '{key}': {message}", key, field)


def _collapse(key: str, faults: list[_Fault]) -> list[DataDefect]:
    """One defect per rule, naming the first array and how many more failed.

    Without it, a 12-level pyramid reports one grid defect a dozen times.
    """
    groups: dict[str, list[_Fault]] = {}
    for fault in faults:
        groups.setdefault(fault.rule_id, []).append(fault)
    defects = []
    for rule_id, members in groups.items():
        first = members[0]
        message = first.message
        if len(members) > 1:
            message = f"{message}; {len(members) - 1} further array(s) fail this check"
        defects.append(_defect(rule_id, first.severity, key, message))
    return defects


# --- store-level checks ----------------------------------------------------


def _check_media_type(key: str, asset: dict[str, Any]) -> list[DataDefect]:
    """PTL-ZAR-004, from the STAC asset alone, so an unreadable store still gets it.

    The message names the expected type: misspelled base, missing ``version``, or no type at all.
    """
    declared = asset.get("type")
    base = media_base_type(declared)
    version = media_parameters(str(declared or "")).get("version")
    if base == ZARR_MEDIA_TYPE and version == ZARR_VERSION_PARAMETER:
        return []
    if not base:
        problem = "the asset declares no media type"
    elif base != ZARR_MEDIA_TYPE:
        problem = f"the media type's base type is {base!r}, not {ZARR_MEDIA_TYPE!r}"
    else:
        problem = f"the media type declares version {version!r}"
    return [
        _defect(
            ZAR_ASSET,
            Severity.ERROR,
            key,
            f"{problem}; the profile requires"
            f" '{ZARR_MEDIA_TYPE}; version={ZARR_VERSION_PARAMETER}'",
            "type",
        )
    ]


def _check_root(key: str, root: _Meta) -> list[DataDefect]:
    """PTL-ZAR-001 and the group half of PTL-ZAR-004, read off the store root."""
    defects: list[DataDefect] = []
    declared = root.data.get("zarr_format")
    if declared != ZARR_FORMAT:
        defects.append(
            _defect(
                ZAR_STORE_VERSION,
                Severity.ERROR,
                key,
                f"store root declares zarr_format {declared!r}, not {ZARR_FORMAT}",
            )
        )
    if root.is_array:
        defects.append(
            _defect(
                ZAR_ASSET,
                Severity.ERROR,
                key,
                "href points at an array; a Zarr asset href must name a group",
                "href",
            )
        )
    return defects


def _check_missing_root(key: str, store: _Store) -> DataDefect:
    """PTL-ZAR-001 when the store root holds no readable ``zarr.json``.

    A 404 means no root ``zarr.json`` (a Zarr v2 store, say), a broken rule; any other failure is an info.
    """
    if store.root_status == HTTPStatus.NOT_FOUND:
        return _defect(
            ZAR_STORE_VERSION,
            Severity.ERROR,
            key,
            "the store root serves no zarr.json, so it is not a Zarr v3 store"
            " (Zarr v2 declares .zgroup and .zmetadata instead)",
            "href",
        )
    return _defect(
        ZAR_STORE_VERSION,
        Severity.INFO,
        key,
        f"Zarr store metadata could not be read ({store.unreadable});"
        " the profile's checks did not run",
    )


def _declares(root: _Meta, convention: tuple[str, str]) -> bool:
    """Whether ``zarr_conventions`` declares a convention, by its UUID.

    The UUID "MUST NOT change across versions"; names and URLs drift in real stores, so are ignored.
    """
    uuid, _name = convention
    raw = root.attributes.get("zarr_conventions")
    for entry in raw if isinstance(raw, list) else []:
        if isinstance(entry, dict) and str(entry.get("uuid", "")).lower() == uuid:
            return True
    return False


def _malformed_convention_fields(root: _Meta) -> list[str]:
    """The convention fields the store root declares but spells wrongly."""
    attributes = root.attributes
    problems: list[str] = []
    if "spatial:dimensions" in attributes and not _two_dimension_names(
        attributes["spatial:dimensions"]
    ):
        problems.append("spatial:dimensions is not two distinct dimension names")
    if "spatial:transform" in attributes and _numbers(attributes["spatial:transform"], 6) is None:
        problems.append("spatial:transform is not six numbers")
    if "spatial:bbox" in attributes and _numbers(attributes["spatial:bbox"], 4) is None:
        problems.append("spatial:bbox is not four numbers")
    code = attributes.get("proj:code")
    if code is not None and (not isinstance(code, str) or code.count(":") != 1):
        problems.append("proj:code is not an 'authority:code' string")
    if _declares(root, MULTISCALES_CONVENTION) and not _layout(root):
        problems.append("multiscales declares no layout array")
    return problems


def _check_conventions(key: str, root: _Meta, *, pyramid: bool) -> list[DataDefect]:
    """PTL-ZAR-002: the required conventions are declared and well formed."""
    required = [SPATIAL_CONVENTION, PROJ_CONVENTION]
    if pyramid:
        required.append(MULTISCALES_CONVENTION)
    missing = [name for uuid, name in required if not _declares(root, (uuid, name))]
    defects: list[DataDefect] = []
    if missing:
        defects.append(
            _defect(
                ZAR_CONVENTIONS,
                Severity.ERROR,
                key,
                "store root zarr_conventions does not declare " + ", ".join(missing),
            )
        )
    problems = _malformed_convention_fields(root)
    if problems:
        defects.append(
            _defect(
                ZAR_CONVENTIONS,
                Severity.ERROR,
                key,
                "store root does not conform to its conventions: " + "; ".join(problems),
            )
        )
    return defects


def _check_crs(key: str, store: _Store, levels: list[_Level]) -> list[DataDefect]:
    """PTL-ZAR-008: the store carries ``proj:code``, or ``proj:projjson`` instead.

    On the root or inherited by every renderable array; PROJJSON is an info (PORTO-ZARR-010).
    """
    root = store.read("")
    arrays = [array for level in levels for array in level.variables]
    if any(store.unread(_parent(array.path)) for array in arrays):
        return []  # the groups that would carry the CRS went unread; say nothing
    for field in ("proj:code", "proj:projjson"):
        at_root = root is not None and root.attributes.get(field) is not None
        on_arrays = bool(arrays) and all(_proj_value(store, a, field) is not None for a in arrays)
        if at_root or on_arrays:
            if field == "proj:code":
                return []
            return [
                _defect(
                    ZAR_CRS,
                    Severity.INFO,
                    key,
                    "store carries proj:projjson but no proj:code",
                )
            ]
    return [
        _defect(
            ZAR_CRS,
            Severity.WARNING,
            key,
            "store attributes carry neither proj:code nor proj:projjson",
        )
    ]


def _chunks_to_cover(store: _Store, array: _Meta, entry: dict[str, Any]) -> int | None:
    """How many chunks cover the array's extent, over its two spatial axes."""
    axes = _axes(store, array, entry)
    dimensions = array.dimensions
    shape = _shape(array)
    chunk = _chunk_shape(array)
    if axes is None or len(shape) != len(dimensions) or len(chunk) != len(dimensions):
        return None
    total = 1
    for name in axes:
        index = dimensions.index(name)
        if chunk[index] <= 0:
            return None
        total *= math.ceil(shape[index] / chunk[index])
    return total


def _level_chunks(store: _Store, level: _Level) -> int | None:
    """The largest chunk count any data variable of the level needs."""
    counts = [_chunks_to_cover(store, a, level.entry) for a in level.variables]
    sized = [count for count in counts if count is not None]
    return max(sized) if sized else None


def _check_pyramid(key: str, store: _Store, levels: list[_Level]) -> list[DataDefect]:
    """PTL-ZAR-009: a wide store carries a pyramid, and its coarsest level is small."""
    defects: list[DataDefect] = []
    finest = _level_chunks(store, levels[0]) if levels else None
    if len(levels) <= 1 and finest is not None and finest > COARSEST_CHUNKS:
        defects.append(
            _defect(
                ZAR_PYRAMID,
                Severity.ERROR,
                key,
                f"the finest level needs {finest} chunks to cover its extent,"
                f" more than {COARSEST_CHUNKS}, and the store declares no multiscale pyramid",
            )
        )
        return defects
    coarsest = _level_chunks(store, levels[-1]) if levels else None
    if coarsest is not None and coarsest > COARSEST_CHUNKS:
        defects.append(
            _defect(
                ZAR_PYRAMID,
                Severity.ERROR,
                key,
                f"the coarsest level needs {coarsest} chunks to cover its extent,"
                f" more than {COARSEST_CHUNKS}",
            )
        )
    return defects


def _check_layout(key: str, levels: list[_Level]) -> list[DataDefect]:
    """PTL-ZAR-010 and PTL-ZAR-011: layout fields, and the step between levels.

    Fields bind each entry, even in a one-entry layout; the step needs two levels.
    """
    if not any(level.entry for level in levels):
        return []  # no layout: the store has no pyramid
    defects: list[DataDefect] = []
    if any(_layout_path(level.entry) is None for level in levels):
        defects.append(
            _defect(
                ZAR_LAYOUT_FIELDS,
                Severity.ERROR,
                key,
                "a multiscales layout entry names no asset, so it names no group",
            )
        )
    incomplete = [
        str(level.entry.get("asset", "?"))
        for level in levels
        if _numbers(level.entry.get("spatial:transform"), 6) is None
        or _int_pair(level.entry.get("spatial:shape")) is None
    ]
    if incomplete:
        defects.append(
            _defect(
                ZAR_LAYOUT_FIELDS,
                Severity.ERROR,
                key,
                "multiscales layout entries without both spatial:transform and"
                " spatial:shape: " + ", ".join(incomplete),
            )
        )
    if len(levels) > 1:
        defects.extend(_check_steps(key, levels))
    return defects


def _halves(fine: int, coarse: int) -> bool:
    """Whether ``coarse`` is ``fine`` halved, allowing either rounding.

    Halving an odd extent rounds either way; a factor-3 step still fails.
    """
    return coarse in {math.ceil(fine / 2), fine // 2}


def _check_steps(key: str, levels: list[_Level]) -> list[DataDefect]:
    """PTL-ZAR-011: consecutive levels differ by a factor of 2 on each spatial axis."""
    offenders: list[str] = []
    for finer, coarser in itertools.pairwise(levels):
        fine, coarse = finer.extent, coarser.extent
        if fine is None or coarse is None:
            continue
        if not all(_halves(fine[axis], coarse[axis]) for axis in (0, 1)):
            offenders.append(f"{finer.entry.get('asset', '?')}->{coarser.entry.get('asset', '?')}")
    if not offenders:
        return []
    return [
        _defect(
            ZAR_LEVEL_STEP,
            Severity.WARNING,
            key,
            "pyramid levels do not step by a factor of 2: " + ", ".join(offenders),
        )
    ]


def _check_variables(
    key: str, levels: list[_Level], declarations: list[dict[str, Any]]
) -> list[DataDefect]:
    """PTL-ZAR-012: more than one data variable requires ``cube:variables``."""
    if not levels:
        return []
    variables = sorted({array.name for array in levels[0].variables})
    if len(variables) <= 1:
        return []
    if any(isinstance(holder.get("cube:variables"), dict) for holder in declarations):
        return []
    return [
        _defect(
            ZAR_VARIABLES,
            Severity.ERROR,
            key,
            f"the store holds {len(variables)} data variables ({', '.join(variables)})"
            " but no cube:variables is declared",
        )
    ]


def _knows_every_shape(store: _Store, levels: list[_Level], names: list[str]) -> bool:
    """Whether every array was found, with the shape and the axes that its own document gives.

    The listing in the root document goes stale when a writer does not consolidate it again.
    """
    if not all(set(names) <= {array.name for array in level.arrays} for level in levels):
        return False
    groups = {level.path for level in levels}
    known = store.known()
    members = {meta.path: meta for path in groups for meta in _members(known, path)}
    # A read for the axes can find another array, and a listed group can now be an array.
    if {array.path for level in levels for array in level.arrays} != {
        path for path, meta in members.items() if meta.is_array
    }:
        return False
    if not all(isinstance(child, dict) for meta in known for child in _listing(meta).values()):
        return False  # a listed member that is no object can be an array
    if store.failed or not store.confirms(members):
        return False
    if groups == {""}:  # no layout: the arrays of every group count, also of one read just now
        groups = {meta.path for meta in store.known() if not meta.is_array}
    return not any(map(store.holds_unlisted, groups))


def _check_shape(
    key: str,
    store: _Store,
    levels: list[_Level],
    declarations: list[dict[str, Any]],
    names: list[str],
) -> list[DataDefect]:
    """PTL-ZAR-020: ``proj:shape``, as [Y, X], is the shape of a data array at some level.

    Judged only when rashid knows the shape and the spatial axes of every array of every level.
    """
    pointers = (None, json_pointer("proj:shape"), json_pointer("properties", "proj:shape"))
    declared, pointer = next(
        (
            (holder["proj:shape"], pointer)
            for holder, pointer in zip(declarations, pointers, strict=False)
            if "proj:shape" in holder
        ),
        (None, None),
    )
    if not isinstance(declared, list) or [is_integer(side) for side in declared] != [True, True]:
        return []  # the projection extension's schema reports it
    expected = (int(declared[0]), int(declared[1]))
    if not all(level.variables for level in levels):
        return []
    shapes = []
    for level in levels:
        variables = {array.path for array in level.variables}
        for array in level.arrays:
            axes, rank = _axes(store, array, level.entry), _rank(array)
            if rank is None or (axes is None and rank > 1):
                return []
            if array.path in variables and axes is not None:
                if _is_ambiguous(store, array, level.entry, axes):
                    return []
                shapes.append(_spatial_shape(array, axes))
    if None in shapes or expected in shapes or not _knows_every_shape(store, levels, names):
        return []
    found = ", ".join(dict.fromkeys(str(list(shape)) for shape in shapes if shape is not None))
    message = (
        f"proj:shape {list(expected)} is the height and width of no data array that rashid"
        f" found in the store, which are {found}"
    )
    defect = _defect(ZAR_SHAPE, Severity.WARNING, key, message, "proj:shape")
    return [dataclasses.replace(defect, json_pointer=pointer)]


# --- per-array checks ------------------------------------------------------


def _grid_faults(store: _Store, array: _Meta, entry: dict[str, Any]) -> Iterator[_Fault]:
    """PTL-ZAR-005, PTL-ZAR-006, PTL-ZAR-007: transform, axis order, and C order."""
    if _numbers(_inherited(store, array, "spatial:transform", entry), 6) is None:
        yield _Fault(
            ZAR_TRANSFORM,
            Severity.ERROR,
            f"{array.subject} resolves no affine spatial:transform of six numbers",
        )
    transform_type = _inherited(store, array, "spatial:transform_type", entry)
    if transform_type is not None and transform_type != "affine":
        yield _Fault(
            ZAR_TRANSFORM,
            Severity.ERROR,
            f"{array.subject} declares spatial:transform_type {transform_type!r},"
            " and the profile requires an affine transform",
        )
    axes = _axes(store, array, entry)
    dimensions = array.dimensions
    if axes is not None and dimensions[-2:] != [axes[0], axes[1]]:
        yield _Fault(
            ZAR_AXIS_ORDER,
            Severity.ERROR,
            f"{array.subject} orders its dimensions {dimensions}; the spatial axes"
            f" must be the last two, Y ('{axes[0]}') before X ('{axes[1]}')",
        )
    for order in _transposes(array):
        if order != list(range(len(order))):
            yield _Fault(
                ZAR_ROW_MAJOR,
                Severity.ERROR,
                f"{array.subject} carries a transpose codec with order {order},"
                " so it is not stored row-major",
            )


def _chunk_faults(
    store: _Store, array: _Meta, entry: dict[str, Any], *, full_resolution: bool
) -> Iterator[_Fault]:
    """PTL-ZAR-015 to PTL-ZAR-018: read amplification, chunk size, and shard span.

    Amplification binds the finest level (PORTO-ZARR-020); shard span binds all (PORTO-ZARR-025).
    """
    axes = _axes(store, array, entry)
    dimensions = array.dimensions
    chunk = _chunk_shape(array)
    if axes is None or len(chunk) != len(dimensions):
        return
    spatial = {dimensions.index(axes[0]), dimensions.index(axes[1])}
    extra = [(dimensions[i], chunk[i]) for i in range(len(chunk)) if i not in spatial]
    factor = math.prod(length for _name, length in extra)
    if factor > MAX_READ_FACTOR and full_resolution:
        yield _Fault(
            ZAR_READ_AMPLIFICATION,
            Severity.ERROR,
            f"{array.subject} chunks {factor} samples along its non-spatial"
            f" dimensions {[name for name, _ in extra]}, so a client reads {factor} samples"
            f" for every sample it draws, more than {MAX_READ_FACTOR}",
        )
    # The profile exempts a band axis from the chunk-length SHOULD only: chunked whole, it draws in
    # one read, but it still counts toward the 8-sample bound, so a 16-band image is reported.
    wide = [name for name, length in extra if length != 1 and not _is_band_axis(name)]
    if wide:
        yield _Fault(
            ZAR_NONSPATIAL_CHUNK,
            Severity.WARNING,
            f"{array.subject} chunks its non-spatial dimensions {wide} by more than 1",
        )
    yield from _chunk_size_faults(array, chunk, axes, dimensions)
    shard = _shard_shape(array)
    if _sharding(array) is not None and len(shard) == len(dimensions):
        span = math.prod(shard[i] for i in range(len(shard)) if i not in spatial)
        if span > MAX_READ_FACTOR:
            yield _Fault(
                ZAR_SHARD_SPAN,
                Severity.ERROR,
                f"{array.subject} shards {span} samples across its non-spatial"
                f" dimensions, more than {MAX_READ_FACTOR}",
            )


def _chunk_size_faults(
    array: _Meta, chunk: list[int], axes: tuple[str, str], dimensions: list[str]
) -> Iterator[_Fault]:
    """PTL-ZAR-017: the inner chunk spans 256 to 1024 samples on X and Y; a shard may exceed it (PORTO-ZARR-024).

    The floor skips an axis shorter than 256, so a coarsest level fits 4 chunks (PORTO-ZARR-012).
    """
    shape = _shape(array)
    extents = {
        name: shape[dimensions.index(name)] if len(shape) == len(dimensions) else 0 for name in axes
    }
    sizes = {name: chunk[dimensions.index(name)] for name in axes}
    outside = {
        name: size
        for name, size in sizes.items()
        if (size < MIN_CHUNK_SAMPLES and extents[name] >= MIN_CHUNK_SAMPLES)
        or size > MAX_CHUNK_SAMPLES
    }
    if outside:
        yield _Fault(
            ZAR_CHUNK_SIZE,
            Severity.WARNING,
            f"{array.subject} chunks {outside} on its spatial axes;"
            f" chunks should be {MIN_CHUNK_SAMPLES} to {MAX_CHUNK_SAMPLES} samples on X and Y",
        )


def _codec_faults(array: _Meta) -> Iterator[_Fault]:
    """PTL-ZAR-019: every codec in the chain has a JavaScript implementation."""
    unsupported = sorted({name for name in _codec_names(array) if name not in JS_CODECS})
    if unsupported:
        yield _Fault(
            ZAR_CODECS,
            Severity.WARNING,
            f"{array.subject} uses codec(s) {', '.join(unsupported)}, which have no"
            " known JavaScript implementation",
        )


def _is_band_axis(name: str) -> bool:
    """Whether a dimension name marks the band dimension of one image."""
    return name.lower() in _BAND_NAMES


def _band_axis_length(array: _Meta) -> int:
    """The number of positions on the array's band axis, or 0 when it has none."""
    shape = _shape(array)
    dimensions = array.dimensions
    if len(shape) != len(dimensions):
        return 0
    lengths = [shape[i] for i, name in enumerate(dimensions) if _is_band_axis(name)]
    return max(lengths, default=0)


def _band_count(asset: dict[str, Any], array: _Meta) -> int:
    """How many bands ``array`` carries.

    From the ``bands`` entries or the band dimension, whichever the catalog states.
    """
    return max(len(_bands(asset)), _band_axis_length(array))


def _has_alpha_band(asset: dict[str, Any], array: _Meta) -> bool:
    """Whether ``array`` carries an alpha band.

    A band named ``alpha``, or the fourth of a four-band variable's own bands (RGBA).
    """
    if any(band.get("name") == "alpha" for band in _bands(asset)):
        return True
    own = [
        band
        for band in _bands(asset)
        if isinstance(band.get("name"), str) and band["name"].split("[", 1)[0] == array.name
    ]
    return max(len(own), _band_axis_length(array)) == _ALPHA_BANDS


def _display_exempt(asset: dict[str, Any], array: _Meta) -> bool:
    """Whether ``array`` is 8-bit with three or more bands, so its samples are display values.

    Bands count from ``bands`` entries or a band dimension, per array: RGBA may sit beside float32.
    """
    if str(array.data.get("data_type")) not in _EIGHT_BIT:
        return False
    return _band_count(asset, array) >= _DISPLAY_BANDS


def _band_faults(array: _Meta, asset: dict[str, Any], *, rescaled: bool) -> Iterator[_Fault]:
    """PTL-ZAR-013 and PTL-ZAR-014: a display range, and a declared no-data value."""
    exempt = _display_exempt(asset, array)
    band = _band_for(asset, array.name)
    statistics = band.get("statistics") if band else None
    ranged = (
        isinstance(statistics, dict)
        and statistics.get("minimum") is not None
        and statistics.get("maximum") is not None
    )
    if not exempt and not ranged and not rescaled:
        yield _Fault(
            ZAR_DISPLAY_RANGE,
            Severity.ERROR,
            f"{array.subject} has no display range: its bands entry carries no"
            " statistics with minimum and maximum, and no renders entry carries a rescale",
        )
    if not _has_alpha_band(asset, array) and (band is None or band.get("nodata") is None):
        yield _Fault(
            ZAR_NODATA,
            Severity.WARNING,
            f"{array.subject} declares no nodata on its bands entry,"
            " and carries no alpha band instead",
        )


def _array_faults(
    store: _Store,
    levels: list[_Level],
    asset: dict[str, Any],
    declarations: list[dict[str, Any]],
) -> list[_Fault]:
    """Every per-array complaint, over the renderable arrays of every level.

    Read amplification is scoped to the finest level (PORTO-ZARR-020); the other rules bind all.
    """
    rescaled = _has_rescale(declarations)
    finest = list(levels[0].variables) if levels else []
    faults: list[_Fault] = []
    for level in levels:
        for array in level.variables:
            faults.extend(_grid_faults(store, array, level.entry))
            faults.extend(_chunk_faults(store, array, level.entry, full_resolution=array in finest))
            faults.extend(_codec_faults(array))
    for array in finest:
        faults.extend(_band_faults(array, asset, rescaled=rescaled))
    return faults


# --- entry point -----------------------------------------------------------


#: What untrusted store metadata can make the checks raise. The media-type finding is kept, and
#: one PTL-ZAR-001 info says that the checks of the store itself did not run.
_METADATA_FAULTS = (
    ValueError,
    TypeError,
    OverflowError,
    KeyError,
    IndexError,
    AttributeError,
    RecursionError,
    ArithmeticError,
)


def check_zarr(
    node: Node, *, key: str, asset: dict[str, Any], reader: AssetReader
) -> list[DataDefect]:
    """Check one Zarr store asset against the incubating Zarr profile, at WARNING or below.

    The media type needs only the STAC asset; metadata that defeats the checks is one INFO.
    """
    href = asset.get("href")
    if not isinstance(href, str) or not href:
        return []  # PTL-AST-001 reports a missing href
    # PORTO-CORE-087: a client reads an s3 store through its https alternate.
    href = read_target(asset) or href
    store = _Store(node, href, reader)
    with _trace.span("data.zarr"):
        defects = _check_media_type(key, asset)
        try:
            defects.extend(_check_store(key, store, node=node, asset=asset))
        except _METADATA_FAULTS as exc:
            reason = shown_text(str(exc), href)
            log.debug("zarr: %s asset %r: %s", node.path, key, reason)
            defects.append(
                _defect(
                    ZAR_STORE_VERSION,
                    Severity.INFO,
                    key,
                    f"the profile's checks could not read this store's metadata ({reason});"
                    " they did not run",
                )
            )
    log.debug("zarr: %s asset %r: %d defect(s)", node.path, key, len(defects))
    return defects


def _check_store(key: str, store: _Store, *, node: Node, asset: dict[str, Any]) -> list[DataDefect]:
    """Every check that needs the store's own metadata."""
    root = store.read("")
    if root is None:
        return [_check_missing_root(key, store)]
    declarations = _declarations(node, asset)
    names = _variable_names(asset, declarations)
    levels = _discover(store, root, names, declarations)
    defects = _check_root(key, root)
    defects.extend(_check_pyramid(key, store, levels))
    pyramid = len(levels) > 1 or any(d.rule_id == ZAR_PYRAMID for d in defects)
    defects.extend(_check_conventions(key, root, pyramid=pyramid))
    defects.extend(_check_crs(key, store, levels))
    defects.extend(_check_layout(key, levels))
    defects.extend(_check_variables(key, levels, declarations))
    defects.extend(_check_shape(key, store, levels, declarations, names))
    defects.extend(_collapse(key, _array_faults(store, levels, asset, declarations)))
    if not store.exhausted and not any(level.variables for level in levels):
        defects.append(
            _defect(
                ZAR_STORE_VERSION,
                Severity.INFO,
                key,
                "rashid found no data variable in the store, so the per-array checks"
                " did not run; add consolidated metadata to the root zarr.json, or name"
                " the variables in cube:variables or bands",
            )
        )
    if store.cut:
        # An unread document can hold what the other checks look for.
        defects = [
            *_check_root(key, root),
            *_check_conventions(key, root, pyramid=len(levels) > 1),
            _defect(
                ZAR_STORE_VERSION,
                Severity.INFO,
                key,
                "the download budget ended before the last metadata document;"
                " only the checks of the root document ran",
            ),
        ]
    elif store.exhausted:
        defects.append(
            _defect(
                ZAR_STORE_VERSION,
                Severity.INFO,
                key,
                f"the store holds more than {_MAX_DOCUMENTS} metadata documents;"
                " the profile's checks ran on part of the store only",
            )
        )
    return defects
