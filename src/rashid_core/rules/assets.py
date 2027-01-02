"""Asset rules (spec: core.md, Assets).

Field presence and form only; the data pass checks sizes and checksums against the bytes.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import unquote

from rashid_core._absence import absent_assets
from rashid_core._href import shown_url, shown_value, split_href, store_member_href
from rashid_core._media import (
    COG_MEDIA_TYPE,
    STYLE_MEDIA_TYPE,
    is_cog_media_type,
    is_pmtiles_asset,
    is_raster_data_asset,
    is_tiff_media_type,
    is_zarr_store_asset,
    media_base_type,
    names_a_format,
    serves_declared_type,
    suffix_media_type,
)
from rashid_core._multihash import decode_multihash, is_well_formed_multihash
from rashid_core._stac import (
    asset_refers_to_self,
    assets_of,
    case_variant,
    declares_geometry,
    https_alternate,
    indexed_links_of,
    is_integer,
    is_on_another_host,
    is_source_asset,
    read_target,
    roles_of,
)
from rashid_core.catalog import EMPTY_IN_GIT, Absence, CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

_Target = tuple[str, ...]
_Fact = tuple[str, str, object]


def _has_data_asset(node: Node) -> bool:
    return any(
        "data" in roles_of(asset) and not is_pmtiles_asset(asset) for _, _, asset in assets_of(node)
    )


def _item_asset_templates(node: Node) -> list[tuple[str, str, dict[str, Any]]]:
    found: list[tuple[str, str, dict[str, Any]]] = []
    templates = node.data.get("item_assets")
    if isinstance(templates, dict):
        for key, template in templates.items():
            if isinstance(template, dict):
                found.append((json_pointer("item_assets", key), key, template))
    return found


class AssetFieldsRule(Rule):
    """Every asset carries an href, a media type, and at least one role."""

    id = "PTL-AST-001"
    spec_ids = ("PORTO-CORE-022", "PORTO-CORE-025", "PORTO-CORE-027")
    default_severity = Severity.ERROR
    description = "every asset needs an href, a type (media type), and at least one role"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            href = asset.get("href")
            if not isinstance(href, str) or not href.strip():
                yield self.finding(
                    node,
                    f"asset '{key}' has no href",
                    json_pointer=json_pointer("href", prefix=pointer),
                    fix_hint="set href to the file's path relative to this object,"
                    " e.g. './data.parquet'",
                )
            yield from self._check_type_and_roles(node, pointer, key, asset)

    def _check_type_and_roles(
        self, node: Node, pointer: str, key: str, asset: dict[str, Any]
    ) -> Iterable[Finding]:
        media_type = asset.get("type")
        if not isinstance(media_type, str) or not media_type.strip():
            yield self.finding(
                node,
                f"asset '{key}' has no type (media type)",
                json_pointer=json_pointer("type", prefix=pointer),
                fix_hint="add the file's IANA media type, e.g."
                " 'application/vnd.apache.parquet' for GeoParquet",
            )
        roles = asset.get("roles")
        if not isinstance(roles, list) or not any(isinstance(r, str) and r.strip() for r in roles):
            yield self.finding(
                node,
                f"asset '{key}' has no roles",
                json_pointer=json_pointer("roles", prefix=pointer),
                fix_hint='add a roles array naming what the asset is for, e.g. ["data"],'
                ' ["thumbnail"], or ["visual"]',
            )


class AssetHrefSchemeRule(Rule):
    """Absolute asset hrefs use https, or carry an https ``alternate``.

    No https alternate breaks the MUST (PORTO-CORE-087); with one, the SHOULD (PORTO-CORE-023).
    """

    id = "PTL-AST-002"
    spec_ids = ("PORTO-CORE-023", "PORTO-CORE-087")
    default_severity = Severity.ERROR
    description = "absolute asset hrefs should use https; another scheme needs an https alternate"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            scheme = _absolute_scheme(asset.get("href"))
            if scheme is None or scheme == "https":
                continue
            if https_alternate(asset) is not None:
                yield self.finding(
                    node,
                    f"asset '{key}' href uses the '{scheme}' scheme; absolute hrefs should use https",
                    severity=Severity.WARNING,
                    json_pointer=json_pointer("href", prefix=pointer),
                    fix_hint=f"make the https alternate the href and move the {scheme} URL"
                    " to alternate",
                    expected="https",
                    actual=scheme,
                )
            else:
                yield self.finding(
                    node,
                    f"asset '{key}' href uses the '{scheme}' scheme and has no https alternate",
                    json_pointer=json_pointer("href", prefix=pointer),
                    fix_hint="use the https URL that serves this file as the href, or add it"
                    " to the asset's alternate field",
                    expected="https",
                    actual=scheme,
                )


class DataAssetSingleFileRule(Rule):
    """A data asset's href names one file: no ``*`` or ``[`` anywhere, even an IPv6 host.

    ``%2A`` and ``%5B`` are not glob characters; a ``source`` asset is exempt (PORTO-FMT-045).
    """

    id = "PTL-AST-012"
    spec_ids = ("PORTO-FMT-065",)
    default_severity = Severity.ERROR
    description = "a data asset's href must link to one file, without * or ["
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            href = asset.get("href")
            data = "data" in roles_of(asset) and not is_source_asset(asset)
            if not data or not isinstance(href, str):
                continue
            if "*" not in href and "[" not in href:
                continue
            shown = shown_url(href)
            hidden = "" if {"*", "["} & {*shown} else "; the glob is in a part that is not shown"
            yield self.finding(
                node,
                f"data asset '{key}' href is a glob; a data asset links to one file{hidden}",
                json_pointer=json_pointer("href", prefix=pointer),
                fix_hint="link each file in its own asset or item, or set partition:glob"
                " on the collection",
                actual=shown,
            )


class AssetFileRule(Rule):
    """A relative asset href names a file of the catalog directory, or one that git ignores.

    A crawl has no data files, so the live pass asks the host for them (PTL-LIV-009).
    """

    id = "PTL-AST-015"
    spec_ids = ("PORTO-CORE-035", "PORTO-CORE-036", "PORTO-FMT-065")
    default_severity = Severity.ERROR
    description = "a relative asset href must name a file that exists, unless git ignores the file"

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        for asset in absent_assets(graph):
            absence = graph.absences.get(asset.path, Absence.MISSING)
            if absence not in (Absence.MISSING, Absence.EMPTY):
                continue
            outside = asset.path.parts[:1] == ("..",)
            variant = None if outside else case_variant(graph, asset.path)
            problem = "names no file in the catalog directory"
            if outside:
                problem = "names a file outside the catalog directory"
            elif graph.is_lost_symlink(asset.path):
                problem = "names a symlink to no file"
            elif absence is Absence.EMPTY:
                problem = f"names a directory that is not there; {EMPTY_IN_GIT}"
            yield self.finding(
                asset.node,
                f"{asset.label} href '{shown_url(asset.href)}' {problem}"
                + (f" (found '{variant}'; filenames are case-sensitive)" if variant else ""),
                severity=Severity.WARNING if absence is Absence.EMPTY else None,
                json_pointer=json_pointer("href", prefix=asset.pointer),
                fix_hint="restore the file, correct the href, or remove the asset; if the file"
                " stays out of git on purpose, name it in .gitignore",
                actual=shown_url(asset.href),
            )
        # Also the files of links, which PTL-LNK-006 then leaves out.
        unclear = list(graph.absences.values()).count(Absence.UNCLEAR)
        if unclear:
            yield Finding(
                rule_id=self.id,
                severity=Severity.WARNING,
                message=f"{unclear} file(s) that assets or links name are absent, and git does not"
                f" say whether .gitignore leaves them out: {graph.git_error}",
                path=".",
                fix_hint="make git work in the catalog directory, or check out the whole repository,"
                " and run rashid again",
            )


class AssetFactsAgreeRule(Rule):
    """Assets with the same file give the same ``file:size`` and the same digest.

    The values must match the bytes (PORTO-CORE-030), so two values for one file cannot both be right.
    """

    id = "PTL-AST-013"
    spec_ids = ("PORTO-CORE-030",)
    default_severity = Severity.ERROR
    description = "assets that link the same file must agree on its size and checksum"

    def check_graph(self, graph: CatalogGraph) -> Iterable[Finding]:
        first: dict[tuple[_Target, str], tuple[object, str]] = {}
        reported: set[object] = set()
        for node, pointer, name, place, facts, target in _places(graph):
            here = f"{name} of {node.path}"
            for fact, field, value in facts:
                other, where = first.setdefault((target, fact), (value, here))
                if other == value or (target, fact) in reported:
                    continue
                # Two assets that share two files, such as an alternate, give one finding.
                pair = (where, here, fact)
                if pair in reported:
                    continue
                reported |= {pair, (target, fact)}
                shown = shown_url(str(place["href"]))
                yield self.finding(
                    node,
                    f"{name} gives {field} {value} for '{shown}', but {where}"
                    f" gives {other} for the same file",
                    json_pointer=json_pointer(field, prefix=pointer),
                    fix_hint=f"compute {field} from the file again and correct each asset",
                    expected=other,
                    actual=value,
                )


_FACT_FIELDS = {"file:size", "file:checksum"}


def _places(
    graph: CatalogGraph,
) -> Iterator[tuple[Node, str, str, dict[str, Any], list[_Fact], _Target]]:
    """(object, pointer of the facts, name, place, facts, target) of each asset and each alternate.

    An alternate of the same type without facts is a copy, so the facts of its asset apply to it.
    """
    for node in graph.iter("collection", "item"):
        for pointer, key, asset in assets_of(node):
            facts = list(_file_facts(asset))
            places = [(pointer, f"asset '{key}'", asset, facts)]
            alternates = asset.get("alternate")
            for name, other in alternates.items() if isinstance(alternates, dict) else ():
                if not isinstance(other, dict):
                    continue
                own = list(_file_facts(other))
                place = json_pointer("alternate", name, prefix=pointer)
                label = f"alternate '{name}' of asset '{key}'" if own else f"asset '{key}'"
                kinds = {_type_parts(e.get("type")) for e in (asset, {**asset, **other})}
                # A malformed fact of its own hides the fact of the asset.
                copied = facts if len(kinds) == 1 and not other.keys() & _FACT_FIELDS else []
                places.append((place if own else pointer, label, other, own or copied))
            for place, label, holder, known in places:
                if known and (target := _target(node, graph, asset, holder)) is not None:
                    yield node, place, label, holder, known, target


def _type_parts(media_type: object) -> frozenset[str]:
    """A media type and its parameters, without their order and case."""
    return frozenset(part.strip().lower() for part in str(media_type).split(";"))


def _target(
    node: Node, graph: CatalogGraph, asset: dict[str, Any], place: dict[str, Any]
) -> _Target | None:
    """The file that an asset or its alternate names; a bucket name alone names no service."""
    href = place.get("href")
    if not isinstance(href, str) or _absolute_scheme(href) not in (None, "http", "https"):
        return None
    # A store is a prefix, with or without a last slash, and an object can have the same name.
    store = is_zarr_store_asset({**asset, **place})
    target = graph.target_of(node, store_member_href(href, "") if store else href)
    return (*target, "store") if target is not None and store else target


def _file_facts(asset: dict[str, Any]) -> Iterator[_Fact]:
    """(what is compared, its field, its value); digests compare by hash function and length."""
    size = asset.get("file:size")
    if is_integer(size) and size >= 0:
        yield "size", "file:size", int(size)
    decoded = decode_multihash(asset.get("file:checksum"))
    if decoded is not None:
        code, digest = decoded
        yield f"digest {code:#x} {len(digest)}", "file:checksum", digest.hex()


def _absolute_scheme(href: object) -> str | None:
    """The lowercase scheme of an absolute href; None for relative or invalid."""
    if not isinstance(href, str) or not href:
        return None  # PTL-AST-001 reports missing hrefs
    parsed = split_href(href)
    if parsed is None:
        return None  # PTL-LNK-006 reports the malformed IRI reference.
    return parsed.scheme.lower() or None


class AssetTitleDescriptionRule(Rule):
    """Every asset has a non-empty title and description."""

    id = "PTL-AST-010"
    spec_ids = ("PORTO-CORE-088",)
    default_severity = Severity.WARNING
    description = "every asset should have a non-empty title and description"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            for field in ("title", "description"):
                value = asset.get(field)
                if not isinstance(value, str) or not value.strip():
                    yield self.finding(
                        node,
                        f"asset '{key}' has no {field}",
                        json_pointer=json_pointer(field, prefix=pointer),
                        fix_hint=f"add a '{field}' that tells a reader what this file holds",
                    )


# Each Source Cooperative page shows the file that the data host serves at the same path.
_SOURCE_COOP_PAGES = ("source.coop", "www.source.coop")
_SOURCE_COOP_DATA = "data.source.coop"


class DeclaredTypeRule(Rule):
    """A declared type names the format that the href leads to.

    A page typed ``text/html`` can show any file, so it is not judged by its suffix.
    """

    id = "PTL-AST-014"
    spec_ids = ("PORTO-CORE-025", "PORTO-CORE-026", "PORTO-CORE-035")
    default_severity = Severity.WARNING
    description = "a declared type should name the format that the href leads to"
    kinds = ("catalog", "collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            yield from self._check_page(node, pointer, f"asset '{key}'", asset)
            yield from self._check_alternate(node, pointer, key, asset)
            yield from self._check_suffix(node, pointer, key, asset)
        for index, link in indexed_links_of(node):
            pointer = json_pointer("links", index)
            yield from self._check_page(
                node, pointer, f"link rel:{shown_value(link.get('rel'))!r}", link
            )

    def _check_suffix(
        self, node: Node, pointer: str, key: str, asset: dict[str, Any]
    ) -> Iterable[Finding]:
        href, declared = asset.get("href"), str(asset.get("type"))
        if not isinstance(href, str) or media_base_type(asset.get("type")) in ("", "text/html"):
            return
        expected = suffix_media_type(href)
        primary = "data" in roles_of(asset) and not is_source_asset(asset)
        if (primary and is_tiff_media_type(expected)) or is_zarr_store_asset(asset):
            return  # their own rules judge the type
        if expected is None or serves_declared_type(declared, expected):
            return  # a general type such as application/octet-stream makes no claim
        if not serves_declared_type(expected, declared):
            style = expected == "application/json" and "style" in roles_of(asset)
            wanted = STYLE_MEDIA_TYPE if style else expected
            yield self.finding(
                node,
                f"asset '{key}' declares type '{declared}', but the suffix of its"
                f" href '{shown_url(href)}' stands for '{expected}'",
                json_pointer=json_pointer("type", prefix=pointer),
                fix_hint=f"set type to '{wanted}', or correct the href",
                expected=wanted,
                actual=declared,
            )

    def _check_alternate(
        self, node: Node, pointer: str, key: str, asset: dict[str, Any]
    ) -> Iterable[Finding]:
        """The page check for the alternate that a client reads in place of the href."""
        target, alternates = read_target(asset), asset.get("alternate")
        if target is None or target == asset.get("href") or not isinstance(alternates, dict):
            return
        name, alternate = next(
            (name, alternate)
            for name, alternate in alternates.items()
            if isinstance(alternate, dict) and alternate.get("href") == target
        )
        subject = f"the alternate '{name}' of asset '{key}'"
        pointer = json_pointer("alternate", name, prefix=pointer)
        yield from self._check_page(node, pointer, subject, {**asset, **alternate})

    def _check_page(
        self, node: Node, pointer: str, subject: str, entry: dict[str, Any]
    ) -> Iterable[Finding]:
        href, declared = entry.get("href"), media_base_type(entry.get("type"))
        parsed = split_href(href) if isinstance(href, str) else None
        web = parsed is not None and parsed.scheme.lower() in ("http", "https", "")
        if parsed is None or not web or parsed.hostname not in _SOURCE_COOP_PAGES:
            return
        if (
            names_a_format(declared)
            and declared != "text/html"
            and not parsed.path.startswith("/api/")
        ):
            yield self.finding(
                node,
                f"{subject} declares type '{declared}', but source.coop answers with a web page",
                json_pointer=json_pointer("href", prefix=pointer),
                fix_hint=f"use https://{_SOURCE_COOP_DATA}{parsed.path}, which serves the file"
                if PurePosixPath(path := unquote(parsed.path)).suffix and not path.endswith("/")
                else "link to the file itself, or set type to 'text/html'",
                actual=shown_url(str(href)),
            )


class CogMediaTypeRule(Rule):
    """Primary raster data declares the required COG media type; source assets are exempt.

    Raster intent is the data role plus a TIFF type or href, so a wrong type cannot hide the asset.
    """

    id = "PTL-AST-006"
    spec_ids = ("PORTO-CORE-026", "PORTO-FMT-023", "PORTO-FMT-045")
    default_severity = Severity.ERROR
    description = "primary raster data must declare the required COG media type"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in [*assets_of(node), *_item_asset_templates(node)]:
            if not is_raster_data_asset(asset):
                continue
            media_type = asset.get("type")
            if not isinstance(media_type, str) or not media_type.strip():
                continue  # PTL-AST-001 reports a missing type
            if is_cog_media_type(media_type):
                continue
            yield self.finding(
                node,
                f"raster data asset '{key}' has type {media_type!r}, expected '{COG_MEDIA_TYPE}'",
                json_pointer=json_pointer("type", prefix=pointer),
                fix_hint=f"set the asset's type to '{COG_MEDIA_TYPE}'",
                expected=COG_MEDIA_TYPE,
                actual=media_type,
            )


class AssetFileFieldsRule(Rule):
    """Assets carry ``file:size`` and ``file:checksum``; self-references omit both (PORTO-CORE-085).

    Absence warns, or informs on another host; a malformed value matches no bytes (PORTO-CORE-030).
    """

    id = "PTL-AST-003"
    spec_ids = ("PORTO-CORE-028", "PORTO-CORE-030", "PORTO-CORE-085")
    default_severity = Severity.ERROR
    description = "assets should carry file metadata; self-references must omit it"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            href = asset.get("href")
            if isinstance(href, str) and asset_refers_to_self(node, href, graph):
                for field in ("file:size", "file:checksum"):
                    if field in asset:
                        yield self.finding(
                            node,
                            f"self-referencing asset '{key}' must omit {field}",
                            json_pointer=json_pointer(field, prefix=pointer),
                            fix_hint=f"remove {field} from the asset that refers to this STAC object",
                        )
                continue
            yield from self._malformed(node, pointer, key, asset)
            omitted = {"file:size", "file:checksum"} - asset.keys()
            optional = omitted if omitted and is_on_another_host(asset, graph) else set()
            if "file:size" in omitted:
                yield self.finding(
                    node,
                    f"asset '{key}' has no file:size",
                    severity=Severity.INFO if "file:size" in optional else Severity.WARNING,
                    json_pointer=json_pointer("file:size", prefix=pointer),
                    fix_hint="add file:size, the asset's size in bytes as an integer",
                )
            if "file:checksum" in omitted and not is_zarr_store_asset(asset):
                # incubating/zarr.md: a Zarr store is a key prefix with no single digest,
                # so it needs no checksum; file:size still applies as the total size.
                yield self.finding(
                    node,
                    f"asset '{key}' has no file:checksum",
                    severity=Severity.INFO if "file:checksum" in optional else Severity.WARNING,
                    json_pointer=json_pointer("file:checksum", prefix=pointer),
                    fix_hint="add file:checksum, the multihash of the asset bytes:"
                    " '1220' followed by the sha256 hex digest",
                )

    def _malformed(
        self, node: Node, pointer: str, key: str, asset: dict[str, Any]
    ) -> Iterable[Finding]:
        """Values that no file can match; PTL-AST-004 checks the form of the checksum."""
        size = asset.get("file:size", 0)
        if not is_integer(size) or size < 0:
            yield self.finding(
                node,
                f"asset '{key}' file:size must be a whole number of bytes, got {size!r}",
                json_pointer=json_pointer("file:size", prefix=pointer),
                fix_hint="set file:size to the asset's byte count, without quotes",
                actual=size,
            )
        if asset.get("file:checksum", "") is None:
            yield self.finding(
                node,
                f"asset '{key}' file:checksum is null, which matches no bytes",
                json_pointer=json_pointer("file:checksum", prefix=pointer),
                fix_hint="remove file:checksum"
                + (
                    ""
                    if is_zarr_store_asset(asset)
                    else ", or set it to the multihash of the bytes"
                ),
            )


class CatalogAssetsRule(Rule):
    """Catalogs carry no assets: data sits at collection or item level (core.md).

    An ``assets`` field on a catalog is the defect, whatever it holds.
    """

    id = "PTL-AST-005"
    spec_ids = ("PORTO-CORE-002",)
    default_severity = Severity.ERROR
    description = "assets must sit at collection or item level; catalogs organize only"
    kinds = ("catalog",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        if "assets" in node.data:
            yield self.finding(
                node,
                "catalog declares assets; assets (data files) must sit at collection or item level",
                json_pointer=json_pointer("assets"),
                fix_hint="move the assets onto the collection (or item) that owns the data",
            )


class CollectionDataRule(Rule):
    """Every collection refers to its primary data: a data-role asset or ``partition:glob``.

    The asset may sit on an item; PTL-AST-008 also names each item that lacks one.
    """

    id = "PTL-AST-007"
    spec_ids = ("PORTO-CORE-082",)
    default_severity = Severity.ERROR
    description = "every collection must refer to its primary data with a data-role asset"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        if _has_data_asset(node):
            return
        glob = node.data.get("partition:glob")
        if isinstance(glob, str) and glob.strip():
            return
        if any(_has_data_asset(item) for item in graph.items_of(node)):
            return
        if graph.is_incomplete(node):
            return  # An item that the crawl did not read may hold the data.
        yield self.finding(
            node,
            "collection refers to no primary data: no asset with the data role on the"
            " collection or its items, and no partition:glob",
            json_pointer=json_pointer("assets"),
            fix_hint='add the data file as an asset with roles ["data"], on the collection'
            " for a single file or on each item for several",
        )


class ItemDataRule(Rule):
    """Every item carries an asset with the data role (core.md, Items)."""

    id = "PTL-AST-008"
    spec_ids = ("PORTO-CORE-083",)
    default_severity = Severity.ERROR
    description = "every item must carry at least one asset with the data role"
    kinds = ("item",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        # Any data asset counts, a PMTiles one included (PORTO-CORE-083).
        if any("data" in roles_of(asset) for _, _, asset in assets_of(node)):
            return
        yield self.finding(
            node,
            "item carries no asset with the data role",
            json_pointer=json_pointer("assets"),
            fix_hint='add the item\'s data file as an asset with roles ["data"]',
        )


class ChecksumMultihashRule(Rule):
    """file:checksum values are multihash-encoded."""

    id = "PTL-AST-004"
    spec_ids = ("PORTO-CORE-029",)
    default_severity = Severity.ERROR
    description = "file:checksum must be multihash-encoded, not a raw digest string"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            checksum = asset.get("file:checksum")
            if checksum is None:
                continue  # PTL-AST-003 reports the absence
            if not is_well_formed_multihash(checksum):
                yield self.finding(
                    node,
                    f"asset '{key}' file:checksum is not a well-formed multihash",
                    json_pointer=json_pointer("file:checksum", prefix=pointer),
                    fix_hint="prefix the digest with the multihash code and length, "
                    "e.g. '1220' + sha256 hex",
                    actual=checksum,
                )


class PMTilesDataRule(Rule):
    """PMTiles renders GeoParquet owned by the same collection; raster PMTiles get no exemption.

    Checked once per collection; item visits handle only orphans with no collection.
    """

    id = "PTL-AST-009"
    spec_ids = ("PORTO-FMT-062",)
    default_severity = Severity.ERROR
    description = "PMTiles assets must carry visual and reference their collection's GeoParquet"
    kinds = ("collection", "item")

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        if node.kind == "item":
            # Collection checks visit their own items; retain orphan diagnostics.
            if graph.enclosing_collection_of(node) is None:
                yield from self._check_assets(node, graph.has_lost_collection(node))
            return
        reference = _has_geoparquet_reference(node, graph) or graph.is_incomplete(node)
        for owner in [node, *graph.items_of(node)]:
            yield from self._check_assets(owner, reference)

    def _check_assets(self, node: Node, reference: bool) -> Iterable[Finding]:
        for pointer, key, asset in assets_of(node):
            if not is_pmtiles_asset(asset) or is_source_asset(asset):
                continue  # an upstream original is exempt (PORTO-FMT-045)
            if "visual" not in roles_of(asset):
                yield self.finding(
                    node,
                    f"PMTiles asset '{key}' has no visual role",
                    json_pointer=json_pointer("roles", prefix=pointer),
                    fix_hint="add visual to the PMTiles asset's roles",
                )
            if not reference:
                yield self.finding(
                    node,
                    f"PMTiles asset '{key}' has no GeoParquet reference in its collection",
                    json_pointer=pointer,
                    fix_hint="register the rendered GeoParquet as a data asset on the same"
                    " collection or its items, or set the collection's partition:glob;"
                    " for a raster basemap, publish the COG and let a tile service"
                    " serve the tiles",
                )


def _reference_has_geometry(owner: Node, asset: dict[str, Any], collection: Node) -> bool:
    return declares_geometry(owner, asset, collection) is not False


def _has_geoparquet_reference(collection: Node, graph: CatalogGraph) -> bool:
    """Accept references unless declared columns positively exclude geometry."""
    glob = collection.data.get("partition:glob")
    if (
        isinstance(glob, str)
        and glob.strip()
        and _reference_has_geometry(collection, {}, collection)
    ):
        return True
    return any(
        "data" in roles_of(asset)
        and asset.get("type") == "application/vnd.apache.parquet"
        and not is_pmtiles_asset(asset)
        and _reference_has_geometry(owner, asset, collection)
        for owner in [collection, *graph.items_of(collection)]
        for _, _, asset in assets_of(owner)
    )
