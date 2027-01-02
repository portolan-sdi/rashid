"""Validation runner: build the graph, run the rules, produce a report."""

from __future__ import annotations

import dataclasses
import difflib
import logging
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import Any

from rashid_core import _store, _trace
from rashid_core._absence import find_absences
from rashid_core._guides import GUIDE_LINK_ID
from rashid_core._href import (
    is_catalog_url,
    normalize_live_base,
    shown_text,
    shown_url,
    split_catalog_url,
)
from rashid_core._jsonschema import SchemaError
from rashid_core._not_checked import (
    collections_not_read,
    disabled_rules,
    files_not_read,
    schemas_not_fetched,
    schemas_not_used,
)
from rashid_core._profile import declared_schema_uris
from rashid_core.catalog import ROOT_CATALOG, UNREADABLE, CatalogGraph
from rashid_core.config import RulesConfig
from rashid_core.data import ReaderFactory as DataReaderFactory
from rashid_core.data import Validator as DataValidator
from rashid_core.data import no_grid_downloads, validate_data
from rashid_core.data.reader import FilesystemHttpReader, LocalOnlyReader
from rashid_core.extensions import validate_extensions
from rashid_core.ids import DAT_RASTER_BASE, GEN_MISSING_ROOT, GEN_PARTIAL_TREE, GEN_UNPARSEABLE
from rashid_core.live import Prober as LiveProber
from rashid_core.live import validate_live
from rashid_core.model import Finding, Severity
from rashid_core.registry import DEFAULT_RULES, check_ids, is_incubating
from rashid_core.remote import (
    DEFAULT_MAX_DOCUMENTS,
    Crawl,
    Fetcher,
    FetchError,
    crawl,
)
from rashid_core.report import DataCoverage, LiveCoverage, Report
from rashid_core.rule import Rule
from rashid_core.schema import validate_schema
from rashid_core.structural import validate_structural

log = logging.getLogger(__name__)


# Structural/schema validators map one object's raw JSON to schema errors.
_Validator = Callable[[dict[str, Any]], list[SchemaError]]


@dataclasses.dataclass(frozen=True, kw_only=True)
class ValidationOptions:
    """Validation settings and optional adapters shared by local and HTTPS inputs.

    ``rules=None`` selects default rules (empty skips them); ``live=None`` means on for URLs only.
    """

    #: Disabled rule ids. PTL-STR-001, PTL-EXT-001, PTL-SCH-001, or all PTL-DAT or PTL-LIV ids skip a pass.
    config: RulesConfig | None = None
    rules: Sequence[Rule] | None = None
    #: The offline STAC 1.1.0 core-schema pass.
    structural: bool = True
    structural_validator: _Validator | None = None
    #: Validate each declared extension against its registry-pinned schema; unlisted ones get a
    #: PTL-EXT-002 info, or with ``schema_allow_network`` are fetched and validated.
    extensions: bool = True
    #: The Portolan profile schema pass; off by default because it overlaps the metadata pass.
    schema: bool = False
    schema_validator: _Validator | None = None
    #: Fetch a profile schema the wheel lacks, or an unlisted extension's schema, over https.
    schema_allow_network: bool = False
    #: Profile URI to parsed schema; these take precedence over bundled and fetched copies.
    schema_map: Mapping[str, dict[str, Any]] | None = None
    #: Read asset bytes to check checksum, size, format, and spatial metadata.
    data: bool = True
    data_validator: DataValidator | None = None
    #: Which assets the data pass may read; ``LocalOnlyReader`` keeps it to files in the tree.
    data_reader_factory: DataReaderFactory | None = None
    #: Collection ids; the data and live passes check only these collections and their items.
    #: Every other check still covers the whole catalog, and an unknown id raises ``ValueError``.
    collections: Sequence[str] = ()
    #: Send no request; raises ``ValueError`` with a URL, ``live``, or ``schema_allow_network``.
    #: A reader or a validator of your own has to keep to it itself.
    offline: bool = False
    #: Decode every full-resolution COG block for ``PTL-DAT-024``; reads each raster in full.
    deep_raster: bool = False
    #: Probe hosting for range and CORS; ``None`` means on for a catalog URL, off on disk.
    live: bool | None = None
    #: A replacement prober; its ``head`` must be thread-safe.
    live_prober: LiveProber | None = None
    #: The https URL the root is published under; else the catalog URL, else the root ``self`` link.
    live_base_url: str | None = None
    #: Report a file of the publish host that does not answer as an error, not a warning.
    live_strict: bool = False
    #: A replacement document fetcher for a catalog URL, chiefly for tests.
    fetcher: Fetcher | None = None
    #: The most documents a crawl of a catalog URL fetches.
    max_documents: int = DEFAULT_MAX_DOCUMENTS


class UnknownCollectionError(ValueError):
    """``collections`` has an id that no readable collection of the catalog has."""


def _select(graph: CatalogGraph, ids: Sequence[str]) -> None:
    """Limit the file and hosting checks to the collections with these ids, and to their items."""
    if not ids:
        return
    chosen = [node for node in graph.iter("collection") if node.data.get("id") in ids]
    known = sorted({i for n in graph.iter("collection") if isinstance(i := n.data.get("id"), str)})
    # A file or a document that was not read can be the collection, and its own finding says why.
    lost = any(path.suffix == ".json" for path in graph.unread)
    partial = lost or any(n.parse_error or n.kind == "unknown" for n in graph.iter())
    unmatched = sorted(set(ids) - set(known))
    graph.unmatched = tuple(unmatched) if partial else ()
    for unknown in () if partial else unmatched:
        near = [repr(i) for i in difflib.get_close_matches(unknown, known, n=3) or known[:3]]
        raise UnknownCollectionError(
            f"the catalog has no collection with the id {unknown!r}"
            + (f"; it has {len(known)}, such as {', '.join(near)}" if near else "")
        )
    nodes = chain(chosen, *(graph.items_of(node) for node in chosen))
    graph.selected = frozenset(node.path for node in nodes)


def _data_scope(options: ValidationOptions) -> str | None:
    """What the data pass could read; only rashid's own readers and validator make that known."""
    factory = options.data_reader_factory
    if options.data_validator is None and factory is LocalOnlyReader:
        return "local"
    if options.data_validator is None and (factory is None or factory is FilesystemHttpReader):
        return "all"
    return None


def _runs_live(config: RulesConfig, options: ValidationOptions) -> bool:
    return bool(options.live) and not config.disabled >= check_ids("live", enables_pass_only=True)


def _optional_passes(
    graph: CatalogGraph,
    config: RulesConfig,
    options: ValidationOptions,
    *,
    known_statuses: Mapping[str, int] | None = None,
    coverage: LiveCoverage,
) -> tuple[list[Finding], list[str]]:
    """Run the structural, extension, schema, data, and live passes, honouring disable ids.

    Also returns the name of each pass that ran. The live pass fills in ``coverage``.
    """
    ran: list[str] = []
    findings: list[Finding] = []
    if options.structural and not config.disabled >= check_ids(
        "structural", enables_pass_only=True
    ):
        ran.append("structural")
        findings.extend(
            _stage("structural", lambda: validate_structural(graph, options.structural_validator))
        )
    if options.extensions and not config.disabled >= check_ids(
        "extensions", enables_pass_only=True
    ):
        ran.append("extensions")
        findings.extend(
            f
            for f in _stage(
                "extensions",
                lambda: validate_extensions(
                    graph,
                    allow_network=options.schema_allow_network,
                    offline=options.offline,
                ),
            )
            if f.rule_id not in config.disabled
        )
    if options.schema and not config.disabled >= check_ids("schema", enables_pass_only=True):
        ran.append("schema")
        findings.extend(
            f
            for f in _stage(
                "schema",
                lambda: validate_schema(
                    graph,
                    options.schema_validator,
                    allow_network=options.schema_allow_network,
                    schema_map=options.schema_map,
                ),
            )
            if f.rule_id not in config.disabled
        )
    data_checks = check_ids("data", enables_pass_only=True)
    if not options.deep_raster:
        data_checks -= {DAT_RASTER_BASE}
    if options.data and not config.disabled >= data_checks:
        ran.append("data")
        with no_grid_downloads() if options.offline else nullcontext():
            found = _stage(
                "data",
                lambda: validate_data(
                    graph,
                    options.data_validator,
                    reader_factory=options.data_reader_factory,
                    deep_raster=options.deep_raster,
                ),
            )
        findings.extend(f for f in found if f.rule_id not in config.disabled)
    if _runs_live(config, options):
        ran.append("live")
        findings.extend(
            f
            for f in _stage(
                "live",
                lambda: validate_live(
                    graph,
                    options.live_prober,
                    base_url=options.live_base_url,
                    known_statuses=known_statuses,
                    coverage=coverage,
                    strict=options.live_strict,
                ),
            )
            if f.rule_id not in config.disabled
        )
    return findings, ran


def _stage(name: str, run: Callable[[], Iterable[Finding]]) -> list[Finding]:
    """Run one pass inside a span called ``name``, and log what it found."""
    log.debug("%s: start", name)
    with _trace.span(name):
        found = list(run())
    log.debug("%s: %d finding(s)", name, len(found))
    return found


def _offline(options: ValidationOptions, *, url_mode: bool) -> ValidationOptions:
    """The options with a reader that sends no request."""
    if url_mode or options.live or options.schema_allow_network:
        raise ValueError("offline allows no catalog URL, no live pass, and no schema_allow_network")
    if options.data_reader_factory in (None, FilesystemHttpReader):
        return dataclasses.replace(options, data_reader_factory=LocalOnlyReader)
    return options


def validate(
    catalog_path: Path | str,
    *,
    options: ValidationOptions | None = None,
) -> Report:
    """Validate a Portolan catalog tree on disk, or the https URL it is published under.

    Settings are :class:`ValidationOptions` fields. A URL is crawled into a temporary tree first.
    """
    options = options or ValidationOptions()
    config = options.config or RulesConfig()
    url_mode = isinstance(catalog_path, str) and is_catalog_url(catalog_path)
    # Resolve the input-dependent default without mutating the caller's options.
    options = dataclasses.replace(
        options, live=(options.live is not False) if url_mode else bool(options.live)
    )
    if options.live_strict and not options.live:
        raise ValueError("live_strict needs the live pass, so set live to True")
    if options.collections and not (options.data or options.live):
        raise ValueError("collections limits the data and live passes, and neither of them is on")
    if options.offline:
        options = _offline(options, url_mode=url_mode)
    if url_mode:
        return _validate_url(str(catalog_path), config, options)

    root = Path(catalog_path)

    # Accept the root catalog.json, which names its directory; refuse other files, or a
    # subcatalog's collection.json would silently validate as a catalog root.
    if root.is_file() and root.name == ROOT_CATALOG.name:
        root = root.parent

    if not root.is_dir():
        return Report(
            findings=[
                Finding(
                    rule_id=GEN_MISSING_ROOT,
                    severity=Severity.ERROR,
                    message=(
                        f"catalog root is not a directory: {root}"
                        f" (pass the catalog directory or its {ROOT_CATALOG})"
                    ),
                    path=".",
                )
            ]
        )

    graph = _load(root)
    return _validate_graph(graph, config, options)


def _load(root: Path) -> CatalogGraph:
    with _trace.span("load"):
        graph = CatalogGraph.load(root)
    log.debug("load: %d object(s) under %s", len(graph.nodes), root)
    return graph


def _validate_url(
    url: str,
    config: RulesConfig,
    options: ValidationOptions,
) -> Report:
    """Fetch the published tree under ``url`` into a temporary directory and validate it."""
    base, root_url = split_catalog_url(url)
    with tempfile.TemporaryDirectory(prefix="rashid-") as tmp:
        try:
            with _trace.span("crawl"):
                crawled = crawl(
                    base, Path(tmp), options.fetcher, max_documents=options.max_documents
                )
        except FetchError as exc:
            return _missing_root(f"root catalog.json cannot be fetched: {exc}")
        status = crawled.statuses.get(root_url)
        if status is None:  # pragma: no cover - crawl raises FetchError for the root
            return _missing_root(
                f"root catalog.json cannot be fetched: GET {shown_url(root_url)} failed"
            )
        if not _store.is_success(status):
            return _missing_root(
                f"root catalog.json cannot be fetched: GET {shown_url(root_url)} returned {status}"
            )
        graph = _load(Path(tmp))
        graph.base_url = base
        graph.keep_failed_items()  # The base decides which file an item link names.
        graph.unread = frozenset(PurePosixPath(path) for path in crawled.unread)
        graph.absent = frozenset(PurePosixPath(path) for path in crawled.absent)
        rules = DEFAULT_RULES if options.rules is None else options.rules
        graph.asks_guides = GUIDE_LINK_ID not in config.disabled and any(
            rule.id == GUIDE_LINK_ID for rule in rules
        )
        unasked = graph.asks_guides and not _runs_live(config, options)
        return _validate_graph(
            graph,
            config,
            options,
            known_statuses={
                url: answer for url, answer in crawled.statuses.items() if url not in crawled.errors
            },
            preamble=_partial_tree_findings(crawled, root_url, unasked=unasked),
        )


def _missing_root(detail: str) -> Report:
    return Report(
        findings=[
            Finding(
                rule_id=GEN_MISSING_ROOT,
                severity=Severity.ERROR,
                message=detail,
                path=str(ROOT_CATALOG),
            )
        ]
    )


def _partial_tree_findings(crawled: Crawl, root_url: str, *, unasked: bool) -> list[Finding]:
    """What a tree assembled from links cannot show: one info, and a warning per gap in the crawl.

    Every crawl misses unlinked objects (``PTL-LNK-002``) and scene files (``PTL-COL-005``).
    """
    guides = "; the live pass is off, so the links in README.md and AGENTS.md are not checked"
    findings = [
        Finding(
            rule_id=GEN_PARTIAL_TREE,
            severity=Severity.INFO,
            message=(
                f"catalog read by following links from {shown_url(root_url)}: {crawled.documents}"
                " document(s); a file no link names is invisible, so PTL-LNK-002 cannot"
                " report an unlinked object and PTL-COL-005 cannot see undeclared scene files"
                f"{guides if unasked else ''}"
            ),
            path=".",
            fix_hint="sync the tree to disk and run rashid check on the directory for the full view",
        )
    ]
    if crawled.capped:
        findings.append(
            Finding(
                rule_id=GEN_PARTIAL_TREE,
                severity=Severity.WARNING,
                message=(
                    f"crawl stopped at {crawled.documents} documents;"
                    f" {crawled.over_limit} more linked document(s) were"
                    " not read, and rashid does not judge the links to them"
                ),
                path=".",
                fix_hint="sync the tree to disk and run rashid check on the directory",
            )
        )
    for failed_url, error in sorted(crawled.errors.items()):
        findings.append(
            Finding(
                rule_id=GEN_PARTIAL_TREE,
                severity=Severity.WARNING,
                message=f"document could not be read: {shown_url(failed_url)}: {shown_text(error, failed_url)}",
                path=str(ROOT_CATALOG),
                fix_hint=f"check that the host serves {shown_url(failed_url)} as a plain https document",
            )
        )
    return findings


def cap_incubating(findings: Sequence[Finding]) -> list[Finding]:
    """Soften every finding from an incubating check to WARNING at most.

    Incubating rules sit outside conformance; capping here, after overrides, covers every pass.
    """
    return [
        dataclasses.replace(f, severity=Severity.WARNING)
        if f.severity is Severity.ERROR and is_incubating(f.rule_id)
        else f
        for f in findings
    ]


def _run_rules(graph: CatalogGraph, rules: Sequence[Rule], config: RulesConfig) -> list[Finding]:
    """Every enabled rule over every object of the kinds it reads.

    The node-check counter is added once at the end, so counting costs nothing in the loop.
    """
    findings: list[Finding] = []
    checks = 0
    for rule in rules:
        if rule.id in config.disabled:
            continue
        if not rule.kinds:
            checks += 1
            findings.extend(rule.check_graph(graph))
            continue
        for node in graph.iter(*rule.kinds):
            if node.parse_error is not None:
                continue
            checks += 1
            findings.extend(rule.check(node, graph))
    _trace.count("rules.checks", checks)
    return findings


def _validate_graph(
    graph: CatalogGraph,
    config: RulesConfig,
    options: ValidationOptions,
    *,
    preamble: Sequence[Finding] = (),
    known_statuses: Mapping[str, int] | None = None,
) -> Report:
    """Run every rule and every requested pass over a loaded graph."""
    findings: list[Finding] = list(preamble)
    if options.live_base_url is not None:
        graph.live_base_url = normalize_live_base(options.live_base_url)

    root_node = graph.nodes.get(ROOT_CATALOG)
    if root_node is None or graph.root is None:
        detail = (
            f"root catalog.json cannot be parsed: {root_node.parse_error}"
            if root_node is not None and root_node.parse_error
            else "root catalog.json is missing or is not a STAC Catalog"
        )
        return Report(
            findings=[
                Finding(
                    rule_id=GEN_MISSING_ROOT,
                    severity=Severity.ERROR,
                    message=detail,
                    path=str(ROOT_CATALOG),
                )
            ],
            files_checked=len(graph.nodes),
        )

    findings.extend(
        Finding(
            rule_id=GEN_UNPARSEABLE,
            severity=Severity.ERROR,
            message=(
                node.parse_error
                if node.parse_error.startswith(UNREADABLE)
                else f"file is not valid JSON: {node.parse_error}"
            ),
            path=str(node.path),
        )
        for node in graph.iter()
        if node.parse_error is not None
    )

    rules = options.rules
    if rules is None:
        rules = DEFAULT_RULES

    _select(graph, options.collections)
    find_absences(graph)
    findings.extend(_stage("rules", lambda: _run_rules(graph, rules, config)))
    coverage = LiveCoverage()
    found, ran = _optional_passes(
        graph, config, options, known_statuses=known_statuses, coverage=coverage
    )
    findings.extend(found)

    if config.severity_overrides:
        findings = [
            dataclasses.replace(f, severity=config.severity_overrides[f.rule_id])
            if f.rule_id in config.severity_overrides
            else f
            for f in findings
        ]

    findings = cap_incubating(findings)
    findings.sort(key=lambda f: (f.path, f.rule_id, f.message))
    declared = declared_schema_uris(graph.root)
    scope = _data_scope(options) if "data" in ran else "none"
    return Report(
        findings=findings,
        files_checked=len(graph.nodes),
        declared_profile=declared[0] if len(declared) == 1 else None,
        passes=("metadata", *ran),
        live=coverage if "live" in ran else None,
        data=DataCoverage(scope),
        not_checked=[
            *collections_not_read(graph, ran),
            *files_not_read(graph, scope, disabled=options.data, offline=options.offline),
            *(schemas_not_fetched(graph) if options.offline and "extensions" in ran else ()),
            *schemas_not_used(graph, structural=options.structural, extensions=options.extensions),
            *disabled_rules(config, rules),
        ],
    )
