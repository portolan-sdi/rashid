"""Thin Click CLI over the rashid validation library.

Exit codes: 0 when validation passed, 1 when errors were found, 2 on usage errors.
"""

from __future__ import annotations

import json as json_module
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import click

from rashid_core import ValidationOptions, _json, _profile, _trace
from rashid_core._href import is_catalog_url, is_uri_reference, normalize_live_base, split_href
from rashid_core.data.reader import LocalOnlyReader
from rashid_core.model import Severity
from rashid_core.report import LiveCoverage, Report
from rashid_core.runner import UnknownCollectionError, validate

_SEVERITY_TAGS = {
    Severity.ERROR: "error",
    Severity.WARNING: "warning",
    Severity.INFO: "info",
}

#: Findings listed one per line before the per-rule summary takes over: about a screenful.
_SUMMARY_THRESHOLD = 50

#: Findings quoted verbatim under each rule in the summary. Enough to show
#: whether a rule fires on one file or across the catalog.
_EXAMPLES_PER_RULE = 3


# One and many of each ``NotChecked.what``, then the end of the sentence for each reason.
_LEFT_OUT = {
    "catalogs": ("the hosted links of 1 catalog", "the hosted links of {} catalogs"),
    "collection_ids": ("the collection with 1 id", "the collections with {} ids"),
    "collections": ("{parts} of 1 of {total} collections", "{parts} of {} of {total} collections"),
    "assets": ("the file of 1 asset", "the files of {} assets"),
    "partition_globs": ("the files of 1 partition:glob", "the files of {} partition:glob values"),
    "remote_assets": ("1 remote asset", "{} remote assets"),
    "remote_partition_globs": (
        "the files of 1 remote partition:glob",
        "the files of {} remote partition:glob values",
    ),
    "files": ("1 file", "{} files"),
    "directories": ("1 directory", "{} directories"),
    "objects": ("the STAC schema of 1 object", "the STAC schemas of {} objects"),
    "extension_schemas": ("1 extension schema", "{} extension schemas"),
    "rules": ("1 rule", "{} rules"),
}
_REASONS = {
    "collection": ", because --collection names {named}",
    "not_found": ", because no file that rashid could read has it",
    "no_data": ", because --no-data skips them",
    "local_scope": ", because --data-scope local reads only local files",
    "no_structural": ", because --no-structural skips them",
    "no_extensions": ", because --no-extensions skips them",
    "offline": ", because --offline allows no requests",
    "gitignore": " that .gitignore leaves out",
    "pointer": " that git-annex or DVC keeps outside the catalog directory",
    "sparse_checkout": " that the sparse checkout leaves out",
    "absent": " that the catalog directory does not have",
    "directory": " that an asset names, because the checks read only files",
    "disabled": ", because the configuration disables the checks",
}
# What --collection leaves out, by pass.
_CHECKED = {"data": "the files", "live": "the hosting"}
_SIZES = "the sizes of the COG, Parquet, PMTiles, and COPC assets on the publish host"
# Without and with the live pass.
_ON_HOST = (
    f" Add --live to compare {_SIZES} without a download.",
    f" --live compares only {_SIZES}.",
)


class CatalogLocation(click.ParamType[Path | str]):
    """An existing local path, or the https URL a catalog is published under.

    A missing path is a usage error; a URL passes through for the runner (``PTL-GEN-000``).
    """

    name = "catalog"

    def convert(
        self, value: object, param: click.Parameter | None, ctx: click.Context | None
    ) -> Path | str:
        if isinstance(value, (Path, str)) and is_catalog_url(str(value)):
            return str(value)
        if str(value).lower().startswith("http://"):
            self.fail(f"{str(value)!r} is not https; only https catalog URLs are read.", param, ctx)
        path = Path(str(value))
        if not path.exists():
            self.fail(f"Path {str(value)!r} does not exist.", param, ctx)
        return path


class SchemaMapping(click.ParamType[tuple[str, dict[str, Any]]]):
    """An explicit profile URI and its local JSON schema object."""

    name = "schema mapping"

    def convert(
        self, value: object, param: click.Parameter | None, ctx: click.Context | None
    ) -> tuple[str, dict[str, Any]]:
        if isinstance(value, tuple):
            return value
        uri, separator, filename = str(value).partition("=")
        parsed = split_href(uri)
        if (
            not separator
            or not filename
            or not is_uri_reference(uri)
            or not parsed
            or not parsed.scheme
        ):
            self.fail("expected an absolute schema URI and local path as URI=PATH", param, ctx)
        try:
            schema = _json.loads(Path(filename).read_bytes())
        except OSError as exc:
            self.fail(f"cannot read schema file {filename!r}: {exc}", param, ctx)
        except ValueError as exc:
            self.fail(f"invalid JSON in schema file {filename!r}: {exc}", param, ctx)
        if not isinstance(schema, dict):
            self.fail(f"schema file {filename!r} must contain a JSON object", param, ctx)
        return uri.rstrip("#"), schema


def _print_version(ctx: click.Context, _param: click.Parameter, value: bool) -> None:
    """Print the package version, the bundled profile versions, and the spec commit."""
    if not value or ctx.resilient_parsing:
        return
    from rashid_core import _package

    versions = _profile.bundled_profile_versions()
    click.echo(f"rashid, version {_package.version()}")
    click.echo(f"Portolan profiles: {', '.join(versions)} (applies {versions[-1]})")
    click.echo(f"portolan-spec commit: {_profile.spec_commit() or 'unknown'}")
    ctx.exit()


@click.group()
@click.option(
    "--version",
    is_flag=True,
    expose_value=False,
    is_eager=True,
    callback=_print_version,
    help="Show the version, the bundled Portolan profile versions, and the spec commit.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Write log records to stderr: -v for INFO, -vv for DEBUG. This sets the log "
    "level only; it does not change which findings print. Same as RASHID_LOG.",
)
@click.option("-q", "--quiet", is_flag=True, help="Write only ERROR log records to stderr.")
@click.option(
    "--timings",
    is_flag=True,
    help="Time each stage. Prints a table to stderr, or adds a meta block to --json "
    "output. Same as RASHID_TIMINGS=1.",
)
@click.option(
    "--trace",
    "trace_path",
    metavar="PATH",
    default=None,
    help="Write a Chrome trace of every stage to PATH at exit; open it in "
    "https://ui.perfetto.dev. Same as RASHID_TRACE.",
)
@click.pass_context
def main(
    ctx: click.Context, verbose: int, quiet: bool, timings: bool, trace_path: str | None
) -> None:
    """rashid — validator and linter for Portolan catalogs."""
    if verbose and quiet:
        raise click.UsageError("--verbose and --quiet ask for opposite things.")
    if verbose or quiet:
        level = "error" if quiet else ("info" if verbose == 1 else "debug")
        log_file = os.environ.get(_trace.ENV_LOG_FILE) or None
        try:
            _trace.configure_logging(level, log_file)
        except OSError as exc:
            # The same message the import prints, so the user reads it once.
            _trace.warn_once(f"ignoring {_trace.ENV_LOG}/{_trace.ENV_LOG_FILE}: {exc}")
            _trace.configure_logging(level)
    timings_mode = "on" if timings else _trace.env_timings()
    if timings_mode is not None and not _trace.enabled():
        _trace.enable(timings_mode)
    if trace_path is not None:
        try:
            _trace.trace_to(trace_path)
        except OSError as exc:
            raise click.BadParameter(str(exc), param_hint="--trace") from exc
    # --trace turns spans on too, but only timings ask for the table or meta block.
    ctx.obj = {"timings": timings_mode is not None}


def _check_live_options(
    catalog: Path | str, *, live: bool | None, base_url: str | None, strict: bool
) -> None:
    from_url = isinstance(catalog, str)
    if strict and not (from_url if live is None else live):
        raise click.UsageError("--live-strict requires the hosting checks; pass --live.")
    if base_url is not None and from_url:
        raise click.UsageError(
            "--live-base-url is not needed with a catalog URL; the URL is the base."
        )


def _check_scope_options(
    catalog: Path | str, *, data: bool, data_scope: str, live: bool | None, by_collection: bool
) -> None:
    from_url = isinstance(catalog, str)
    if data_scope != "all" and not data:
        raise click.UsageError("--data-scope and --no-data ask for opposite things.")
    if data_scope != "all" and from_url:
        raise click.UsageError("--data-scope local reads the tree on disk; a catalog URL has none.")
    if by_collection and not data and not (from_url if live is None else live):
        raise click.UsageError(
            "--collection limits the byte checks and the hosting checks, and --no-data without"
            " --live runs neither."
        )


def _check_offline(catalog: Path | str, *, live: bool | None, schema_allow_network: bool) -> None:
    for given, name in (
        (isinstance(catalog, str), "a catalog URL"),
        (live, "--live"),
        (schema_allow_network, "--schema-allow-network"),
    ):
        if given:
            raise click.UsageError(f"--offline allows no requests, and {name} needs them.")


def _publish_base(_ctx: click.Context, _param: click.Parameter, value: str | None) -> str | None:
    try:
        return None if value is None else normalize_live_base(value)
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc


@contextmanager
def _usage_error(error: type[ValueError], option: str) -> Iterator[None]:
    """Report ``error`` as a wrong value of ``option``."""
    try:
        yield
    except error as exc:
        raise click.BadParameter(str(exc), param_hint=option) from exc


@main.command()
@click.argument("catalog", type=CatalogLocation(), metavar="CATALOG")
@click.option("--json", "as_json", is_flag=True, help="Emit the report as JSON.")
@click.option(
    "--structural/--no-structural",
    default=True,
    help="Run the STAC 1.1.0 structural pass against the bundled schemas (offline).",
)
@click.option(
    "--extensions/--no-extensions",
    "extensions",
    default=True,
    help="Validate every object against the schemas of the STAC extensions it "
    "declares. Pinned versions use bundled schemas; an older version of a "
    "registered extension is fetched over https.",
)
@click.option(
    "--schema/--no-schema",
    "schema",
    default=False,
    help="Also validate against the bundled Portolan profile schema (offline).",
)
@click.option(
    "--schema-map",
    type=SchemaMapping(),
    multiple=True,
    metavar="URI=PATH",
    help="Use a local JSON file for a profile schema URI with --schema. Repeat for "
    "more URIs. The URI must not contain '='. Later mappings replace earlier ones. "
    "Overrides bundled and fetched copies. Unused mappings produce a warning.",
)
@click.option(
    "--schema-allow-network",
    is_flag=True,
    help="Fetch a schema this build does not bundle over https: an unbundled "
    "profile version, or an extension the registry does not pin.",
)
@click.option(
    "--data/--no-data",
    "data",
    default=True,
    help="Verify asset bytes: checksum, size, format, extent (reads every asset; "
    "network for remote hrefs). On by default; --no-data skips. There is no partial check, "
    "because a checksum needs every byte of the file. Check files before you upload them.",
)
@click.option(
    "--data-scope",
    type=click.Choice(["all", "local"]),
    default="all",
    help="Which assets the byte checks may read: all (default), or local to check only "
    "the assets inside the catalog tree, leaving assets hosted elsewhere unread. A checksum "
    "needs every byte of the file, so check files before the upload. For files that are already "
    "hosted, use local with --live: it compares the sizes of the COG, Parquet, PMTiles, and COPC "
    "files on the publish host without a download.",
)
@click.option(
    "--collection",
    "collections",
    multiple=True,
    metavar="ID",
    help="Limit the byte checks and the hosting checks to the collection with this id and its "
    "items. Repeat for more. The metadata checks still cover the whole catalog, so their "
    "findings and the exit code stay the same.",
)
@click.option(
    "--offline",
    is_flag=True,
    help="Send no request. Assets on other hosts are not read, and the schema of an older "
    "extension version is not fetched. The report lists them as not checked.",
)
@click.option(
    "--full-scan",
    is_flag=True,
    help="Scan rasters and vectors in full: every block of each COG, and every geometry of each "
    "GeoParquet file. Finds a COG that lost its pixels but kept its overviews, a geometry of a "
    "type that the metadata does not declare, and a coordinate outside the declared bbox. Slow: "
    "reads every partition file too, so it can read a whole bucket over the network. Does not "
    "run by default.",
)
@click.option(
    "--live/--no-live",
    "live",
    default=None,
    help="Probe the servers behind the assets: HTTP range and CORS (needs network). "
    "When the publish base is known, also check that every linked document exists "
    "there. On by default for a catalog URL, off for a directory.",
)
@click.option(
    "--live-base-url",
    metavar="URL",
    callback=_publish_base,
    default=None,
    help="Publish base URL for a directory. Not needed for a catalog URL, nor when the "
    "root catalog carries an absolute self link.",
)
@click.option(
    "--live-strict",
    is_flag=True,
    help="Fail when a file on the publish host does not answer (429, 5xx except 501, or no connection). "
    "Without this flag, that is a warning for an asset.",
)
@click.option(
    "--all",
    "list_all",
    is_flag=True,
    help=f"List every finding, however many. Default up to {_SUMMARY_THRESHOLD}.",
)
@click.option(
    "--summary",
    "force_summary",
    is_flag=True,
    help="Count findings per rule instead of listing them.",
)
def check(  # noqa: PLR0913, PLR0917 - Click passes one argument per CLI option
    catalog: Path | str,
    as_json: bool,
    structural: bool,
    extensions: bool,
    schema: bool,
    schema_allow_network: bool,
    schema_map: tuple[tuple[str, dict[str, Any]], ...],
    data: bool,
    data_scope: str,
    collections: tuple[str, ...],
    offline: bool,
    full_scan: bool,
    live: bool | None,
    live_base_url: str | None,
    live_strict: bool,
    list_all: bool,
    force_summary: bool,
) -> None:
    """Validate CATALOG: the Portolan metadata pass, the STAC 1.1.0
    structural pass (unless --no-structural), and — with --schema / --data /
    --live — the bundled Portolan profile schema, the asset bytes, and the
    hosting servers.

    CATALOG is the catalog directory, or the catalog.json inside it, or the
    https URL the catalog is published under. For a URL rashid follows the
    links from the root catalog and runs the hosting checks by default."""
    if schema_map and not schema:
        raise click.UsageError("--schema-map requires --schema.")
    if list_all and force_summary:
        raise click.UsageError("--all and --summary ask for opposite things.")
    if full_scan and not data:
        raise click.UsageError("--full-scan and --no-data ask for opposite things.")
    _check_scope_options(
        catalog, data=data, data_scope=data_scope, live=live, by_collection=bool(collections)
    )
    _check_live_options(catalog, live=live, base_url=live_base_url, strict=live_strict)
    if offline:
        _check_offline(catalog, live=live, schema_allow_network=schema_allow_network)
    with _trace.span("check"), _usage_error(UnknownCollectionError, "--collection"):
        report = validate(
            catalog,
            options=ValidationOptions(
                structural=structural,
                extensions=extensions,
                schema=schema,
                schema_allow_network=schema_allow_network,
                schema_map=dict(schema_map),
                data=data,
                data_reader_factory=LocalOnlyReader if data_scope == "local" else None,
                collections=collections,
                offline=offline,
                full_scan=full_scan,
                live=live,
                live_base_url=live_base_url,
                live_strict=live_strict,
            ),
        )
    root = click.get_current_context().find_root().obj or {}
    show_timings = root.get("timings", False)
    if as_json:
        output = report.to_dict()
        if show_timings:
            from rashid_core import _package

            output["meta"] = _trace.meta(_package.version())
        click.echo(json_module.dumps(output, indent=2))
    else:
        _print_human(report, list_all=list_all, force_summary=force_summary)
        _print_not_checked(report, named=len(set(collections)), offline=offline)
        if report.live is not None:
            _print_coverage(report.live)
        if show_timings:
            click.echo(_trace.format_timings(_trace.timings()), err=True)
    raise SystemExit(0 if report.passed else 1)


def _print_human(report: Report, *, list_all: bool = False, force_summary: bool = False) -> None:
    """Render ``report`` for a person, listing or summarizing its findings.

    Above ``_SUMMARY_THRESHOLD`` findings the per-rule summary replaces the list unless ``--all``.
    """
    if not report.findings:
        click.echo(f"OK: {report.files_checked} files checked, no findings.")
        return
    collapsed = not list_all and (force_summary or len(report.findings) > _SUMMARY_THRESHOLD)
    if collapsed:
        _print_summary(report, note=not force_summary)
    else:
        _print_listing(report)


def _print_not_checked(report: Report, *, named: int, offline: bool) -> None:
    """One line for each reason that a run left something out, as the totals do not show it."""
    groups: dict[str, list[str]] = {}
    for left_out in report.not_checked:
        one, many = _LEFT_OUT[left_out.what]
        facts = {
            "parts": " and ".join(name for run, name in _CHECKED.items() if run in report.passes),
            "total": left_out.total,
        }
        phrase = (one if left_out.count == 1 else many).format(left_out.count, **facts)
        names = f" ({', '.join(left_out.names)})" if left_out.names else ""
        groups.setdefault(left_out.reason, []).append(phrase + names)
    for reason, phrases in groups.items():
        *most, last = phrases
        listed = f"{', '.join(most)} and {last}" if most else last
        on_host = reason in ("no_data", "local_scope") and not offline
        end = _ON_HOST[report.live is not None] if on_host else ""
        _echo_document_text(f"Not checked: {listed}{_REASONS[reason].format(named=named)}.{end}")


def _print_coverage(live: LiveCoverage) -> None:
    """One line on what the live pass could say about the declared assets."""
    fields = ("served", "absent", "denied", "unreachable", "other", "not_probed")
    counts = ((name.replace("_", " "), getattr(live, name)) for name in fields)
    shown = ", ".join(f"{count} {name}" for name, count in counts if count) or "none"
    click.echo(
        f"Live: {live.declared} asset(s) declared: {shown}."
        f" Size checked on {live.size_checked}, ranges on {live.range_checked}."
    )


def _echo_document_text(text: str) -> None:
    """Print text that quotes a document, with each character UTF-8 cannot hold as an escape."""
    click.echo(text.encode(errors="backslashreplace").decode())


def _print_listing(report: Report) -> None:
    """Every finding, grouped under the file it was found in."""
    current_path: str | None = None
    for finding in report.findings:
        if finding.path != current_path:
            current_path = finding.path
            _echo_document_text(finding.path)
        tag = _SEVERITY_TAGS[finding.severity]
        _echo_document_text(f"  {tag:<7} {finding.rule_id}  {finding.message}")
        if finding.fix_hint:
            _echo_document_text(f"          hint: {finding.fix_hint}")
    _print_counts(report)


def _print_summary(report: Report, *, note: bool) -> None:
    """One block per rule: how often it fired, and a few examples.

    ``note`` explains the collapse when rashid chose it rather than the caller.
    """
    _print_counts(report)
    if note:
        click.echo("Too many to list; showing a summary (--all to list every finding).")
    summaries = report.by_rule()
    tag_width = max(len(_SEVERITY_TAGS[s.severity]) for s in summaries)
    id_width = max(len(s.rule_id) for s in summaries)
    count_width = max(len(f"{s.count}x") for s in summaries)
    for summary in summaries:
        click.echo("")
        tag = _SEVERITY_TAGS[summary.severity]
        count = f"{summary.count}x"
        click.echo(
            f"{tag:<{tag_width}}  {summary.rule_id:<{id_width}}"
            f"  {count:>{count_width}}  {summary.description}".rstrip()
        )
        examples = [
            finding
            for finding in report.findings
            if finding.rule_id == summary.rule_id and finding.severity == summary.severity
        ][:_EXAMPLES_PER_RULE]
        for finding in examples:
            _echo_document_text(f"    {finding.path}: {finding.message}")
        remaining = summary.count - len(examples)
        if remaining:
            click.echo(f"    ... {remaining} more in {summary.file_count} files")


def _print_counts(report: Report) -> None:
    click.echo(
        f"{len(report.errors)} error(s), {len(report.warnings)} warning(s),"
        f" {len(report.infos)} info(s) across {report.files_checked} files."
    )
