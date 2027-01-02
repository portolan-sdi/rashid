# rashid

[![PyPI](https://img.shields.io/pypi/v/rashid.svg)](https://pypi.org/project/rashid/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/portolan-sdi/rashid/actions/workflows/ci.yml/badge.svg)](https://github.com/portolan-sdi/rashid/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

rashid checks whether a [Portolan](https://www.portolan-sdi.org/) catalog follows the specification.

Give it a catalog directory, its root `catalog.json`, or the URL of a published catalog. rashid checks the metadata, structure, asset bytes, and hosting. It reports each problem with a stable rule ID.

The name comes from the Arabic root ر ش د. Its participles رَاشِدٌ and رَشِيدٌ mean ["taking, or following, a right way or course or direction"](https://arabiclexicon.hawramani.com/?p=5472#205af1).

## Install

Install `rashid` for the full command, including asset byte validation:

```bash
uv tool install rashid
```

For a light installation, install `rashid-core` without the geospatial libraries:

```bash
pip install rashid-core
python -m rashid_core check --no-data path/to/catalog
```

`rashid-core` provides the Python library and module entry point. Only `rashid` installs the `rashid` console command.
Core still checks checksums, sizes, file signatures, and Zarr metadata by default.
It reports `PTL-DAT-000` when geospatial checks cannot run.
Install `rashid-core[data]` to add geospatial validation, or install `rashid` for the full tool.
Both distributions require Python 3.11 or later.

## Upgrade from 0.4

| Before | After |
|---|---|
| `from rashid import validate` | `from rashid_core import validate` |
| `rashid.api` and internal modules such as `rashid.catalog` | `rashid_core.api` |
| `rashid` as a library dependency | `rashid-core`, or `rashid-core[data]` for the data checks |
| `logging.getLogger("rashid")` | `logging.getLogger("rashid_core")` |

## Check a Catalog

```bash
rashid check path/to/catalog
```

Exit code `0` means the catalog breaks no MUST requirement. Exit code `1` means it breaks at least one.

By default, rashid checks:

- Portolan metadata requirements.
- STAC 1.1.0 core structure with schemas included in the package.
- Local and remote asset bytes against their metadata and format rules.

Use `--no-data` when you only need a metadata and structure result. Use `--data-scope local` to keep byte checks inside the catalog directory.

```bash
rashid check path/to/catalog --data-scope local
```

Use `--offline` to send no request at all. The report lists what it could not check.

Use `--collection` to check the files of one collection after an edit. Repeat the option for more collections. The metadata checks still cover the whole catalog.

```bash
rashid check path/to/catalog --collection roads
```

## Check a published catalog

Give `rashid check` the URL of the root `catalog.json`, or of the directory that holds it.

```bash
rashid check https://data.example.org/my-catalog/catalog.json
```

rashid fetches the root catalog and follows its `child`, `item`, and JSON `alternate` links. It fetches `AGENTS.md` and `README.md` beside each catalog and collection. It then runs the same passes as for a directory. The URL is the publish base, so the hosting checks run by default: HTTP range support on COG, Parquet, PMTiles, and COPC assets, CORS on every host, and one HEAD for each link target that the crawl did not fetch. A `child` or `item` link that answers `404` on the host is a `PTL-LIV-006` error. A root `self` link that points to a different location is a `PTL-LIV-007` warning.

A crawl reads only the documents that links point to. rashid reports this limit once as a `PTL-GEN-002` information finding. So `PTL-LNK-002` cannot report an object without an inbound link, and `PTL-COL-005` cannot report scene files beside a collection. Sync the tree to disk and check the directory for the full view.

Use `--live` to run the hosting checks on a directory. rashid reads the publish base from the root catalog's absolute `self` link. When the root has no `self` link, pass `--live-base-url`.

```bash
rashid check path/to/catalog --live
rashid check path/to/catalog --live --live-base-url https://data.example.org/my-catalog/
```

An asset that the publish host does not answer for is a warning. Add `--live-strict` to make it an error.

Use `--json` for a machine-readable report.

## Read the Report

Each finding contains a rule ID, severity, message, and file path. MUST requirements produce errors, and SHOULD requirements produce warnings.

A catalog can produce thousands of similar findings. After 50 findings, rashid groups results by rule and shows representative examples.

Use `--all` to list every finding. Use `--summary` to group any report by rule. JSON output always contains the complete `findings` array and a `summary.by_rule` object.

## Choose Additional Checks

rashid provides six separate validation passes:

- **Metadata** checks Portolan requirements in catalog JSON.
- **Structural** checks STAC 1.1.0 core structure offline.
- **Extension** checks each object against the schemas of the STAC extensions it declares, offline.
- **Schema** checks each object against the packaged Portolan profile schema.
- **Data** reads asset bytes and verifies checksums, sizes, formats, and extents.
- **Live hosting** checks HTTP range support and CORS on the publisher's servers.

Metadata, structural, extension, and data checks run by default. The live hosting pass also runs by default for a catalog URL. Use `--schema` as a cross-check against the published profile schema. Use `--live` to run the hosting checks on a directory.

To validate a draft profile before its release, use `--schema-map URI=PATH` with `--schema`:

```bash
rashid check path/to/catalog --schema \
  --schema-map https://schemas.portolan-sdi.org/portolan/v0.3.0/schema.json=path/to/schema.json
```

The URI must match the profile URI in the root catalog and must not contain `=`. The local JSON object overrides bundled and fetched schemas for that run. A `$ref` to a URL in it needs `--schema-allow-network`. Repeat `--schema-map` for more URIs. Each later mapping for a URI replaces its earlier mapping. A malformed mapping, unreadable file, or invalid JSON produces a usage error. `--schema-map` also requires `--schema`. Each unused URI produces a `PTL-SCH-002` warning with the selected and declared profile URIs.

The extension pass uses the versions that the profile's extension registry pins. rashid packages those schemas, so a catalog at the pinned versions needs no network. A catalog that declares an older version of a registered extension is checked against that version's schema, which rashid fetches over https. rashid reports an extension outside the registry as an info finding rather than validating it. Use `--schema-allow-network` to fetch and check such a schema.

If a pass cannot run, rashid reports a warning. It does not treat the skipped pass as successful.

For transfer details and every rule ID, see [the rule reference](docs/rules.md).

## Use rashid from Python

```python
from rashid_core import ValidationOptions, validate

report = validate("path/to/catalog")
published = validate("https://data.example.org/my-catalog/catalog.json")

for finding in report.errors:
    print(finding.message)
```

`validate()` uses the same default passes as the command-line interface. Pass settings through the frozen, keyword-only `ValidationOptions` dataclass. Use `validate(path, options=ValidationOptions(schema=True))` to enable the profile schema pass. For a URL, `live` is on unless the options set `live=False`. Set `extensions=False` to skip the extension pass.

Use `RulesConfig` to disable rules or change their severity.

```python
from rashid_core import RulesConfig, Severity, ValidationOptions, validate

config = RulesConfig(
    disabled=frozenset({"PTL-VIZ-004"}),
    severity_overrides={"PTL-TTL-002": Severity.ERROR},
)

report = validate("path/to/catalog", options=ValidationOptions(config=config))
```

The public `rashid_core.api` module also provides helpers for tools that repair catalogs. Names from this module remain available across 0.x releases. Other internal modules can change in a patch release.

## Documentation

- [Rule reference](docs/rules.md) describes every validation pass, rule group, and degraded-pass code.
- [Contributing guide](https://github.com/portolan-sdi/portolan-ops/blob/main/policies/CONTRIBUTING.md) explains how to propose a change to a Portolan project.
- [Development guide](docs/development.md) covers setup, tests, repository checks, profiling, and logs.
- [Portolan specification](https://github.com/portolan-sdi/portolan-spec) defines the requirements that rashid implements.

## License

rashid is available under the [Apache License 2.0](LICENSE).

<!-- ops-sync:begin — synced from portolan-sdi/portolan-ops. Edit there. -->
[![CI by RunsOn](https://img.shields.io/badge/CI%20by-RunsOn-blue)](https://runs-on.com/)
<!-- ops-sync:end -->
