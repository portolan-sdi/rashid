# Development

Use this guide to set up rashid, run checks, measure performance, and inspect logs. To propose a change, see the [Portolan contributing guide](https://github.com/portolan-sdi/portolan-ops/blob/main/policies/CONTRIBUTING.md).

## Setup

```bash
uv sync --all-packages --all-extras
uv run prek install
```

This installs both workspace distributions, development dependencies, and the geospatial stack.
All Python code is in `src/rashid_core/`; `meta/rashid/` holds the code-free metapackage and its console entry point.
Commit messages must follow [Conventional Commits](https://www.conventionalcommits.org), which Commitizen checks through the `commit-msg` hook.

## Local checks

Hooks run checks at commit and push time. CI runs both sets.

```bash
# On commit: ruff, ruff-format, codespell, actionlint,
# zizmor, jscpd, check-comments, and file hygiene
uv run prek run --all-files

# On push: deptry, vulture, import-linter, and strict mypy
# over src/rashid_core, scripts, and tests
uv run prek run --all-files --stage pre-push
```

[prek](https://github.com/j178/prek) reads `.pre-commit-config.yaml`. CI runs the same commands, so these checks apply even if you haven't installed the local hooks.

### Docstrings and comments

A docstring has at most 2 non-blank lines. A run of comment-only lines has at most 2 lines. Docstrings and comments hold no history: no issue numbers, dates, "used to", "no longer", "previously", or "formerly". Write the rationale and the history of a change in its commit and pull request bodies instead.

`scripts/check_comments.py` enforces these rules on Python files, `pyproject.toml`, `.pre-commit-config.yaml`, and the workflows. These exceptions apply:

- A line with a URL can name an issue. Record an upstream bug as a one-line comment with its URL.
- Click command and group docstrings are the `--help` text. They have no length cap and can show example dates.
- The `rashid_core.api` module docstring documents the public API and has no length cap.
- Pragma comments such as `# noqa` and `# nosec` do not count toward a comment block.
- The check skips the files that portolan-ops syncs.

```bash
uv run python scripts/check_comments.py src/rashid_core/api.py
```

## Tests

Tests require at least 90% coverage overall and on lines changed by a pull request.

```bash
uv run pytest -n 8             # Full suite, as in CI
uv run pytest -n 8 -m unit     # Fast, isolated tests
```

Tests use the `unit`, `integration`, and `network` markers. Network tests check live servers for the live pass and remote data validation, and skip when offline. Structural and schema validation use the schema closures vendored in `src/rashid_core/_schemas/` and require no network access.

### Property tests

`tests/property` uses [Hypothesis](https://hypothesis.readthedocs.io) to generate valid catalogs and check two properties. The catalogs in `strategies.py` have up to two levels of sub-catalogs and names that need escapes in an href. Some have a root `self` link and absolute links under it.

- `test_invariance.py`: a generated catalog has no findings, and still has none after changes the spec permits. These changes are the `MAY` forms in `permitted.py`, JSON key order and whitespace (RFC 8259), and asset keys (STAC 1.1.0).
- `test_rules_fire.py`: each check reports a catalog that its breaker built to violate it, and nowhere else. Breakers register through `@breaks` in `registry.py`, with the object path and JSON pointer of each finding they cause. The test compares the findings with those of the same catalog before the damage. It damages a drawn object, which can be in a translation or below an organizing catalog. No object can get a new finding unless it is the damaged one, or is above or below it. `test_rules_fire_data_live.py` does this for the data and live checks. A completeness test requires a breaker for every ID in `rashid_core.registry.CHECKS`, or a reason in `UNBREAKABLE`.

When you add a check, add its breaker and the sites of its findings. Only a fault of a whole host has no site (`None`), because rashid picks the file it reports on. When you add a `MAY` form, add it to `permitted.FORMS`.
The `HYPOTHESIS_PROFILE` environment variable selects a profile from `tests/conftest.py`: `default` runs 20 examples per test, and `ci` runs the same with derandomized examples. `nightly` draws new random examples and runs ten times as many, also for a test that sets its own `max_examples`.

`nightly-properties.yml` runs the `nightly` profile each night. A failure prints the smallest failing example and a `@reproduce_failure` line to paste above the test. The log also gives the seed of the run, which repeats all of it. Pin the example with `@example` when you fix the bug.

```bash
HYPOTHESIS_PROFILE=ci uv run pytest -n 8 tests/property
```

### Spec coverage

`tests/unit/test_spec_coverage.py` compares rashid's checks with the spec's requirements manifest. `scripts/vendor_spec_fixtures.py` copies the manifest from `specs/portolan/requirements.yaml` in portolan-spec to `tests/fixtures/requirements.yaml`. Each entry has a stable ID, an RFC 2119 severity, and an enforcement class. The class `validator` means that rashid must cite the requirement. The class `process` means that the requirement is not machine-checkable from the catalog or its bytes. Examples are publish-time behavior, upstream knowledge, and guidance. rashid can still cite such a requirement when a check finds some of its violations.

Metadata rules declare the IDs they enforce in `Rule.spec_ids`. The other passes declare them in `rashid_core.registry`. `rashid_core.registry.CHECKS` holds both, with the strongest severity that each check can emit. The gate requires that:

- At least one check cites each `validator` MUST and SHOULD.
- A check cites each `validator` MAY, or a permission test in `tests/unit/test_may_permissions.py` shows an empty report for the permitted form. The forms live in `tests/property/permitted.py`.
- A check cites each `process` requirement, or `_PROCESS_REASONS` gives the reason why no check does. No requirement has both.
- Each cited ID exists in the manifest.
- Each `validator` MUST has at least one ERROR check, and each `validator` SHOULD has at least one WARNING or ERROR check. `_SEVERITY_EXCEPTIONS` lists the MUSTs whose finding the spec itself sets to a warning.
- At least one test runs each check that cites a spec ID.

A requirement with `status: incubating` comes from `specs/incubating/`, and its findings are warnings at most. The registry refuses an ERROR declaration for such a check, and `rashid_core.runner.cap_incubating` also caps its findings.

The test reads the manifest with a regular expression. The spec repo enforces the field order of each entry, so rashid needs no YAML parser for it.

## Consolidation guardrails

These gates keep each consolidated concept at its owner ([#266](https://github.com/portolan-sdi/rashid/issues/266)).

| Gate | Enforced boundary |
|---|---|
| Ruff `TID251` | `_href.py` owns URL interpretation; `_store.py` owns requests and object stores. `_json.py` owns JSON loading; `_package.py` owns schema resources and installed versions. `data/formats/_files.py` owns readers and glob enumeration. |
| import-linter | Exhaustive layers start with `__main__` and order every package module. Metadata rules stay independent, cannot import transport, and are imported by the registry alone. Geospatial libraries are limited to `data/formats/`, which the data entry point alone imports. Click is limited to the CLI. |
| jscpd 5.2.1 | New Python clones in `src/rashid_core` and `tests` fail the commit hook. Fixtures and virtual environments are excluded. An empty scan fails. |
| Package split | `test_packaging.py` checks version agreement and the core dependency closure. `wheel-smoke` checks isolated wheels and upgrades from rashid 0.4.0. |
| API snapshot | `test_api.py` pins `rashid_core.api` and `rashid_core.__all__`, their defining objects, and callable signatures. Python defines the enum constructor signature. |
| Registry checks | Duplicate IDs fail registry construction. An AST scan compares emitted IDs with `CHECKS` and checks that pass declarations reuse the ID constants. |
| Pointer construction | An AST scan rejects hand-built pointers outside `model.py`: f-strings, addition, percent formatting, `.format`, and slash joins. Generic slash prefixes are checked in values assigned or passed as `pointer` or `json_pointer`. |
| Exemption ledger | `guardrail_exemptions.json` lists every Ruff per-file ignore code (including the #264 signature exemptions), import ignore, allowed importer, baseline, and strict xfail issue, with reasons. Tests pin their counts and reject stale entries. |
| Strict xfails | Tests for unresolved defects must reference an open issue that the PR does not close and use `strict=True`. After a fix, the test fails with XPASS until its xfail marker is removed. Ruff bans imperative `pytest.xfail`, including imported aliases, in tests too. |

`data/formats` owns geospatial readers; storage and Zarr checks remain in `data`.
`_href.py` also owns wire encoding. The import contracts have no ignored imports.
`remote.py` has no banned API use, so it needs no Ruff ignore. Production-only API bans live in `src/ruff.toml`; tests and developer scripts can construct raw fixtures without a blanket TID251 exemption.

The committed jscpd baseline accepts existing clones. Its fingerprint and clone counts may only decrease; `test_quality_config.py` pins the counts without running external tools. The archive self-test checks live fingerprints and rejects stale entries.
Because `origin/main` has no baseline yet, the fingerprint membership comparison becomes active after this PR merges.
After deleting duplication, regenerate it and lower the pinned counts in the same commit:

```bash
uvx jscpd@5.2.1 src/rashid_core tests --baseline .jscpd-baseline.json --update-baseline
```

The commit hook and CI run the same command with `--fail-on-new-clones 0` instead of `--update-baseline`.
CI also runs `scripts/gate_selftest.py` in a Linux job after installing the locked dependencies.
The pinned reusable workflow runs both hook stages; `test_quality_config.py` pins that caller and the jscpd hook.

After committing, prove the gates against injected faults:

```bash
uv run python scripts/gate_selftest.py
uv run python scripts/gate_selftest.py --fault duplicate-block
```

The script extracts `HEAD` with `git archive`, runs each gate on a clean copy, then injects its fault.
It checks banned APIs, import boundaries, duplication, API exports and signatures, duplicate and missing IDs, unexplained process requirements, pointer variants, baseline growth, loose and bare xfails, CI wiring, and exemption growth.
The self-test pins its fault count so dropping a case fails. Each fault must produce its specific diagnostic; syntax errors and clean-copy failures fail the self-test, which runs without modifying the working tree.

## Measuring performance

Use `scripts/profile.py` for repeatable performance measurements. The seeded scenarios in `tests/scenarios.py` generate the same catalogs on every run. Compare small and large scenarios to see how costs grow with catalog size.

```bash
uv run python scripts/profile.py metadata --mode counts
uv run python scripts/profile.py remote --size large --mode time
uv run python scripts/profile.py data --mode mem
uv run python scripts/profile.py remote-data --mode counts
uv run python scripts/profile.py metadata --mode import
uv run python scripts/profile.py metadata --size large --mode instr
```

Choose a scenario:

- `metadata` validates collections and items without reading asset bytes.
- `data` reads real GeoParquet and Cloud Optimized GeoTIFF files.
- `remote` serves the `metadata` catalog over local HTTPS and validates it by URL, with the live pass enabled.
- `remote-data` serves the `data` catalog over local HTTPS from a separate process and validates it by URL, with the data pass enabled. Each asset request waits 20 ms before the server answers, as a remote host would.

Add `--warm` to run the scenario once before measuring, excluding the initial schema load.

Choose a measurement mode:

| Mode | Output | Requirements |
|---|---|---|
| `counts` | Operation counts and stage timings | No extra packages |
| `time` | pyinstrument profile | Loaded automatically with `uv run --with` |
| `mem` | memray profile | Loaded automatically with `uv run --with`; unavailable on Windows |
| `import` | Slowest imports from `python -X importtime` | No extra packages |
| `instr` | Instruction counts from cachegrind | Install `valgrind` first |

The script pins the pyinstrument and memray versions; neither is a rashid dependency. Instruction counts vary less between runs than wall time. Profiler output goes to `.cache/profiles`.

The `counts` output includes every operation counter and the time spent in each stage:

```text
# metadata/small seed=0
json.parses                           147
rules.checks                        1,925
schema.rust_compiles                    3
schema.rust_passes                    103

span              calls      wall ms       cpu ms  peak rss MB
load                  1         14.3         14.3         38.9
rules                 1         23.0         23.0         38.9
structural            1         51.1         51.0         48.8
extensions            1          2.3          2.3         49.1
```

Use this script for performance comparisons. Custom timing loops make results harder to compare.

## Operation counts

Counters are always enabled. `tests/integration/test_operation_counts.py` checks:

- Exact counts for every small scenario and the large `metadata` and `data` scenarios.
- The exact requests each asset in `remote-data` costs, and that the data pass sends them in parallel.
- A memory ceiling for the large `metadata` scenario.

The memory limits leave about 40% headroom over the peaks measured after a warm-up run: 16.2 MiB for the large scenario, 0.8 MiB for the small one, and 8.2 KiB for each extra object. The limit per object guards the slope, which a fixed ceiling hides on a small input.

If your change reduces the work performed, update the expected counts in the same pull request.

`tests/unit/test_import_budget.py` checks that `import rashid_core`, `rashid --help`, and `python -m rashid_core --help` do not load the geospatial stack, jsonschema, the network stack, or a profiler. Keep heavy imports inside the functions that need them.

Build both wheels and test isolated installs with:

```bash
uv run python scripts/wheel_smoke.py
```

The smoke check verifies the base dependency allowlist, metadata validation, and upgrades from rashid 0.4.0.
Without the geospatial stack, it requires the missing-stack warning alongside checksum, size, and Zarr findings.

## Logs and timings

Place logging and profiling flags before `check`:

```bash
uv run rashid --timings check --json path/to/catalog
uv run rashid -vv check path/to/catalog
uv run rashid --trace trace.json check path/to/catalog
```

- `--timings` adds a `meta` block to JSON reports. Without `--json`, it prints the stage table to stderr.
- `-v` enables `INFO` logs; `-vv` enables `DEBUG` logs. Logs go to stderr, leaving stdout for the report.
- `--trace` writes a Chrome trace that you can open in [Perfetto](https://ui.perfetto.dev).

Logger names follow the import package:

```text
+0.055s DEBUG rashid_core.runner: rules: start
```

When calling `validate()` from a library, use these environment variables:

| Variable | Effect |
|---|---|
| `RASHID_LOG` | Sets the stderr log level: `debug`, `info`, `warning`, or `error`. |
| `RASHID_LOG_FILE` | Writes every log record to a file as one JSON object per line. |
| `RASHID_TIMINGS` | Set to `1` to record stage timings, or `mem` to also record the tracemalloc peak. |
| `RASHID_TRACE` | Writes a Chrome trace to the specified path at exit. |

## Performance pull requests

For a `perf:` pull request, include before-and-after measurements under `## Verification`. State the scenario name and size, and include at least one of:

- Operation counts from `--mode counts`, with updated expectations in `tests/integration/test_operation_counts.py`.
- A timing block from `--mode counts` or `--mode time`.
- An instruction count from `--mode instr`.

## Design notes

These facts explain code that looks simpler to write another way. Read the section before you change that code.

### Remote reads

`rashid_core._store` reads https objects through obstore. obstore builds each request URL from an object path, so it cannot request a URL with a query string, an encoded `/` (`%2F`), or an empty, `.`, or `..` segment. It also refuses a body response with no `Content-Length`. Those requests go through urllib, with the same user agent, https-only redirects, retries, and errors. Unlike obstore, urllib does not retry a body that breaks off part-way. Some hosts compress an answer that nobody asked them to compress. A document with gzip or deflate is decompressed, up to 32 MiB, and any other coding makes it unreadable. A range of a compressed answer is refused, because it is not a part of the file. A HEAD for an object's size still requires `Content-Length`, over either transport.

`read_timeout` limits each wait for bytes to 30 seconds. A stalled server fails, and a large asset that keeps arriving downloads in full. obstore also requires an overall timeout, which is set far past any download that a check makes.

GDAL raster reads send GDAL's own user agent. To send rashid's agent, pass `GDAL_HTTP_USERAGENT` to every `rasterio.Env` block and to the `config` of `cog_validate`.

### Live pass

Servers omit every `Access-Control-*` header unless the request has an `Origin` header, so each ranged GET sends one. Only a file with a partial-read media type gets an OPTIONS preflight, because a browser reads a whole file with a plain GET or HEAD and sends no preflight. GET and HEAD are CORS-safelisted methods, so the pass does not check `Access-Control-Allow-Methods`.

A Zarr store href is a key prefix, which returns 404. The pass probes the store's `zarr.json` instead, once for each store, because CORS rules apply to each bucket.

### Data pass

A check that raises on one asset or one partition file gives a `PTL-DAT-000` warning there, and the pass goes on. An object whose validator itself raises ends the pass. The pass keeps the findings of the objects before it, cancels the objects not yet started, and reports nothing after it. The pass skips an asset that its reader declines, so `LocalOnlyReader` gives a subset of the findings and never new ones.

The GeoParquet row-ordering check exists because the reference stac-geoparquet writer, given no schema, puts all items in one row group. The footer cannot judge one row group, so the row check decides. The check does not use the overlap statistic of `spatial-order.md`. Row groups from a space-filling-curve sort touch each other, so that statistic is near 1.0 for perfectly tiled data.

## CI

The shared CI workflow is defined in [portolan-ops](https://github.com/portolan-sdi/portolan-ops). This repo's `.github/workflows/ci.yml` calls it. Change shared CI requirements in portolan-ops; its `norms/ci.md` explains how changes sync to this repo.

`security-audit.yml` stays in this repo. It opens a tracking issue when pip-audit finds a vulnerability and closes the issue when the audit passes.

## Releasing

Commitizen determines the next version from commits since the last tag.

```bash
git checkout main && git pull
git switch -c release/vX.Y.Z
uv run cz bump --changelog
git tag -d "vX.Y.Z"
git push -u origin release/vX.Y.Z
```

Replace `X.Y.Z` with the release version.
`cz bump` updates both project versions, the metapackage's exact core pin, and `CHANGELOG.md`.
The pre-bump hook refreshes `uv.lock`. Commitizen then creates one `bump:` commit and one `vX.Y.Z` tag for both distributions.

Build both wheels and source distributions locally with:

```bash
uv build --package rashid-core --out-dir .cache/dist/core
uv build --package rashid --out-dir .cache/dist/meta
```

`rashid-core` contains all Python code. The code-free `rashid` metapackage provides the console command and depends on `rashid-core[data]` at the same version.
The publish workflow uses the `pypi` environment and publishes `rashid-core` first, then `rashid`.
Both upload steps skip existing files so interrupted releases can be retried.

Delete the local tag. `publish.yml` creates the tag on the merged commit; the local tag points to the release branch commit.

To override the calculated version, pass `--increment PATCH`, as past releases have done. With `major_version_zero` enabled, breaking changes do not trigger a major release, but `feat` commits still trigger a minor release.

Open a release pull request and **squash-merge it with a title that starts with `bump:`**. The publish workflow checks the head commit message for that prefix. A regular merge commit starts with `Merge pull request #N from ...`, so publishing silently skips and nothing reaches PyPI.

Squash-merging puts the `bump:` title on `main`, triggering the workflow to tag, build, publish to PyPI, and create a GitHub release.

If you merge the release incorrectly, run:

```bash
gh workflow run publish.yml --ref main
```

This manual run reads the version from `pyproject.toml` instead of checking the commit message.

Use a pull request for releases. Branch protection blocks direct pushes to `main` unless you have bypass rights.

## Spec fixtures

`SPEC_REF` records the portolan-spec commit used for the vendored fixtures. To refresh them from a local spec checkout, run:

```bash
uv run python scripts/vendor_spec_fixtures.py --spec ../portolan-spec
```

The script writes these files:

| Output | Use |
|---|---|
| `tests/fixtures/reference-catalog/` | The JSON, Markdown, and logo of the spec's reference catalog, which rashid must accept |
| `src/rashid_core/_schemas/portolan/<vX.Y.Z>/schema.json` | Each released profile schema, which ships in the wheel |
| `tests/fixtures/draft-profile-schema.json` | The profile schema on spec main, for tests only |
| `tests/fixtures/profile-examples/` | The profile's own example objects |
| `src/rashid_core/_schemas/extension-registry.json` | The profile's extension registry, as a name-to-URI map for `PTL-CNF-004` |
| `tests/fixtures/requirements.yaml` | The requirements manifest for the spec-coverage gate |
| `tests/fixtures/spatial-metric-vectors.json` | Test vectors for the spatial-order method of `PTL-DAT-006` |
| `SPEC_REF` | The spec commit that the fixtures came from |
| `src/rashid_core/_schemas/spec-ref.json` | The same commit, in the wheel for `rashid --version` and the JSON report |

`scripts/vendor_stac_schemas.py` vendors the STAC schemas. `rashid_core._jsonschema` normalizes each `$id` when it loads a schema, and never on disk, so `--check` compares the files with upstream byte for byte.

Released schemas come from final `vX.Y.Z` tags. The vendor stores the test-only draft in `tests/fixtures/draft-profile-schema.json`. The vendor reads the single schema on spec main, or the newest version folder in the old layout. The reference-catalog test maps an unreleased URI to this fixture. The wheel contains only tagged profile schemas.

`spec-sync.yml` checks for spec changes nightly and opens a pull request when it finds them. Review the test results before merging. If `test_schema_uri_invariant` fails, rashid needs a code change as well as a fixture refresh.

## Spec releases

rashid applies the requirements of the newest profile version it bundles. A spec release needs two rashid releases: one with the new rules before the tag, and one that bundles the tagged schema after it.

1. Before the spec tag, rashid main must enforce every validator requirement of the new version. `tests/unit/test_spec_coverage.py` checks the citations. `tests/unit/test_schema_parity.py` and `test_reference_catalog_passes_against_the_draft_profile` check rashid against the draft schema on spec main. Release rashid as described in [Releasing](#releasing). The spec examples pin this release.
2. The spec tags `vX.Y.Z`. Confirm that the profile URI of that version serves the tagged schema.
3. Run the sync: `gh workflow run spec-sync.yml -R portolan-sdi/rashid`. The new schema directory makes the pull request a feature, `feat(schema): bundle the Portolan vX.Y.Z profile schema`, with auto-merge off. `DEFAULT_SCHEMA_URI`, `rashid --version`, the JSON report, and `PTL-CNF-005` follow the newest bundled version. The pull request needs no code change. Review it and merge it.
4. Release rashid again, so that the wheel on PyPI applies `vX.Y.Z`.
5. Update the downstream pins. Tools read the newest version from `rashid_core.api.newest_profile_version()`.
