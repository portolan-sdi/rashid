"""Shared JSON Schema registries and error formatting for the structural and schema passes.

Vendored files stay byte-identical to upstream: the ``$id`` fixes resolution needs happen at load.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

from rashid_core import _json, _package, _trace
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer

if TYPE_CHECKING:
    from importlib.abc import Traversable

    from referencing import Registry

log = logging.getLogger(__name__)

STAC_VERSION = "1.1.0"
_STAC_HOST = "https://schemas.stacspec.org/"
STAC_BASE = f"{_STAC_HOST}v{STAC_VERSION}/"
_GEOJSON_BASE = "https://geojson.org/schema/"


@dataclass(frozen=True)
class SchemaError:
    """One schema violation: a message and the RFC 6901 pointer it applies to."""

    message: str
    json_pointer: str

    def __str__(self) -> str:
        return f"{self.message} (at {self.json_pointer})"


def fetch_schema(schema_uri: str) -> dict[str, Any]:
    """Fetch one schema over https, sending the named agent (a CDN may 403 an anonymous one).

    Security: https only, since the URI comes from a catalog; ``file://`` allows CWE-22 or SSRF.
    """
    from rashid_core import _store

    if not schema_uri.startswith("https://"):
        raise ValueError(f"schema URI must be an https URL, got: {schema_uri!r}")
    _trace.count("schema.fetches")
    log.debug("fetching schema %s", schema_uri)
    schema: dict[str, Any] = _json.loads(_store.get(schema_uri))
    return schema


# One object's raw JSON in, its schema errors out; empty when it is valid.
Validator = Callable[[dict[str, Any]], list[SchemaError]]
ExtensionValidator = Callable[[dict[str, Any], str], list[SchemaError]]


@dataclass(frozen=True)
class SchemaTarget:
    """One object and the schema label used in its findings."""

    node: Node
    label: str
    schema_uri: str | None = None


def schema_nodes(graph: CatalogGraph) -> Iterator[Node]:
    """The parsed STAC objects shared by all three schema passes."""
    return (
        node for node in graph.iter("catalog", "collection", "item") if node.parse_error is None
    )


def schema_targets(graph: CatalogGraph, label: str) -> Iterator[SchemaTarget]:
    """One core or profile schema applies to every parsed STAC object."""
    return (SchemaTarget(node, label) for node in schema_nodes(graph))


@dataclass(frozen=True)
class SchemaPassResult:
    """Findings so far, and whether per-schema summaries can be emitted."""

    findings: list[Finding]
    completed: bool


@dataclass(frozen=True)
class SchemaPass:
    """Schema-pass shell. A missing package reports once; only the profile pass catches init errors.

    A recoverable failure is one extension URI's; any other stops the pass, keeping prior findings.
    """

    name: str
    invalid_rule: str
    unavailable_rule: str
    initialization_errors: tuple[type[Exception], ...] = ()

    def _warning(self, message: str) -> Finding:
        return Finding(
            rule_id=self.unavailable_rule,
            severity=Severity.WARNING,
            message=f"{self.name} validation {message}",
            path=".",
        )

    def run(
        self,
        validator: Validator | ExtensionValidator | None,
        factory: Callable[[], Validator | ExtensionValidator],
        targets: Iterable[SchemaTarget],
        *,
        recover: Callable[[SchemaTarget, Exception], bool] | None = None,
    ) -> SchemaPassResult:
        """Initialize once, validate in target order, and stop on systemic failure.

        ``recover`` records a URI-specific failure and returns True to continue.
        """
        if validator is None:
            try:
                validator = factory()
            except ImportError:
                return SchemaPassResult(
                    [self._warning("skipped: the 'jsonschema' package is not installed")], False
                )
            except self.initialization_errors as exc:
                return SchemaPassResult([self._warning(f"could not run: {exc}")], False)

        findings: list[Finding] = []
        for target in targets:
            node = target.node
            try:
                if target.schema_uri is None:
                    errors = cast(Validator, validator)(node.data)
                else:
                    errors = cast(ExtensionValidator, validator)(node.data, target.schema_uri)
            except Exception as exc:  # any unrecovered validator failure is systemic
                if recover is not None and recover(target, exc):
                    continue
                findings.append(self._warning(f"could not run: {exc}"))
                return SchemaPassResult(findings, False)
            findings.extend(
                Finding(
                    rule_id=self.invalid_rule,
                    severity=Severity.ERROR,
                    message=f"{target.label} validation failed: {error.message}",
                    path=str(node.path),
                    object_id=node.id,
                    json_pointer=error.json_pointer,
                )
                for error in errors
            )
        return SchemaPassResult(findings, True)


def _iter_vendored(node: Traversable, prefix: str = "") -> list[tuple[str, str]]:
    """Yield (relative-path, text) for every vendored ``.json`` under ``node``."""
    out: list[tuple[str, str]] = []
    for child in node.iterdir():
        rel = f"{prefix}{child.name}"
        if child.is_dir():
            out.extend(_iter_vendored(child, prefix=f"{rel}/"))
        elif child.name.endswith(".json"):
            out.append((rel, child.read_text(encoding="utf-8")))
    return out


def _registry_over(trees: tuple[tuple[Traversable, str], ...]) -> Registry:
    """Build a ``referencing.Registry`` over vendored trees, keyed by canonical retrieval URL.

    Each ``$id`` becomes that URL, so relative ``$ref``s ignore a malformed upstream ``$id``.
    """
    from referencing import Registry, Resource

    registry: Registry = Registry()
    for url, contents in _vendored_resources(trees):
        readable = Resource.from_contents(_with_python_patterns(contents))
        registry = registry.with_resource(uri=url, resource=readable)
    return registry.crawl()


def _vendored_resources(
    trees: tuple[tuple[Traversable, str], ...],
) -> list[tuple[str, dict[str, Any]]]:
    """(URL, contents) for every vendored file, ``$id`` normalized to the URL."""
    out: list[tuple[str, dict[str, Any]]] = []
    for root, base in trees:
        for rel_path, text in _iter_vendored(root):
            url = f"{base}{rel_path}"
            contents: dict[str, Any] = _json.loads(text)
            contents["$id"] = url
            out.append((url, contents))
    return out


def _rust_registry_over(trees: tuple[tuple[Traversable, str], ...]) -> Any:
    """The ``jsonschema_rs.Registry`` twin of :func:`_registry_over`.

    It needs the JSON Schema meta-schemas listed, which ``referencing`` finds on its own.
    """
    import jsonschema_rs
    from jsonschema_specifications import REGISTRY as SPECIFICATIONS

    resources_: list[tuple[str, Any]] = list(_vendored_resources(trees))
    resources_.extend((uri, SPECIFICATIONS[uri].contents) for uri in SPECIFICATIONS)
    return jsonschema_rs.Registry(resources_)


def _stac_trees() -> tuple[tuple[Traversable, str], ...]:
    schemas = _package.schemas()
    return (
        (schemas.joinpath("stac").joinpath(STAC_VERSION), STAC_BASE),
        (schemas.joinpath("geojson"), _GEOJSON_BASE),
    )


def _extension_trees() -> tuple[tuple[Traversable, str], ...]:
    schemas = _package.schemas()
    trees: list[tuple[Traversable, str]] = [(schemas.joinpath("geojson"), _GEOJSON_BASE)]
    trees.extend(
        (version_dir, f"{_STAC_HOST}v{version_dir.name}/")
        for version_dir in schemas.joinpath("stac").iterdir()
        if version_dir.is_dir()
    )
    extensions = schemas.joinpath("extensions")
    if extensions.is_dir():
        trees.extend(
            (host_dir, f"https://{host_dir.name}/")
            for host_dir in extensions.iterdir()
            if host_dir.is_dir()
        )
    return tuple(trees)


def _with_python_patterns(schema: Any) -> Any:
    """A copy of ``schema`` whose patterns mean to ``re`` what they mean in ECMA 262."""
    if isinstance(schema, list):
        return [_with_python_patterns(entry) for entry in schema]
    if not isinstance(schema, dict):
        return schema
    out = {key: _with_python_patterns(value) for key, value in schema.items()}
    if isinstance(out.get("pattern"), str):
        out["pattern"] = _json.ecma_pattern(out["pattern"])
    if isinstance(out.get("patternProperties"), dict):
        named = out["patternProperties"].items()
        out["patternProperties"] = {_json.ecma_pattern(key): value for key, value in named}
    return out


def compile_python(
    schema: dict[str, Any], registry: Registry | None = None, *, draft7: bool = False
) -> Any:
    """Compile ``schema`` with ``jsonschema``; without a ``registry``, it fetches remote ``$ref``s."""
    from jsonschema import Draft7Validator
    from jsonschema.validators import validator_for

    build = Draft7Validator if draft7 else validator_for(schema)
    readable = _with_python_patterns(schema)
    return build(readable) if registry is None else build(readable, registry=registry)


@lru_cache(maxsize=1)
def stac_rust_registry() -> Any:
    """The Rust registry over the same closure as :func:`stac_registry`."""
    return _rust_registry_over(_stac_trees())


@lru_cache(maxsize=1)
def extension_rust_registry() -> Any:
    """The Rust registry over the same trees as :func:`extension_registry`."""
    return _rust_registry_over(_extension_trees())


@lru_cache(maxsize=1)
def specifications_rust_registry() -> Any:
    """The meta-schemas only: what a bare ``jsonschema`` validator resolves."""
    return _rust_registry_over(())


def compile_rust(schema: dict[str, Any], registry: Any, *, draft7: bool = False) -> Any | None:
    """Compile ``schema`` with ``jsonschema-rs`` to judge as ``jsonschema`` does, or None.

    None when jsonschema-rs cannot compile it, e.g. a ``$ref`` it cannot resolve eagerly; ``jsonschema`` runs alone.
    """
    import jsonschema_rs

    build = jsonschema_rs.Draft7Validator if draft7 else jsonschema_rs.validator_for
    _trace.count("schema.rust_compiles")
    try:
        # Match jsonschema: it has no format checker here, and the registries have no retriever.
        return build(schema, registry=registry, validate_formats=False, offline=True)
    except Exception as exc:  # any compile failure falls back to jsonschema
        log.debug("jsonschema-rs cannot compile %s: %s", schema.get("$id", "<no $id>"), exc)
        return None


def screened(python_validator: Any, rust_validator: Any | None) -> Validator:
    """A validator that asks Rust first and ``jsonschema`` only on a rejection.

    With ``rust_validator`` None, every object goes to ``jsonschema``, and its errors surface.
    """

    def _validate(data: dict[str, Any]) -> list[SchemaError]:
        if rust_validator is not None and rust_validator.is_valid(data):
            _trace.count("schema.rust_passes")
            return []
        _trace.count("schema.python_validations")
        return [describe(error) for error in sorted(python_validator.iter_errors(data), key=str)]

    return _validate


@lru_cache(maxsize=1)
def stac_registry() -> Registry:
    """A cached registry over the vendored STAC 1.1.0 + GeoJSON closure, for the structural pass."""
    return _registry_over(_stac_trees())


@lru_cache(maxsize=1)
def extension_registry() -> Registry:
    """A registry over every vendored tree, for the extension pass.

    It walks the vendoring script's output, so a newly vendored schema resolves with no edit.
    """
    return _registry_over(_extension_trees())


@lru_cache(maxsize=1)
def vendored_extension_schemas() -> dict[str, dict[str, Any]]:
    """The vendored ``extensions/`` tree as a URI -> schema store, holding ``$ref`` targets too.

    It answers "is this URI offline?"; ``_profile.registered_extension`` decides what is allowed.
    """
    schemas = _package.schemas().joinpath("extensions")
    if not schemas.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for host_dir in schemas.iterdir():
        if not host_dir.is_dir():
            continue
        for rel_path, text in _iter_vendored(host_dir):
            out[f"https://{host_dir.name}/{rel_path}"] = _json.loads(text)
    return out


def _is_discriminator(error: Any) -> bool:
    """True when ``error`` is a ``type`` const/enum failure — the oneOf discriminator."""
    return error.validator in {"const", "enum"} and list(error.absolute_path) == ["type"]


def _matched_branch(context: list[Any]) -> list[Any]:
    """Restrict a oneOf's sub-errors to the branch the object's ``type`` selected.

    That is the branch with no discriminator error; with no such branch, the whole context returns.
    """
    by_branch: dict[Any, list[Any]] = {}
    for error in context:
        branch = error.schema_path[0] if error.schema_path else None
        by_branch.setdefault(branch, []).append(error)
    matched = [errors for errors in by_branch.values() if not any(map(_is_discriminator, errors))]
    return min(matched, key=len) if matched else list(context)


_MAX_MESSAGE = 300


def _contains_requirement(subschema: Any) -> str | None:
    """A short phrase for what a ``contains`` subschema demands, if expressible.

    ``jsonschema`` prints the haystack, never the needle, which here is a ``const`` or ``enum``.
    """
    if not isinstance(subschema, dict):
        return None

    def _values(spec: dict[str, Any]) -> str | None:
        if "const" in spec:
            return repr(spec["const"])
        enum = spec.get("enum")
        if isinstance(enum, list) and enum:
            return " or ".join(repr(value) for value in enum)
        return None

    properties = subschema.get("properties")
    if isinstance(properties, dict):
        parts = [
            f"{name} of {rendered}"
            for name, spec in properties.items()
            if isinstance(spec, dict) and (rendered := _values(spec)) is not None
        ]
        if parts:
            return "; ".join(parts)
    return _values(subschema)


def describe(error: Any) -> SchemaError:
    """Collapse a ``jsonschema.ValidationError`` into one precise, truncated SchemaError.

    ``best_match`` can pick the wrong ``oneOf`` branch, so this narrows to the ``type``-matched one.
    """
    from jsonschema.exceptions import best_match

    while error.context:
        error = best_match(_matched_branch(error.context))
    # RFC 6901 JSON pointer: "" at the document root, "/links/0/type" below.
    pointer = json_pointer(*error.absolute_path)
    message = error.message
    if error.validator == "pattern":  # as the schema spells it
        message = message.replace(
            repr(error.validator_value), repr(error.validator_value.replace(r"\Z", "$"))
        )
    if error.validator == "contains":
        requirement = _contains_requirement(error.validator_value)
        if requirement is not None:
            count = len(error.instance) if isinstance(error.instance, list) else 0
            message = f"none of the {count} entries has {requirement}"
    elif error.validator == "not" and error.validator_value == {}:
        member = f"'{error.absolute_path[-1]}'" if error.absolute_path else "document"
        message = f"{member} is not allowed here"
    if len(message) > _MAX_MESSAGE:
        message = message[: _MAX_MESSAGE - 3] + "..."
    return SchemaError(message=message, json_pointer=pointer)
