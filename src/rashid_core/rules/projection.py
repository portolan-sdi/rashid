"""Projection extension fields that no extension schema reaches."""

from __future__ import annotations

import re
from collections.abc import Iterable

from rashid_core._profile import EXTENSION_URI_PATTERN
from rashid_core._stac import is_integer
from rashid_core.catalog import CatalogGraph, Node
from rashid_core.model import Finding, Severity, json_pointer
from rashid_core.rule import Rule

_PROJECTION = "https://stac-extensions.github.io/projection"
# The semantic versions that the conformance rules accept: no leading zero.
_VERSION = re.compile(r"(v(?:0|[1-9]\d*))(?:\.(?:0|[1-9]\d*)){2}")
_REPLACEMENTS = ("proj:code", "proj:wkt2", "proj:projjson")


class RemovedEpsgRule(Rule):
    """``proj:epsg`` at the root of a collection that declares Projection v2, which removed it.

    The v2 schema rejects the field in item properties and assets, but not at this level.
    """

    id = "PTL-DAT-029"
    default_severity = Severity.WARNING
    description = "a collection that declares projection v2 has no proj:epsg, which v2 removed"
    kinds = ("collection",)

    def check(self, node: Node, graph: CatalogGraph) -> Iterable[Finding]:
        majors = _projection_majors(node.data.get("stac_extensions"))
        # A collection that also declares v1 may use the field of v1.
        if "proj:epsg" not in node.data or not majors - {"v0"} or "v1" in majors:
            return
        code = node.data["proj:epsg"]
        present = [field for field in _REPLACEMENTS if field in node.data]
        if present:
            hint = f"remove proj:epsg, and make sure that {present[0]} gives the CRS of the data"
        elif is_integer(code) and int(code) > 0:
            hint = f'replace proj:epsg with "proj:code": "EPSG:{int(code)}"'
        else:
            hint = "replace proj:epsg with proj:code, the code of the CRS or null"
        yield self.finding(
            node,
            "the collection has proj:epsg at its root, but version 2 of the projection extension"
            f" removed that field and the collection declares {min(majors - {'v0'})}",
            json_pointer=json_pointer("proj:epsg"),
            fix_hint=hint,
            actual=code,
        )


def _projection_majors(uris: object) -> set[str]:
    """The major version, such as ``v2``, of each projection extension schema in ``stac_extensions``."""
    parsed = [
        EXTENSION_URI_PATTERN.match(uri)
        for uri in (uris if isinstance(uris, list) else [])
        if isinstance(uri, str)
    ]
    versions = [
        _VERSION.fullmatch(match["version"])
        for match in parsed
        if match is not None and match["base"] == _PROJECTION
    ]
    return {version[1] for version in versions if version is not None}
