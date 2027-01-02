"""The local files that assets name and the catalog directory does not have."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import PurePosixPath
from typing import NamedTuple

from rashid_core._href import is_absolute_href, is_iri_reference
from rashid_core._stac import asset_refers_to_self, assets_of
from rashid_core.catalog import CatalogGraph, Node


class AbsentAsset(NamedTuple):
    """An asset whose relative href names no file; ``path`` is None outside the catalog."""

    node: Node
    pointer: str
    href: str
    path: PurePosixPath | None


def absent_assets(graph: CatalogGraph) -> Iterator[AbsentAsset]:
    """Each asset of a local catalog whose valid relative href names nothing on disk."""
    if graph.base_url is not None:
        return  # The host has the files, and the live pass asks for them.
    for node in graph.iter("collection", "item"):
        for pointer, _key, asset in assets_of(node):
            href = asset.get("href")
            if not isinstance(href, str) or not href.strip() or not is_iri_reference(href):
                continue
            if is_absolute_href(href) or asset_refers_to_self(node, href, graph):
                continue
            if graph.lacks_target(node, href):
                path = graph.local_path(node, href)
                if path is None or not is_on_disk(graph, path):
                    yield AbsentAsset(node, pointer, href, path)


def is_on_disk(graph: CatalogGraph, path: PurePosixPath) -> bool:
    """True for a path that exists, also in a hidden directory, which the walk skips."""
    try:
        return os.path.exists(graph.root_path / path)
    except ValueError:  # Before Python 3.14, a name with a null character raises.
        return False
