"""Parse JSON with :func:`json.loads` and count each parse.

Every JSON document rashid reads goes through :func:`loads`, so operation
counts and ``--timings`` report how many documents a run parsed.

:func:`json.loads` accepts ``NaN``, ``Infinity``, a lone surrogate escape, and
bytes in UTF-8 with or without a byte order mark, UTF-16, or UTF-32. A caller
that must refuse a byte order mark or a non-UTF-8 encoding decodes the bytes
as UTF-8 itself and passes a ``str``, as ``CatalogGraph.load`` does.
"""

from __future__ import annotations

import json
from typing import Any

from rashid_core import _trace


def loads(raw: bytes | str) -> Any:
    """Parse ``raw`` with :func:`json.loads`.

    Raises :class:`ValueError` as :func:`json.loads` does, including
    :class:`UnicodeDecodeError` for bytes in no encoding JSON allows.
    """
    _trace.count("json.parses")
    return json.loads(raw)
