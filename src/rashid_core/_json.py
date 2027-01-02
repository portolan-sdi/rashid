"""Parse JSON with :func:`json.loads` and count each parse, for operation counts and ``--timings``.

To refuse a BOM or non-UTF-8 bytes, decode as UTF-8 and pass a str, as ``CatalogGraph.load`` does.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from rashid_core import _trace


def loads(raw: bytes | str) -> Any:
    """Parse ``raw`` with :func:`json.loads`, raising :class:`ValueError` as it does.

    That includes :class:`UnicodeDecodeError` for bytes in no encoding JSON allows.
    """
    _trace.count("json.parses")
    return json.loads(raw)


def loads_document(raw: bytes | str) -> tuple[Any, str | None]:
    """The value, and the error when it holds NaN or Infinity, which RFC 8259 does not allow."""
    _trace.count("json.parses")
    found: dict[str, None] = {}  # At most three names, however often each occurs.
    try:
        value = json.loads(raw, parse_constant=found.setdefault)
    except RecursionError:
        raise ValueError("the JSON has too many levels") from None
    return value, f"{next(iter(found))} is not valid JSON" if found else None


_PATTERN_TOKEN = re.compile(r"\\.|\[(?:\\.|[^\]\\])*\]|\$", re.DOTALL)


class _EcmaPattern(str):
    """A translated pattern that an error message prints as the schema spells it."""

    __slots__ = ("spelling",)
    spelling: str

    def __repr__(self) -> str:
        return repr(self.spelling)


@lru_cache(maxsize=256)
def ecma_pattern(pattern: str) -> str:
    """A JSON Schema pattern for ``re``: in ECMA 262, ``$`` does not match before a last line break."""
    translated = _EcmaPattern(
        _PATTERN_TOKEN.sub(lambda token: r"\Z" if token[0] == "$" else token[0], pattern)
    )
    translated.spelling = pattern
    return translated
