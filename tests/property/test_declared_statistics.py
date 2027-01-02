"""Statistics of any values pass PTL-DAT-028, and a start value is reported where it is."""

from __future__ import annotations

import statistics
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rashid_core import Severity, ValidationOptions, validate
from tests.conftest import CatalogBuilder, findings_for

pytestmark = pytest.mark.integration

_MAX = sys.float_info.max
_ITEM, _COLLECTION = "roads/part/part.json", "roads/collection.json"
#: Each place that can hold statistics: the document, and the JSON pointer of the object.
_PLACES = [
    (_ITEM, "/assets/data/statistics"),
    (_ITEM, "/assets/data/bands/1/statistics"),
    (_ITEM, "/properties/raster:bands/0/statistics"),
    (_COLLECTION, "/bands/0/statistics"),
    (_COLLECTION, "/item_assets/scan/bands/0/statistics"),
    (_COLLECTION, "/summaries/statistics"),
    (_COLLECTION, "/summaries/bands/1/statistics"),
]
_REAL = st.floats(-(2.0**100), 2.0**100, width=32, allow_subnormal=False)
_PIXELS = st.lists(st.integers(-(2**31), 2**31) | _REAL, min_size=1, max_size=50)


def _nested(pointer: str, value: Any) -> dict[str, Any]:
    """The fields that put ``value`` at ``pointer``, after other bands in a list."""
    for token in reversed(pointer.split("/")[1:]):
        value = [{"name": "b"}] * int(token) + [value] if token.isdigit() else {token: value}
    assert isinstance(value, dict)
    return value


def _found(place: tuple[str, str], declared: dict[str, Any]) -> list[tuple[str, str | None, str]]:
    document, pointer = place
    fields = _nested(pointer, declared)
    item: dict[str, Any] = {"assets": {}, "properties": {}}
    item |= fields if document == _ITEM else {}
    item["properties"]["datetime"] = "2024-01-01T00:00:00Z"
    with tempfile.TemporaryDirectory() as tmp:
        catalog = CatalogBuilder(Path(tmp) / "catalog")
        on_collection = fields if document == _COLLECTION else {}
        catalog.collection("roads", **on_collection).item("part", **item)
        options = ValidationOptions(structural=False, extensions=False, data=False)
        findings = findings_for(validate(catalog.write(), options=options), "PTL-DAT-028")
    assert all(f.severity is Severity.ERROR for f in findings)
    return [(f.path, f.json_pointer, f.message) for f in findings]


def _single(value: float) -> float:
    return float(struct.unpack("f", struct.pack("f", value))[0])


def _facts(pixels: list[float]) -> dict[str, float]:
    return {
        "minimum": min(pixels),
        "maximum": max(pixels),
        "mean": statistics.fmean(pixels),
        "stddev": float(statistics.pstdev(pixels)),
    }


@given(pixels=_PIXELS, place=st.sampled_from(_PLACES), single=st.booleans(), data=st.data())
def test_the_statistics_of_any_values_pass(
    pixels: list[float], place: tuple[str, str], single: bool, data: st.DataObject
) -> None:
    """A writer can round the mean and deviation to single precision, and leave out some fields."""
    facts = _facts(pixels)
    if single:
        facts |= {key: _single(facts[key]) for key in ("mean", "stddev")}
    kept = data.draw(st.sets(st.sampled_from(sorted(facts)), min_size=1))
    assert _found(place, {key: facts[key] for key in kept}) == []


@given(
    place=st.sampled_from(_PLACES),
    start=st.sampled_from([{"minimum": _MAX}, {"maximum": -_MAX}]),
    real=_PIXELS.map(_facts),
)
def test_a_start_value_is_reported_at_its_place(
    place: tuple[str, str], start: dict[str, float], real: dict[str, float]
) -> None:
    """One bound is enough, and the other fields can look like a result."""
    ((path, pointer, message),) = _found(place, real | start)
    assert (path, pointer) == place
    assert "placeholder statistics" in message
