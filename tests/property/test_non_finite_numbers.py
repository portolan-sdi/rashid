"""NaN and Infinity are not JSON, and a number such as 1e400 never turns the report into invalid JSON."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.runner import validate
from tests.conftest import CatalogBuilder, findings_for, mutate_json

_NUMBERS = st.floats(allow_nan=True, allow_infinity=True)
_VALUES = _NUMBERS | st.lists(_NUMBERS, max_size=6) | st.dictionaries(st.just("x"), _NUMBERS)
#: A field of the item, and one of its asset, whose value a finding quotes or compares.
_FIELDS = st.sampled_from(["bbox", "geometry", "collection", "file:size", "raster:bands", "title"])


def _numbers(value: object) -> list[float]:
    inner = value if isinstance(value, list) else getattr(value, "values", lambda: [value])()
    return [number for number in inner if isinstance(number, float)]


@given(field=_FIELDS, value=_VALUES, on_asset=st.booleans(), overflow=st.booleans())
@example(field="file:size", value=math.inf, on_asset=True, overflow=True)
def test_a_non_finite_number_is_a_parse_error_or_text(
    field: str, value: object, on_asset: bool, overflow: bool
) -> None:
    """``overflow`` writes an infinity as 1e400, which is valid JSON that Python reads as infinity."""
    with tempfile.TemporaryDirectory() as tmp:
        builder = CatalogBuilder(Path(tmp) / "catalog")
        builder.collection("roads").item("seg")
        root = builder.write()
        path = root / "roads" / "seg" / "seg.json"
        mutate_json(
            path,
            lambda data: (data["assets"]["data"] if on_asset else data).__setitem__(field, value),
        )
        if overflow:
            text = path.read_text(encoding="utf-8").replace("Infinity", "1e400")
            path.write_text(text, encoding="utf-8")
        report = validate(root)
    refused = any(math.isnan(n) or (math.isinf(n) and not overflow) for n in _numbers(value))
    assert bool(findings_for(report, "PTL-GEN-001")) is refused
    json.dumps(report.to_dict(), allow_nan=False)
