"""A Parquet file with rows is reported exactly when no column has a codec (PTL-DAT-030)."""

from __future__ import annotations

import contextlib
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("rasterio")

import pyarrow as pa
import pyarrow.parquet as pq
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core.data._results import DataResults
from rashid_core.data.formats._files import AssetFiles
from rashid_core.data.formats._footer import UnsafeFooterError, is_uncompressed, key_values
from rashid_core.data.formats.geoparquet import check_geoparquet
from rashid_core.data.reader import Locator
from rashid_core.ids import DAT_COMPRESSION

_CODECS = st.sampled_from(["none", "none", "snappy", "zstd", "gzip"])


def _reported(path: Path) -> bool:
    with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
        defects = check_geoparquet(path.name, files)
    return any(defect.rule_id == DAT_COMPRESSION for defect in defects)


@given(
    codecs=st.lists(_CODECS, max_size=4),
    rows=st.integers(0, 9),
    group=st.integers(1, 4),
    nested=st.booleans(),
    version=st.sampled_from(["1.0", "2.0"]),
)
@example(codecs=["none", "zstd"], rows=3, group=2, nested=False, version="1.0")
@example(codecs=["zstd"], rows=1, group=1, nested=False, version="2.0")  # it saves nothing
def test_a_file_is_reported_exactly_when_no_column_has_a_codec(
    codecs: list[Any], rows: int, group: int, nested: bool, version: Any
) -> None:
    values = pa.array([{"leaf": i} for i in range(rows)], pa.struct([("leaf", pa.int64())]))
    column = values if nested else pa.array(range(rows), pa.int64())
    leaf = ".leaf" if nested else ""
    table = pa.table({f"c{i}": column for i in range(len(codecs))})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "data.parquet"
        chosen = {f"c{i}{leaf}": codec for i, codec in enumerate(codecs)}
        pq.write_table(
            table,
            path,
            row_group_size=group,
            compression=chosen or "none",
            data_page_version=version,
            use_dictionary=False,
        )
        assert _reported(path) == (rows > 0 and bool(codecs) and set(codecs) == {"none"})


@given(codecs=st.lists(st.sampled_from(["none", "zstd"]), min_size=1, max_size=6))
def test_partition_files_give_at_most_one_finding_with_their_count(codecs: list[Any]) -> None:
    results = DataResults()
    with tempfile.TemporaryDirectory() as tmp:
        for index, codec in enumerate(codecs):
            path = Path(tmp) / f"{index}.parquet"
            pq.write_table(pa.table({"value": [index]}), path, compression=codec)
            with AssetFiles(Locator(is_remote=False, source=str(path))) as files:
                results.extend(check_geoparquet(path.name, files), partition_total=len(codecs))
    messages = [d.message for d in results.build() if d.rule_id == DAT_COMPRESSION]
    plain = codecs.count("none")
    assert len(messages) == min(plain, 1)
    if plain > 1:
        assert messages[0].startswith(f"{plain} of {len(codecs)} partition files")


def _metadata(footer: bytes) -> Any:
    """What pyarrow reads from a file with this footer and no data."""
    tail = len(footer).to_bytes(4, "little") + b"PAR1"
    return pq.read_metadata(io.BytesIO(b"PAR1" + footer + tail))


def _plain_footer() -> bytes:
    stream = io.BytesIO()
    pq.write_table(pa.table({"a": [1, 2], "b": ["x", "y"]}), stream, compression="none")
    data = stream.getvalue()
    return data[-8 - int.from_bytes(data[-8:-4], "little") : -8]


_FOOTER = _plain_footer()
_METADATA = _metadata(_FOOTER)


def test_a_set_in_an_unknown_field_is_skipped() -> None:
    """Parquet uses no set, and pyarrow skips one."""
    field = b"\x0a\xc8\x01\x15\x02"  # field 100, a set of one integer
    footer = _FOOTER[:-1] + field + _FOOTER[-1:]
    assert is_uncompressed(footer, _metadata(footer))


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"", b"\x05\x02\x02"),  # the version
        (b"", b"\x09\x08\x0c"),  # the row groups
        (b"", b"\x05\x82\x80\x08\x02"),  # field 65537, which pyarrow reads as 1
        (b"", b"\x05\xfd\xff\x07\x02"),  # field -65535, which pyarrow reads as 1
        (b"\x1c\x15\x04", b"\x1c\x15\x0a\x05\x02\x04"),  # the type of a column chunk
    ],
)
def test_a_footer_that_holds_a_field_twice_is_refused(old: bytes, new: bytes) -> None:
    """pyarrow can use the other one of the two values."""
    footer = _FOOTER.replace(old, new, 1) if old else _FOOTER[:-1] + new + _FOOTER[-1:]
    assert footer != _FOOTER
    with pytest.raises(UnsafeFooterError, match="malformed"):
        is_uncompressed(footer, _metadata(footer))


def test_a_level_histogram_of_texts_is_refused() -> None:
    """pyarrow reads numbers there whatever the item type is, so the two read other bytes."""
    footer = _FOOTER.replace(b"\x19\x26\x00\x04", b"\x19\x28\x00\x00", 1)
    assert footer != _FOOTER
    with pytest.raises(UnsafeFooterError, match="level histogram"):
        is_uncompressed(footer, _metadata(footer))


@pytest.mark.parametrize(("groups", "size"), [(0, 0), (1, 0), (0, 1)])
def test_a_footer_that_pyarrow_reads_in_another_way_is_refused(groups: int, size: int) -> None:
    """A list with the wrong item type can hide fields that pyarrow reads."""
    metadata = SimpleNamespace(
        schema=_METADATA.schema,
        num_row_groups=_METADATA.num_row_groups + groups,
        serialized_size=len(_FOOTER) + size,
    )
    expected = pytest.raises(UnsafeFooterError, match="malformed")
    with expected if groups or size else contextlib.nullcontext():
        is_uncompressed(_FOOTER, metadata)


@given(at=st.integers(0, len(_FOOTER) - 1), patch=st.binary(max_size=12))
@example(at=0, patch=b"\x49\x18\x00\x00")  # a row group that is not a struct
@example(at=0, patch=b"\x49\x1c\x19\x0c\x26\x02\x00\x00")  # a row group without columns
@example(at=0, patch=b"\x49\x1c\x19\x0c\x00\x00")  # a row group without a row count
@example(at=0, patch=b"\x19\xf7" + b"\xff" * 8 + b"\x01")  # a list of 2**63 doubles
@example(at=0, patch=b"\x19\xf1" + b"\xff" * 8 + b"\x01")  # a list of 2**63 booleans
def test_a_damaged_footer_gives_an_answer(at: int, patch: bytes) -> None:
    assert is_uncompressed(_FOOTER, _METADATA)
    with contextlib.suppress(UnsafeFooterError):
        is_uncompressed(_FOOTER[:at] + patch + _FOOTER[at + len(patch) :], _METADATA)
    with pytest.raises(UnsafeFooterError):
        is_uncompressed(_FOOTER[:at], _METADATA)


@given(
    values=st.lists(st.one_of(st.none(), st.binary(max_size=200)), max_size=20),
    others=st.dictionaries(st.sampled_from(["geos", "ge", "", "xgeo"]), st.text()),
)
def test_every_value_of_a_repeated_key_is_found(
    values: list[bytes | None], others: dict[str, str]
) -> None:
    """Each entry is a struct of a key and an optional value, in the Thrift compact protocol."""
    entries = [(b"geo", value) for value in values]
    entries[1:1] = [(key.encode(), text.encode()) for key, text in others.items()]
    found = b""
    for key, value in entries:
        found += b"\x18" + _varint(len(key)) + key
        found += b"\x00" if value is None else b"\x18" + _varint(len(value)) + value + b"\x00"
    field = b"\x09\x0a\xfc" + _varint(len(entries)) + found  # field 5, a list of structs
    bare = _FOOTER[: _FOOTER.index(b"\x19\x1c\x18\x0cARROW:schema")]
    assert key_values(bare + field + b"\x00", b"geo") == values


def _varint(value: int) -> bytes:
    found = bytearray()
    while value > 0x7F:
        found.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*found, value])
