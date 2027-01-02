"""Each read of ``_store`` gives the bytes that the host has, or raises, on both transports."""

from __future__ import annotations

import gzip
import zlib
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core import _store
from tests._https import HttpsServer, Route

pytestmark = pytest.mark.integration

_COMPRESS: dict[str, Callable[[bytes], bytes]] = {
    "gzip": lambda body: gzip.compress(body, mtime=0),
    "x-gzip": lambda body: gzip.compress(body, mtime=0),
    "deflate": zlib.compress,
    "aws-chunked, gzip": lambda body: gzip.compress(body, mtime=0),
    "gzip, gzip": lambda body: gzip.compress(gzip.compress(body, mtime=0), mtime=0),
    "br": lambda body: b"\x0b" + body,  # no codec for it here, and rashid has none
}
_DECODED = ("gzip", "x-gzip", "deflate", "aws-chunked, gzip")
_TRANSPORTS = pytest.mark.parametrize("query", ["", "?v=1"], ids=["obstore", "urllib"])


@dataclass(frozen=True)
class _Answer:
    """What the host sends for a file: one fault, or none, in each part of the answer."""

    status: int = 200
    coding: str | None = None
    sent: int | None = None  # the connection ends after this many bytes
    shift: int = 0  # how far the served range is from the one asked for
    ranges: bool = True
    length: bool = True

    def route(self, body: bytes, start: int, end: int) -> Route:
        """The route, with a range of its own when the one of the server would be right."""
        stored = body if self.coding is None else _COMPRESS[self.coding](body)
        headers = {} if self.coding is None else {"Content-Encoding": self.coding}
        status = self.status
        if self.shift:
            first = max(start + self.shift, 0)
            stored = stored[first : first + end - start]
            last = first + len(stored) - 1
            headers["Content-Range"], status = f"bytes {first}-{last}/{len(body)}", 206
        cut = None if self.sent is None else min(self.sent, max(len(stored) - 1, 0))
        # A cut shows only against a length that the host stated.
        stated = self.length or cut is not None
        return Route(status, stored, headers, honor_range=self.ranges, length=stated, sent=cut)


_ANSWERS = st.builds(
    _Answer,
    status=st.sampled_from([200, 200, 200, 203, 204, 206, 404, 503]),
    coding=st.sampled_from([None, None, *_COMPRESS]),
    sent=st.none() | st.integers(0, 300),
    shift=st.sampled_from([0, 0, 0, -3, 2, 100]),
    ranges=st.booleans(),
    length=st.booleans(),
)


def _read(read: Callable[[], bytes]) -> bytes | None:
    try:
        return read()
    except _store.StoreError:
        return None


def _serve(host: HttpsServer, answer: _Answer, body: bytes, window: tuple[int, int]) -> None:
    for query in ("", "?v=1"):
        host.routes[f"/x{query}"] = answer.route(body, *window)


@example(body=b"abcdefgh", window=(2, 6), answer=_Answer(coding="gzip"), query="")
@example(body=b"abcdefgh", window=(2, 6), answer=_Answer(coding="gzip"), query="?v=1")
@example(body=b"abcdefgh", window=(2, 6), answer=_Answer(sent=3), query="?v=1")
@example(body=b"abcdefgh", window=(2, 6), answer=_Answer(coding="gzip", sent=3), query="?v=1")
@example(body=b"abcdefgh", window=(2, 6), answer=_Answer(status=204), query="?v=1")
@given(
    body=st.binary(max_size=400),
    window=st.just((0, 1)),
    answer=_ANSWERS,
    query=st.sampled_from(["", "?v=1"]),
)
def test_a_whole_read_gives_the_file_or_raises(
    host: HttpsServer, body: bytes, window: tuple[int, int], answer: _Answer, query: str
) -> None:
    partial = answer.status == 206 or answer.shift
    # obstore gives no status, so a 206 that nobody asked for looks like the file.
    query = "?v=1" if partial else query
    _serve(host, answer, body, window)
    url = host.url(f"x{query}")

    got = _read(lambda: _store.get(url, max_bytes=1000))
    assert got in (None, body)
    whole = answer.status in (200, 203) and not answer.shift and answer.sent is None
    if whole and answer.coding in (None, *_DECODED):
        assert got == body

    def streamed() -> bytes:
        chunks = list(_store.stream(url, 64))
        unsure = any(isinstance(chunk, _store.Unsure) for chunk in chunks)
        assert not unsure or answer.coding or answer.status != 200 or answer.shift
        return body if unsure else b"".join(chunks)

    assert _read(streamed) in (None, body)


@example(
    body=bytes(range(200)), window=(100, 16), answer=_Answer(shift=-100), query="?v=1", whole=True
)
@example(body=b"abcdefgh", window=(2, 4), answer=_Answer(coding="gzip"), query="", whole=True)
@example(body=b"abcdefgh", window=(2, 4), answer=_Answer(coding="gzip"), query="?v=1", whole=True)
@example(body=b"abcdefgh", window=(2, 4), answer=_Answer(sent=1), query="?v=1", whole=True)
@example(
    body=b"abcdefgh", window=(2, 4), answer=_Answer(ranges=False, sent=4), query="?v=1", whole=True
)
@example(body=b"abcdefgh", window=(6, 14), answer=_Answer(), query="?v=1", whole=True)
@example(body=b"abcdefgh", window=(6, 14), answer=_Answer(), query="", whole=True)
@example(body=b"abcdefgh", window=(2, 4), answer=_Answer(status=203), query="?v=1", whole=True)
@example(body=b"abcdefgh", window=(2, 4), answer=_Answer(status=204), query="?v=1", whole=True)
@given(
    body=st.binary(min_size=1, max_size=400),
    window=st.tuples(st.integers(0, 399), st.integers(1, 64)),
    answer=_ANSWERS,
    query=st.sampled_from(["", "?v=1"]),
    whole=st.booleans(),
)
def test_a_range_read_gives_the_bytes_asked_for_or_raises(  # noqa: PLR0913, PLR0917
    host: HttpsServer,
    body: bytes,
    window: tuple[int, int],
    answer: _Answer,
    query: str,
    whole: bool,
) -> None:
    start = window[0] % len(body)
    end = start + window[1]
    _serve(host, answer, body, (start, end))
    url = host.url(f"x{query}")

    got = _read(lambda: _store.get_range(url, start, end, or_whole=whole))
    assert got in (None, body[start:end])
    fine = answer.status in (200, 203) and answer.coding is None and answer.sent is None
    part = answer.status == 200 and answer.ranges and end <= len(body)
    if fine and not answer.shift and (whole or part):
        assert got == body[start:end]


@_TRANSPORTS
@pytest.mark.parametrize(
    "served", ["bytes 4-9/*", "bytes 4-9/8", "bytes 4-7/*", "", "items 4-9/99"]
)
def test_a_range_without_a_true_position_is_refused(
    host: HttpsServer, query: str, served: str
) -> None:
    """Only ``bytes 4-9/*`` can be right, and obstore cannot read it."""
    headers = {"Content-Range": served} if served else {}
    host.routes[f"/r{query}"] = Route(206, b"456789"[:4] if "4-7" in served else b"456789", headers)
    got = _read(lambda: _store.get_range(host.url(f"r{query}"), 4, 10))
    assert got == (b"456789" if served.endswith("*") and "9" in served and query else None)


@_TRANSPORTS
def test_a_small_answer_that_expands_past_the_limit_is_refused(
    host: HttpsServer, query: str
) -> None:
    packed = gzip.compress(bytes(50_000), mtime=0)
    host.routes[f"/bomb{query}"] = Route(body=packed, headers={"Content-Encoding": "gzip"})
    url = host.url(f"bomb{query}")
    assert len(packed) < 1000
    with pytest.raises(_store.StoreError, match="exceeds 1000 bytes"):
        _store.get(url, max_bytes=1000)
    assert _store.get(url, max_bytes=50_000) == bytes(50_000)


@_TRANSPORTS
@pytest.mark.parametrize("body", [b"{}", b"", gzip.compress(b"{}")[:-3]], ids=["plain", "0", "cut"])
def test_a_body_that_is_not_what_its_coding_says_is_unreadable(
    host: HttpsServer, query: str, body: bytes
) -> None:
    host.routes[f"/odd{query}"] = Route(body=body, headers={"Content-Encoding": "gzip"})
    with pytest.raises(_store.StoreError, match="gzip") as raised:
        _store.get(host.url(f"odd{query}"))
    assert raised.value.status is None


def test_two_gzip_members_are_one_body(host: HttpsServer) -> None:
    packed = gzip.compress(b'{"a"') + gzip.compress(b": 1}")
    host.routes["/two"] = Route(body=packed, headers={"Content-Encoding": "gzip"})
    assert _store.get(host.url("two")) == b'{"a": 1}'


@_TRANSPORTS
@pytest.mark.parametrize("sent", [0, 3])
def test_a_body_that_ends_early_is_no_file(host: HttpsServer, query: str, sent: int) -> None:
    host.routes[f"/cut{query}"] = Route(body=b"abcdefgh", honor_range=False, sent=sent)
    url = host.url(f"cut{query}")
    reads: list[Callable[[], object]] = [
        lambda: _store.get(url),
        lambda: _store.get(url, max_bytes=1000),
        lambda: _store.get_range(url, 0, 2),
        lambda: list(_store.stream(url, 64)),
    ]
    for read in reads:
        with pytest.raises(_store.StoreError, match="GET https://") as raised:
            read()
        assert raised.value.status is None


@_TRANSPORTS
def test_an_answer_without_content_is_no_file(host: HttpsServer, query: str) -> None:
    host.routes[f"/none{query}"] = Route(204, length=False)
    with pytest.raises(_store.StoreError, match="answered 204, expected 200"):
        _store.get(host.url(f"none{query}"))


@_TRANSPORTS
@pytest.mark.parametrize("ranges", [True, False])
def test_a_range_of_a_compressed_answer_is_no_range_of_the_file(
    host: HttpsServer, query: str, ranges: bool
) -> None:
    headers = {"Content-Encoding": "gzip"}
    host.routes[f"/z{query}"] = Route(
        body=gzip.compress(b"abcdef"), headers=headers, honor_range=ranges
    )
    for whole in (True, False):
        with pytest.raises(_store.StoreError, match=r"compressed|in place of a range"):
            _store.get_range(host.url(f"z{query}"), 2, 4, or_whole=whole)


@_TRANSPORTS
def test_a_body_with_a_coding_that_rashid_lacks_is_unreadable(
    host: HttpsServer, query: str
) -> None:
    for coding in ("br", "gzip, gzip"):
        host.routes[f"/b{query}"] = Route(body=b"{}", headers={"Content-Encoding": coding})
        with pytest.raises(_store.StoreError, match=f"{coding}: rashid cannot undo it"):
            _store.get(host.url(f"b{query}"))
