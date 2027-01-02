"""Objects that read their files on the pool they run on always finish, with each result in order."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from rashid_core import data as data_pass
from rashid_core.data.reader import spread


@given(
    workers=st.integers(1, 4),
    objects=st.lists(st.lists(st.integers(), max_size=30), min_size=1, max_size=8),
)
def test_spread_gives_what_map_gives(workers: int, objects: list[list[int]]) -> None:
    started = threading.Semaphore(0)

    def call(item: int) -> int:
        started.release()
        return item * 2

    with ThreadPoolExecutor(workers) as pool:
        reader: Any = data_pass._EndableReader(None, threading.Event(), pool)  # type: ignore[arg-type]
        futures = [pool.submit(lambda own: list(spread(reader, call, own)), own) for own in objects]
        # Without the calls that an object runs itself, a full pool would wait for itself.
        found = [future.result(timeout=30) for future in futures]
    assert found == [[item * 2 for item in own] for own in objects]
    assert sum(1 for _ in iter(lambda: started.acquire(blocking=False), False)) == sum(
        map(len, objects)
    )
