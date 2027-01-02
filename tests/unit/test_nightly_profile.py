"""The nightly Hypothesis profile runs new examples, more of them, and prints how to replay one."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.conftest import scale_own_examples

pytestmark = pytest.mark.unit


def test_the_profile_is_random_even_where_hypothesis_detects_ci() -> None:
    nightly = settings.get_profile("nightly")
    assert not nightly.derandomize
    assert nightly.print_blob
    assert nightly.max_examples > settings.get_profile("default").max_examples


def test_a_test_with_its_own_example_count_is_scaled() -> None:
    runs = {"own": 0, "profile": 0}

    @settings(max_examples=3, database=None)
    @given(st.integers())
    def own(_value: int) -> None:
        runs["own"] += 1

    @given(st.integers())
    def profile(_value: int) -> None:
        runs["profile"] += 1

    scale_own_examples([own, profile], 10)
    own()
    profile()
    assert runs == {"own": 30, "profile": settings().max_examples}
