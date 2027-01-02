"""``parse_rfc3339`` accepts exactly the date-times of RFC 3339, section 5.6, and keeps their order."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from rashid_core._stac import parse_rfc3339

pytestmark = pytest.mark.unit

_OFFSET_MINUTES = st.integers(-(23 * 60 + 59), 23 * 60 + 59)
#: Far enough from both ends of the calendar that no offset leaves it.
_MOMENTS = st.datetimes(datetime(2, 1, 1), datetime(9998, 12, 31)).map(
    lambda moment: moment.replace(microsecond=0)
)
_FRACTIONS = st.just("") | st.from_regex(r"\.[0-9]{1,12}", fullmatch=True)
_ZULU = st.sampled_from(["Z", "z", "+00:00", "-00:00"])


def _offset(minutes: int) -> str:
    sign, size = "-" if minutes < 0 else "+", abs(minutes)
    return f"{sign}{size // 60:02}:{size % 60:02}"


def _local(utc: datetime, minutes: int) -> str:
    return (utc + timedelta(minutes=minutes)).isoformat()


@given(_MOMENTS, _FRACTIONS, _OFFSET_MINUTES, st.sampled_from("Tt "))
def test_each_date_time_of_the_grammar_is_read(
    utc: datetime, fraction: str, minutes: int, separator: str
) -> None:
    text = _local(utc, minutes).replace("T", separator) + fraction + _offset(minutes)
    microsecond = int(fraction[1:7].ljust(6, "0"))
    assert parse_rfc3339(text) == utc.replace(microsecond=microsecond, tzinfo=UTC)


@given(_MOMENTS, _FRACTIONS, _ZULU)
def test_each_spelling_of_utc_is_read(utc: datetime, fraction: str, zulu: str) -> None:
    parsed = parse_rfc3339(f"{utc.isoformat()}{fraction}{zulu}")
    assert parsed is not None
    assert parsed.replace(microsecond=0) == utc.replace(tzinfo=UTC)


#: Each form of ISO 8601, or near it, that the grammar does not have.
_FOREIGN = {
    "week date": lambda d, z: f"{d:%G-W%V-%u}T00:00:00{z}",
    "ordinal date": lambda d, z: f"{d:%Y-%j}T00:00:00{z}",
    "basic date": lambda d, z: f"{d:%Y%m%d}T00:00:00{z}",
    "basic time": lambda d, z: f"{d}T000000{z}",
    "hour only": lambda d, z: f"{d}T00{z}",
    "no seconds": lambda d, z: f"{d}T00:00{z}",
    "comma": lambda d, z: f"{d}T00:00:00,5{z}",
    "empty fraction": lambda d, z: f"{d}T00:00:00.{z}",
    "hour 24": lambda d, z: f"{d}T24:00:00{z}",
    "minute 60": lambda d, z: f"{d}T00:60:00{z}",
    "second 61": lambda d, z: f"{d}T23:59:61{z}",
    "date only": lambda d, _: f"{d}",
    "no offset": lambda d, _: f"{d}T00:00:00",
    "offset without a colon": lambda d, _: f"{d}T00:00:00+0000",
    "offset hour only": lambda d, _: f"{d}T00:00:00+00",
    "offset with seconds": lambda d, _: f"{d}T00:00:00+00:00:00",
    "offset hour 24": lambda d, _: f"{d}T00:00:00+24:00",
    "offset minute 60": lambda d, _: f"{d}T00:00:00+00:60",
    "two offsets": lambda d, z: f"{d}T00:00:00{z}Z",
    "other separator": lambda d, z: f"{d}_00:00:00{z}",
    "line break": lambda d, z: f"{d}T00:00:00{z}\n",
    "space before": lambda d, z: f" {d}T00:00:00{z}",
    "other digits": lambda d, z: f"{d}T00:00:0\u0660{z}",
    "day 32": lambda d, z: f"{d:%Y-%m}-32T00:00:00{z}",
    "month 13": lambda d, z: f"{d:%Y}-13-01T00:00:00{z}",
    "five digits in the year": lambda d, z: f"1{d}T00:00:00{z}",
}


@pytest.mark.parametrize("form", sorted(_FOREIGN))
@given(day=st.dates(date(1000, 1, 1)), zulu=_ZULU)
def test_no_other_form_is_read(form: str, day: date, zulu: str) -> None:
    assert parse_rfc3339(_FOREIGN[form](day, zulu)) is None


@given(_MOMENTS, _OFFSET_MINUTES, _FRACTIONS)
@example(datetime(2016, 12, 31), 0, "")
@example(datetime(1990, 12, 31), -8 * 60, "")
def test_a_leap_second_ends_a_month_of_utc(day: datetime, minutes: int, fraction: str) -> None:
    """RFC 3339, section 5.7: second 60 occurs at the end of a month, shifted by the offset."""
    minute = day.replace(hour=23, minute=59, second=0)
    text = _local(minute, minutes)[:-2] + "60" + fraction + _offset(minutes)
    parsed = parse_rfc3339(text)
    if (day + timedelta(days=1)).day != 1:
        assert parsed is None
        return
    assert parsed is not None
    midnight = (minute + timedelta(minutes=1)).replace(tzinfo=UTC)
    assert midnight - timedelta(seconds=1) < parsed < midnight


@given(_MOMENTS, st.integers(0, 23), st.integers(0, 58))
def test_a_leap_second_needs_the_last_minute(day: datetime, hour: int, minute: int) -> None:
    assert parse_rfc3339(f"{day:%Y-%m-}28T{hour:02}:{minute:02}:60Z") is None


def test_the_ends_of_the_calendar_raise_nothing() -> None:
    assert parse_rfc3339("9999-12-31T23:59:60-01:00") is None
    assert parse_rfc3339("0001-01-01T00:00:60+01:00") is None
    assert parse_rfc3339("9999-12-31T23:59:60Z") is not None
