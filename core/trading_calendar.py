"""
trading_calendar.py

Deterministic, offline NYSE trading-session primitives.

This module answers three questions and nothing else:

    is this date an NYSE trading session?
    what is the previous NYSE trading session?
    what is the latest COMPLETED NYSE trading session as of <timestamp>?

It exists because equity daily-bar freshness cannot be expressed as a
duration. `now - bar_timestamp < 24h` rejects a valid Friday bar every
weekend and every holiday. Freshness for a daily strategy is a question
about *sessions*, so the session boundary has to be computable.

Why here, and why no dependency:

  * The holiday algorithm is the one already in core/market_data.py
    (`MarketData._get_market_holidays`), which was verified against the
    exchange's published calendars for 2021 and 2023-2027 and is correct on
    same-year holidays, including Good Friday. That method now delegates
    here so there is exactly one algorithm.
  * `pandas.tseries.holiday.USFederalHolidayCalendar` is NOT usable: it omits
    Good Friday (NYSE closed) and includes Columbus Day and Veterans Day
    (NYSE open), so it errs in both directions.
  * No exchange-calendar package is installed and none is added.
  * Alpaca's calendar endpoint is authoritative but is a network call on the
    decision path. Everything here is pure and offline.

This module deliberately contains no third-party imports, so it is testable
without constructing an AlpacaClient or importing the Alpaca SDK.

Known limitations, documented rather than papered over:

  * Early closes (half sessions, e.g. the day after Thanksgiving) are not
    modelled. A half session still produces a daily bar, so this does not
    affect daily freshness. It would matter for an intraday strategy.
  * Ad-hoc closures (national days of mourning, weather) are not modelled.
    Such a day is treated as a session, so the latest completed session would
    advance to a day with no bar and a freshness check would report stale --
    a false refusal, which is the safe direction.
  * A Saturday January 1 produces no closure at all, matching the exchange.
    The generic weekend rule would have moved it into the previous calendar
    year; see `_holiday_list`.
"""
from __future__ import annotations

import functools
from datetime import date, datetime, time, timedelta
from typing import FrozenSet, List, Union
from zoneinfo import ZoneInfo


__all__ = [
    "NYSE_TZ",
    "REGULAR_CLOSE_ET",
    "NaiveTimestampError",
    "nyse_holidays",
    "is_nyse_session",
    "previous_nyse_session",
    "latest_completed_nyse_session",
]


#: Session completion is defined in Eastern Time, not UTC and not local time.
NYSE_TZ = ZoneInfo("America/New_York")

#: Regular NYSE close. Early closes are not modelled -- see the module
#: docstring. A session is treated as completed at or after this wall-clock
#: time in NYSE_TZ.
REGULAR_CLOSE_ET = time(16, 0)


class NaiveTimestampError(ValueError):
    """
    A timezone-naive timestamp was supplied where an aware one is required.

    Subclasses ValueError so existing `except ValueError` handlers still catch
    it, while remaining a distinct type callers can single out.

    Guessing a timezone here would be unsafe in both available directions:
    assuming the local machine zone makes the answer depend on where the
    process runs, and assuming UTC silently shifts the session boundary by
    four or five hours. Bar timestamps in this repository are tz-aware UTC
    (`MarketData._parse_bars_response`), so a naive value arriving here means
    something upstream lost its timezone -- a bug, not a market condition.
    """


# ---------------------------------------------------------------------------
# Holiday calendar
# ---------------------------------------------------------------------------

def _adjust(d: date) -> date:
    """Move Saturday back to Friday, Sunday forward to Monday."""
    wd = d.weekday()
    if wd == 5:   # Saturday
        return d - timedelta(days=1)
    if wd == 6:   # Sunday
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th occurrence (1-based) of *weekday* in *month*/*year*."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of *weekday* in *month*/*year*."""
    if month == 12:
        last = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter(year: int) -> date:
    """Compute Easter Sunday using the Anonymous Gregorian algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _holiday_list(year: int) -> List[date]:
    """
    Return the NYSE holiday closures for *year* as a sorted list.

    Every returned date falls inside *year*. `nyse_holidays` asserts that
    invariant rather than filtering, so a future rule that emitted an
    out-of-year date would be loud instead of silently dropped.

    `MarketData._get_market_holidays` delegates here, so this is also the
    historical call surface.
    """
    holidays: List[date] = []

    # New Year's Day — Jan 1, with the exchange's own exception.
    #
    # The generic weekend rule would move a Saturday January 1 back to the
    # preceding Friday, which is December 31 of the PREVIOUS year. The NYSE
    # does not do that: it does not carry a New Year's closure into the prior
    # calendar year, so a Saturday January 1 produces no closure at all.
    # December 31 2021 traded normally even though January 1 2022 was a
    # Saturday, and the published-closure fixtures in
    # tests/test_trading_calendar.py show no observance in either year.
    #
    # A Sunday January 1 is still observed on the following Monday, which
    # stays inside the same year, so `_adjust` handles it unchanged.
    new_years = date(year, 1, 1)
    if new_years.weekday() != 5:          # not Saturday
        holidays.append(_adjust(new_years))

    # MLK Day — 3rd Monday in January
    holidays.append(_nth_weekday(year, 1, 0, 3))

    # Presidents Day — 3rd Monday in February
    holidays.append(_nth_weekday(year, 2, 0, 3))

    # Good Friday — Easter minus 2 days
    holidays.append(_easter(year) - timedelta(days=2))

    # Memorial Day — last Monday in May
    holidays.append(_last_weekday(year, 5, 0))

    # Juneteenth — June 19 (adjusted; added to the NYSE calendar from 2022)
    if year >= 2022:
        holidays.append(_adjust(date(year, 6, 19)))

    # Independence Day — July 4 (adjusted)
    holidays.append(_adjust(date(year, 7, 4)))

    # Labor Day — 1st Monday in September
    holidays.append(_nth_weekday(year, 9, 0, 1))

    # Thanksgiving — 4th Thursday in November
    holidays.append(_nth_weekday(year, 11, 3, 4))

    # Christmas — Dec 25 (adjusted)
    holidays.append(_adjust(date(year, 12, 25)))

    return sorted(set(holidays))


@functools.lru_cache(maxsize=256)
def nyse_holidays(year: int) -> FrozenSet[date]:
    """
    Return the NYSE holiday closures falling *within* *year*.

    Deterministic and offline. Cached because freshness checks call it often
    and the answer never changes for a given year.

    Args:
        year: Calendar year.

    Returns:
        Frozen set of dates in *year* on which the NYSE is closed.

    Every closure falls inside *year*. That is checked rather than enforced
    by filtering: a filter would silently swallow a future holiday rule that
    strayed outside the year, which is exactly how the Saturday New Year's
    defect stayed invisible. If the invariant ever breaks, the calendar data
    is wrong and should say so.

    Raises:
        RuntimeError: A holiday rule produced a date outside *year*.
    """
    holidays = _holiday_list(year)
    outside = [d for d in holidays if d.year != year]
    if outside:
        raise RuntimeError(
            f"NYSE holiday rules produced {[str(d) for d in outside]} outside "
            f"year {year} — a holiday observance rule is wrong."
        )
    return frozenset(holidays)


# ---------------------------------------------------------------------------
# Session predicates
# ---------------------------------------------------------------------------

def is_nyse_session(day: date) -> bool:
    """
    True if *day* is a regular NYSE trading session.

    A session is a weekday that is not an NYSE holiday. Early closes count as
    sessions (they produce a daily bar); ad-hoc closures are not modelled.

    Args:
        day: Calendar date. `datetime` instances are accepted and reduced to
             their date component.

    Returns:
        True if the exchange trades on *day*.
    """
    if isinstance(day, datetime):
        day = day.date()
    if day.weekday() >= 5:          # Saturday, Sunday
        return False
    return day not in nyse_holidays(day.year)


def previous_nyse_session(day: date) -> date:
    """
    Return the most recent NYSE session strictly before *day*.

    *day* itself need not be a session, so this is well defined for weekends
    and holidays.

    Args:
        day: Calendar date (or datetime, reduced to its date).

    Returns:
        A date that is a weekday and not an NYSE holiday.

    Raises:
        RuntimeError: No session found within a bounded search window. This
            cannot happen with the real calendar -- the longest modelled
            closure is four days -- so it means the holiday data is wrong
            rather than that the market was shut for a fortnight.
    """
    if isinstance(day, datetime):
        day = day.date()
    candidate = day - timedelta(days=1)
    # 14 days is far beyond the longest modelled closure (Thanksgiving and
    # Christmas weeks reach four); a wider window would hide bad data.
    for _ in range(14):
        if is_nyse_session(candidate):
            return candidate
        candidate -= timedelta(days=1)
    raise RuntimeError(
        f"No NYSE session found in the 14 days before {day} — the holiday "
        f"calendar is almost certainly wrong."
    )


def latest_completed_nyse_session(now: Union[datetime, "object"]) -> date:
    """
    Return the latest NYSE session that has already finished as of *now*.

    This is the reference point for equity daily-bar freshness: the newest
    daily bar that should exist. It is a session question, not a duration
    question, which is why a Friday bar stays valid all weekend and through a
    holiday.

    Completion is evaluated in America/New_York, because the NYSE close is
    defined in Eastern Time. A session counts as completed at or after
    REGULAR_CLOSE_ET (16:00). At exactly 16:00:00 ET the session IS complete.

    Note for the caller: this returns the session that *should* have a bar,
    not a claim that the venue has published one yet. Publication lag is a
    separate concern and belongs to whatever tolerance the freshness check
    applies on top of this value.

    Args:
        now: Timezone-aware datetime (or pandas Timestamp). Any zone is
             accepted and converted to Eastern internally.

    Returns:
        Date of the latest completed session.

    Raises:
        NaiveTimestampError: *now* has no timezone. See that class for why a
            zone is never guessed here.
        TypeError: *now* is not a datetime-like object.
    """
    if not isinstance(now, datetime):
        # pandas.Timestamp subclasses datetime, so it passes the check above.
        raise TypeError(
            f"latest_completed_nyse_session requires a datetime, got "
            f"{type(now).__name__}"
        )
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise NaiveTimestampError(
            "latest_completed_nyse_session requires a timezone-aware "
            "timestamp. A naive value cannot be placed on the NYSE clock "
            "without guessing a zone, and guessing would make the session "
            "boundary depend on where this process happens to run."
        )

    et = now.astimezone(NYSE_TZ)
    today = et.date()

    if is_nyse_session(today) and et.time() >= REGULAR_CLOSE_ET:
        return today
    return previous_nyse_session(today)
