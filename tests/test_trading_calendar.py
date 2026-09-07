"""
tests/test_trading_calendar.py

NYSE session primitives must be correct and deterministic.

These are the clock primitives every later R2 freshness check will rest on,
so they are pinned hard. Equity daily-bar freshness cannot be a duration:
`now - bar < 24h` rejects a valid Friday bar every weekend and every holiday.
It is a question about sessions, so the session boundary has to be right.

Every test uses frozen fabricated timestamps. A test that reads the real clock
passes on a Sunday and fails on a Tuesday, which is worse than no test.

Holiday expectations are the exchange's published closures, not a library's
idea of them. `pandas.USFederalHolidayCalendar` errs in both directions here
(omits Good Friday, includes Columbus and Veterans Day), which is why it is
not used and why those cases are asserted explicitly.

No network, no AlpacaClient, no Alpaca SDK import required by this module.
"""
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from core.trading_calendar import (
    NYSE_TZ,
    REGULAR_CLOSE_ET,
    NaiveTimestampError,
    _holiday_list,
    is_nyse_session,
    latest_completed_nyse_session,
    nyse_holidays,
    previous_nyse_session,
)


ET = NYSE_TZ
UTC = timezone.utc


def _et(y, m, d, hh=12, mm=0, ss=0):
    """A timezone-aware Eastern timestamp."""
    return datetime(y, m, d, hh, mm, ss, tzinfo=ET)


#: NYSE closures as published by the exchange. Sourced per year, not derived,
#: so the algorithm is checked against an independent statement of the answer.
ACTUAL_NYSE_HOLIDAYS = {
    2021: {"01-01", "01-18", "02-15", "04-02", "05-31", "07-05", "09-06",
           "11-25", "12-24"},
    2022: {"01-17", "02-21", "04-15", "05-30", "06-20", "07-04", "09-05",
           "11-24", "12-26"},
    2023: {"01-02", "01-16", "02-20", "04-07", "05-29", "06-19", "07-04",
           "09-04", "11-23", "12-25"},
    2024: {"01-01", "01-15", "02-19", "03-29", "05-27", "06-19", "07-04",
           "09-02", "11-28", "12-25"},
    2025: {"01-01", "01-20", "02-17", "04-18", "05-26", "06-19", "07-04",
           "09-01", "11-27", "12-25"},
    2026: {"01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03",
           "09-07", "11-26", "12-25"},
    2027: {"01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05",
           "09-06", "11-25", "12-24"},
}


# ---------------------------------------------------------------------------
# Holiday calendar — checked against the exchange, across many years
# ---------------------------------------------------------------------------

class TestHolidayCalendarMatchesTheExchange:

    @pytest.mark.parametrize("year", sorted(ACTUAL_NYSE_HOLIDAYS))
    def test_year_matches_published_closures_exactly(self, year):
        got = {d.strftime("%m-%d") for d in nyse_holidays(year)}
        expected = ACTUAL_NYSE_HOLIDAYS[year]
        assert got == expected, (
            f"{year}: missing={sorted(expected - got)} extra={sorted(got - expected)}"
        )

    @pytest.mark.parametrize("year", sorted(ACTUAL_NYSE_HOLIDAYS))
    def test_every_returned_date_falls_inside_the_year(self, year):
        assert all(d.year == year for d in nyse_holidays(year))

    @pytest.mark.parametrize("year", sorted(ACTUAL_NYSE_HOLIDAYS))
    def test_no_holiday_lands_on_a_weekend(self, year):
        """Observed dates are always weekdays; a weekend entry is a bug."""
        weekend = [d for d in nyse_holidays(year) if d.weekday() >= 5]
        assert weekend == [], weekend


class TestNamedHolidays:
    """One test per named holiday, so a failure says which rule broke."""

    def test_new_years_day(self):
        assert date(2026, 1, 1) in nyse_holidays(2026)      # Thursday
        assert date(2023, 1, 2) in nyse_holidays(2023)      # Jan 1 Sunday -> Mon

    def test_mlk_day_is_third_monday_of_january(self):
        for y, d in ((2025, 20), (2026, 19), (2027, 18)):
            got = date(y, 1, d)
            assert got in nyse_holidays(y)
            assert got.weekday() == 0

    def test_presidents_day_is_third_monday_of_february(self):
        for y, d in ((2025, 17), (2026, 16), (2027, 15)):
            got = date(y, 2, d)
            assert got in nyse_holidays(y)
            assert got.weekday() == 0

    def test_good_friday_is_closed(self):
        """
        The single most important holiday here: Good Friday is an NYSE closure
        and is absent from every federal-holiday calendar.
        """
        for y, m, d in ((2024, 3, 29), (2025, 4, 18), (2026, 4, 3), (2027, 3, 26)):
            got = date(y, m, d)
            assert got in nyse_holidays(y), f"Good Friday {got} not closed"
            assert got.weekday() == 4, "Good Friday must be a Friday"
            assert not is_nyse_session(got)

    def test_memorial_day_is_last_monday_of_may(self):
        for y, d in ((2025, 26), (2026, 25), (2027, 31)):
            got = date(y, 5, d)
            assert got in nyse_holidays(y)
            assert got.weekday() == 0
            assert (got + timedelta(days=7)).month == 6, "must be the LAST Monday"

    def test_juneteenth_observed_from_2022_only(self):
        assert date(2026, 6, 19) in nyse_holidays(2026)
        assert date(2022, 6, 20) in nyse_holidays(2022)     # Jun 19 Sunday -> Mon
        # The NYSE first observed Juneteenth in 2022.
        assert not any(d.month == 6 and 17 <= d.day <= 21
                       for d in nyse_holidays(2021))

    def test_independence_day_observed_rules(self):
        assert date(2025, 7, 4) in nyse_holidays(2025)      # Friday, itself
        assert date(2026, 7, 3) in nyse_holidays(2026)      # Jul 4 Sat -> Fri
        assert date(2027, 7, 5) in nyse_holidays(2027)      # Jul 4 Sun -> Mon

    def test_labor_day_is_first_monday_of_september(self):
        for y, d in ((2025, 1), (2026, 7), (2027, 6)):
            got = date(y, 9, d)
            assert got in nyse_holidays(y)
            assert got.weekday() == 0
            assert got.day <= 7, "must be the FIRST Monday"

    def test_thanksgiving_is_fourth_thursday_of_november(self):
        for y, d in ((2025, 27), (2026, 26), (2027, 25)):
            got = date(y, 11, d)
            assert got in nyse_holidays(y)
            assert got.weekday() == 3

    def test_christmas_observed_rules(self):
        assert date(2026, 12, 25) in nyse_holidays(2026)    # Friday, itself
        assert date(2027, 12, 24) in nyse_holidays(2027)    # Dec 25 Sat -> Fri
        assert date(2022, 12, 26) in nyse_holidays(2022)    # Dec 25 Sun -> Mon


class TestDaysTheNYSEDoesNotObserve:
    """
    The federal calendar closes for these; the NYSE trades. Getting this wrong
    would reject a perfectly fresh bar.
    """

    @pytest.mark.parametrize("y,m,d", [(2024, 10, 14), (2025, 10, 13), (2026, 10, 12)])
    def test_columbus_day_is_a_trading_session(self, y, m, d):
        assert date(y, m, d) not in nyse_holidays(y)
        assert is_nyse_session(date(y, m, d))

    @pytest.mark.parametrize("y,m,d", [(2024, 11, 11), (2025, 11, 11), (2026, 11, 11)])
    def test_veterans_day_is_a_trading_session(self, y, m, d):
        assert date(y, m, d) not in nyse_holidays(y)
        assert is_nyse_session(date(y, m, d))

    def test_day_after_thanksgiving_is_a_session(self):
        """A half session still produces a daily bar, so it counts."""
        for y, m, d in ((2025, 11, 28), (2026, 11, 27)):
            assert is_nyse_session(date(y, m, d))

    def test_christmas_eve_full_day_is_a_session(self):
        # 2026-12-24 is a Thursday and not a closure (Christmas is the 25th).
        assert is_nyse_session(date(2026, 12, 24))


class TestSaturdayNewYearRule:
    """
    A Saturday January 1 produces NO NYSE closure at all.

    The inherited generic weekend rule moved a Saturday holiday back to the
    preceding Friday. For January 1 that Friday is December 31 of the PREVIOUS
    calendar year, and the NYSE does not carry a New Year's closure backwards
    across a year boundary -- December 31 2021 traded normally even though
    January 1 2022 was a Saturday.

    The published-closure fixtures above state this independently: the 2022
    fixture has no January entry other than MLK, and the 2021 fixture has no
    December 31 entry. So a Saturday January 1 yields nothing in either year.

    Nine years between 2000 and 2060 are affected. Each previously gained one
    false closure; the correction removes exactly that date and nothing else.
    """

    SATURDAY_NEW_YEARS = [2000, 2005, 2011, 2022, 2028, 2033, 2039, 2050, 2056]

    def test_2021_12_31_is_an_nyse_session(self):
        """The concrete case: it traded, so it must not be a closure."""
        assert is_nyse_session(date(2021, 12, 31))
        assert date(2021, 12, 31) not in nyse_holidays(2021)
        assert date(2021, 12, 31) not in nyse_holidays(2022)

    def test_raw_holiday_list_for_2022_excludes_2021_12_31(self):
        assert date(2021, 12, 31) not in _holiday_list(2022)

    def test_public_holidays_for_2022_exclude_2021_12_31(self):
        assert date(2021, 12, 31) not in nyse_holidays(2022)

    @pytest.mark.parametrize("year", SATURDAY_NEW_YEARS)
    def test_saturday_jan_1_creates_no_prior_year_closure(self, year):
        assert date(year - 1, 12, 31) not in _holiday_list(year)
        assert date(year - 1, 12, 31) not in nyse_holidays(year)
        assert is_nyse_session(date(year - 1, 12, 31)), (
            f"{year - 1}-12-31 was a Friday session; Jan 1 {year} being a "
            f"Saturday must not close it"
        )

    @pytest.mark.parametrize("year", SATURDAY_NEW_YEARS)
    def test_saturday_jan_1_creates_no_closure_in_its_own_year_either(self, year):
        """
        The observance is dropped, not shifted forward. A Monday January 3
        closure would be just as wrong as the December 31 one.
        """
        january = sorted(d for d in nyse_holidays(year) if d.month == 1)
        assert all(d.day >= 15 for d in january), (
            f"{year} has an early-January closure {january}; the only January "
            f"holiday in a Saturday-New-Year year is MLK Day"
        )

    @pytest.mark.parametrize("year", SATURDAY_NEW_YEARS)
    def test_saturday_new_year_years_have_no_new_years_observance(self, year):
        assert not any(
            d.month == 1 and d.day <= 5 for d in nyse_holidays(year)
        )

    def test_no_out_of_year_date_is_ever_emitted(self):
        """
        The root cause is fixed, so the invariant holds without filtering.
        `nyse_holidays` now raises rather than silently dropping, which is
        what makes this a guard instead of a coincidence.
        """
        for y in range(2000, 2061):
            assert all(d.year == y for d in _holiday_list(y)), y
            assert all(d.year == y for d in nyse_holidays(y)), y

    def test_nyse_holidays_raises_on_an_out_of_year_date(self):
        """
        Positive control for the guard: if a future rule strays outside the
        year it must be loud, not filtered away.
        """
        import core.trading_calendar as tc
        real = tc._holiday_list
        tc.nyse_holidays.cache_clear()
        try:
            tc._holiday_list = lambda year: [date(year - 1, 12, 31)]
            with pytest.raises(RuntimeError, match="outside year"):
                tc.nyse_holidays(2099)
        finally:
            tc._holiday_list = real
            tc.nyse_holidays.cache_clear()


class TestOtherObservedDateRulesUnchanged:
    """
    Only the New Year's cross-year case changed. Every other weekend
    observance must behave exactly as before.
    """

    def test_sunday_new_year_still_observes_monday(self):
        # Jan 1 2023 was a Sunday -> Monday Jan 2, inside the same year.
        assert date(2023, 1, 2) in nyse_holidays(2023)
        assert not is_nyse_session(date(2023, 1, 2))
        # Jan 1 2017 Sunday -> Monday Jan 2 2017.
        assert date(2017, 1, 2) in nyse_holidays(2017)

    def test_weekday_new_year_is_observed_on_the_day(self):
        assert date(2026, 1, 1) in nyse_holidays(2026)   # Thursday
        assert date(2025, 1, 1) in nyse_holidays(2025)   # Wednesday

    def test_saturday_independence_day_still_observes_friday(self):
        # Jul 4 2026 Saturday -> Friday Jul 3.
        assert date(2026, 7, 3) in nyse_holidays(2026)
        assert date(2020, 7, 3) in nyse_holidays(2020)   # Jul 4 2020 Saturday
        assert not is_nyse_session(date(2026, 7, 3))

    def test_sunday_independence_day_still_observes_monday(self):
        assert date(2027, 7, 5) in nyse_holidays(2027)   # Jul 4 2027 Sunday
        assert date(2021, 7, 5) in nyse_holidays(2021)

    def test_saturday_christmas_still_observes_friday(self):
        # Dec 25 2027 Saturday -> Friday Dec 24.
        assert date(2027, 12, 24) in nyse_holidays(2027)
        assert date(2021, 12, 24) in nyse_holidays(2021)  # Dec 25 2021 Saturday
        assert not is_nyse_session(date(2027, 12, 24))

    def test_sunday_christmas_still_observes_monday(self):
        assert date(2022, 12, 26) in nyse_holidays(2022)  # Dec 25 2022 Sunday
        assert date(2016, 12, 26) in nyse_holidays(2016)

    def test_saturday_juneteenth_still_observes_friday(self):
        # Jun 19 2027 is a Saturday -> Friday Jun 18.
        assert date(2027, 6, 18) in nyse_holidays(2027)

    def test_sunday_juneteenth_still_observes_monday(self):
        # Jun 19 2022 Sunday -> Monday Jun 20.
        assert date(2022, 6, 20) in nyse_holidays(2022)

    def test_only_new_years_gained_an_exception(self):
        """
        Every non-New-Year holiday still follows the generic rule, so no
        observance may land on a weekend and none may leave its year.
        """
        for y in range(2000, 2061):
            for d in nyse_holidays(y):
                assert d.weekday() < 5, (y, d)
                assert d.year == y, (y, d)


class TestPreviousSessionAroundTheCorrectedBoundary:
    """The 2022 New Year boundary, which the defect got wrong."""

    def test_previous_session_from_2022_01_03(self):
        # Monday Jan 3 2022 -> Friday Dec 31 2021, which traded.
        assert previous_nyse_session(date(2022, 1, 3)) == date(2021, 12, 31)

    def test_previous_session_from_the_saturday_new_year(self):
        assert previous_nyse_session(date(2022, 1, 1)) == date(2021, 12, 31)

    def test_previous_session_from_2022_01_04(self):
        assert previous_nyse_session(date(2022, 1, 4)) == date(2022, 1, 3)

    @pytest.mark.parametrize("year", [2000, 2005, 2011, 2022, 2028, 2033])
    def test_previous_session_across_every_saturday_new_year(self, year):
        got = previous_nyse_session(date(year, 1, 3))
        assert got == date(year - 1, 12, 31), (year, got)


class TestLatestCompletedAroundTheCorrectedBoundary:

    def test_saturday_new_year_returns_december_31(self):
        assert latest_completed_nyse_session(_et(2022, 1, 1, 12)) == date(2021, 12, 31)

    def test_sunday_after_saturday_new_year(self):
        assert latest_completed_nyse_session(_et(2022, 1, 2, 20)) == date(2021, 12, 31)

    def test_monday_january_3_before_close(self):
        assert latest_completed_nyse_session(_et(2022, 1, 3, 10)) == date(2021, 12, 31)

    def test_monday_january_3_after_close(self):
        assert latest_completed_nyse_session(_et(2022, 1, 3, 16, 30)) == date(2022, 1, 3)

    def test_december_31_2021_after_close_is_itself(self):
        """The decisive assertion: it was a session, so it completes."""
        assert latest_completed_nyse_session(_et(2021, 12, 31, 16, 30)) == date(2021, 12, 31)

    def test_december_31_2021_before_close_is_december_30(self):
        assert latest_completed_nyse_session(_et(2021, 12, 31, 12, 0)) == date(2021, 12, 30)


# ---------------------------------------------------------------------------
# is_nyse_session
# ---------------------------------------------------------------------------

class TestIsNyseSession:

    def test_ordinary_weekday_is_a_session(self):
        assert is_nyse_session(date(2026, 9, 8))     # Tuesday

    @pytest.mark.parametrize("d", [date(2026, 9, 5), date(2026, 9, 6)])
    def test_weekend_is_not_a_session(self, d):
        assert not is_nyse_session(d)

    def test_holiday_is_not_a_session(self):
        assert not is_nyse_session(date(2026, 9, 7))   # Labor Day

    def test_accepts_a_datetime_and_uses_its_date(self):
        assert is_nyse_session(datetime(2026, 9, 8, 23, 59))
        assert not is_nyse_session(datetime(2026, 9, 7, 9, 30))

    def test_deterministic(self):
        assert is_nyse_session(date(2026, 9, 8)) is is_nyse_session(date(2026, 9, 8))


# ---------------------------------------------------------------------------
# previous_nyse_session
# ---------------------------------------------------------------------------

class TestPreviousNyseSession:

    def test_normal_weekday(self):
        assert previous_nyse_session(date(2026, 9, 10)) == date(2026, 9, 9)

    def test_monday_goes_back_to_friday(self):
        assert previous_nyse_session(date(2026, 9, 14)) == date(2026, 9, 11)

    def test_from_a_holiday(self):
        # Labor Day Monday 2026-09-07 -> Friday 2026-09-04
        assert previous_nyse_session(date(2026, 9, 7)) == date(2026, 9, 4)

    def test_from_the_day_after_a_holiday(self):
        # Tuesday after Labor Day -> Friday, because Monday was closed
        assert previous_nyse_session(date(2026, 9, 8)) == date(2026, 9, 4)

    @pytest.mark.parametrize("d,expected", [
        (date(2026, 9, 5), date(2026, 9, 4)),    # Saturday -> Friday
        (date(2026, 9, 6), date(2026, 9, 4)),    # Sunday   -> Friday
    ])
    def test_from_a_weekend(self, d, expected):
        assert previous_nyse_session(d) == expected

    def test_consecutive_closure_thanksgiving_week(self):
        # Thanksgiving Thu 2026-11-26 closed; Fri 27 is a (half) session.
        assert previous_nyse_session(date(2026, 11, 27)) == date(2026, 11, 25)
        assert previous_nyse_session(date(2026, 11, 30)) == date(2026, 11, 27)

    def test_consecutive_closure_christmas_weekend(self):
        # Christmas Fri 2026-12-25 closed; the 26th/27th are the weekend.
        assert previous_nyse_session(date(2026, 12, 28)) == date(2026, 12, 24)

    def test_year_boundary(self):
        # New Year's Day 2026-01-01 was a Thursday and closed.
        assert previous_nyse_session(date(2026, 1, 1)) == date(2025, 12, 31)
        assert previous_nyse_session(date(2026, 1, 2)) == date(2025, 12, 31)

    def test_year_boundary_into_a_saturday_new_year(self):
        # 2022-01-01 was a Saturday; 2021-12-31 traded.
        assert previous_nyse_session(date(2022, 1, 3)) == date(2021, 12, 31)

    @pytest.mark.parametrize("start", [
        date(2026, 1, 1), date(2026, 4, 3), date(2026, 7, 4), date(2026, 9, 7),
        date(2026, 11, 26), date(2026, 12, 25), date(2026, 6, 6),
    ])
    def test_never_returns_a_weekend_or_holiday(self, start):
        got = previous_nyse_session(start)
        assert got.weekday() < 5, f"{got} is a weekend"
        assert got not in nyse_holidays(got.year), f"{got} is a holiday"
        assert got < start

    def test_walking_back_a_full_year_never_lands_on_a_closure(self):
        """Exhaustive sweep: every day of 2026 must yield a real session."""
        d = date(2026, 1, 1)
        while d <= date(2026, 12, 31):
            got = previous_nyse_session(d)
            assert is_nyse_session(got), (d, got)
            d += timedelta(days=1)


# ---------------------------------------------------------------------------
# latest_completed_nyse_session
# ---------------------------------------------------------------------------

class TestLatestCompletedSession:
    """
    Frozen timestamps only. 2026-09-08 is the Tuesday after Labor Day, which
    makes it a useful anchor: the previous session is the Friday, not the
    Monday.
    """

    def test_tuesday_10_00_returns_monday(self):
        # 2026-09-15 Tue; 2026-09-14 Mon is a normal session.
        assert latest_completed_nyse_session(_et(2026, 9, 15, 10, 0)) == date(2026, 9, 14)

    def test_tuesday_15_59_returns_monday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 15, 15, 59)) == date(2026, 9, 14)

    def test_exact_close_boundary_16_00_00_counts_as_completed(self):
        """
        The boundary is defined inclusive: at exactly 16:00:00 ET the session
        IS complete. Documented so the choice is deliberate rather than
        incidental.
        """
        assert REGULAR_CLOSE_ET == time(16, 0)
        assert latest_completed_nyse_session(_et(2026, 9, 15, 16, 0, 0)) == date(2026, 9, 15)

    def test_one_second_before_the_boundary_is_not_completed(self):
        assert latest_completed_nyse_session(_et(2026, 9, 15, 15, 59, 59)) == date(2026, 9, 14)

    def test_tuesday_16_01_returns_tuesday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 15, 16, 1)) == date(2026, 9, 15)

    def test_saturday_returns_friday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 12, 10, 0)) == date(2026, 9, 11)

    def test_sunday_returns_friday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 13, 22, 0)) == date(2026, 9, 11)

    def test_sunday_late_evening_still_returns_friday(self):
        """A Friday bar must stay valid all weekend — the core requirement."""
        assert latest_completed_nyse_session(_et(2026, 9, 13, 23, 59, 59)) == date(2026, 9, 11)

    def test_monday_pre_market_returns_previous_friday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 14, 6, 0)) == date(2026, 9, 11)

    def test_monday_intraday_returns_previous_friday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 14, 11, 30)) == date(2026, 9, 11)

    def test_monday_after_close_returns_monday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 14, 16, 30)) == date(2026, 9, 14)

    def test_labor_day_2026_returns_the_prior_friday(self):
        """2026-09-07 is Labor Day; nothing completes that day."""
        for hh in (6, 12, 16, 23):
            assert latest_completed_nyse_session(_et(2026, 9, 7, hh, 0)) == date(2026, 9, 4)

    def test_day_after_labor_day_before_close_returns_the_friday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 8, 12, 0)) == date(2026, 9, 4)

    def test_day_after_labor_day_after_close_returns_that_tuesday(self):
        assert latest_completed_nyse_session(_et(2026, 9, 8, 16, 5)) == date(2026, 9, 8)

    def test_good_friday_returns_the_previous_session(self):
        # Good Friday 2026-04-03 -> Thursday 2026-04-02
        assert latest_completed_nyse_session(_et(2026, 4, 3, 12, 0)) == date(2026, 4, 2)

    def test_easter_monday_is_a_session(self):
        """NYSE reopens the Monday after Easter; nothing special about it."""
        assert latest_completed_nyse_session(_et(2026, 4, 6, 16, 30)) == date(2026, 4, 6)

    def test_day_after_thanksgiving(self):
        # Thu 2026-11-26 closed. Fri 27 before close -> Wed 25.
        assert latest_completed_nyse_session(_et(2026, 11, 27, 11, 0)) == date(2026, 11, 25)
        # Fri 27 after 16:00 -> Fri 27 (half session still produces a bar).
        assert latest_completed_nyse_session(_et(2026, 11, 27, 16, 30)) == date(2026, 11, 27)
        # Following Monday -> Fri 27.
        assert latest_completed_nyse_session(_et(2026, 11, 30, 9, 0)) == date(2026, 11, 27)

    def test_christmas_2026_edge(self):
        # Christmas Fri 2026-12-25 closed -> Thu 24.
        assert latest_completed_nyse_session(_et(2026, 12, 25, 12, 0)) == date(2026, 12, 24)
        assert latest_completed_nyse_session(_et(2026, 12, 28, 9, 0)) == date(2026, 12, 24)

    def test_observed_christmas_2022_edge(self):
        # Dec 25 2022 Sunday -> observed Monday Dec 26.
        assert latest_completed_nyse_session(_et(2022, 12, 26, 12, 0)) == date(2022, 12, 23)

    def test_year_boundary(self):
        # New Year's Day 2026-01-01 Thursday, closed.
        assert latest_completed_nyse_session(_et(2026, 1, 1, 12, 0)) == date(2025, 12, 31)
        assert latest_completed_nyse_session(_et(2026, 1, 2, 10, 0)) == date(2025, 12, 31)
        assert latest_completed_nyse_session(_et(2026, 1, 2, 16, 30)) == date(2026, 1, 2)

    def test_saturday_new_year_boundary(self):
        # 2022-01-01 Saturday; 2021-12-31 Friday traded.
        assert latest_completed_nyse_session(_et(2022, 1, 1, 12, 0)) == date(2021, 12, 31)
        assert latest_completed_nyse_session(_et(2022, 1, 3, 9, 0)) == date(2021, 12, 31)

    def test_multi_day_closure_is_handled_by_walking_back(self):
        # Fri 2026-07-03 (Independence observed) + weekend -> Thu 07-02.
        assert latest_completed_nyse_session(_et(2026, 7, 3, 12, 0)) == date(2026, 7, 2)
        assert latest_completed_nyse_session(_et(2026, 7, 5, 12, 0)) == date(2026, 7, 2)
        assert latest_completed_nyse_session(_et(2026, 7, 6, 9, 0)) == date(2026, 7, 2)

    def test_result_is_always_a_real_session(self):
        """Exhaustive sweep of 2026 at two times of day."""
        d = date(2026, 1, 1)
        while d <= date(2026, 12, 31):
            for hh in (9, 20):
                got = latest_completed_nyse_session(_et(d.year, d.month, d.day, hh))
                assert is_nyse_session(got), (d, hh, got)
                assert got <= d
            d += timedelta(days=1)


# ---------------------------------------------------------------------------
# Timezone discipline
# ---------------------------------------------------------------------------

class TestTimezoneHandling:

    def test_utc_input_converts_to_eastern(self):
        """
        2026-09-15 20:30 UTC is 16:30 EDT — after the close, so that Tuesday
        is complete. Judged in UTC alone it would look like the evening of a
        different notional day.
        """
        assert latest_completed_nyse_session(
            datetime(2026, 9, 15, 20, 30, tzinfo=UTC)) == date(2026, 9, 15)

    def test_utc_input_before_close_in_eastern(self):
        # 19:30 UTC = 15:30 EDT, still open.
        assert latest_completed_nyse_session(
            datetime(2026, 9, 15, 19, 30, tzinfo=UTC)) == date(2026, 9, 14)

    def test_utc_midnight_is_the_previous_eastern_evening(self):
        """
        2026-09-16 00:30 UTC is 2026-09-15 20:30 EDT — the Tuesday, after its
        close. A naive date() on the UTC value would say Wednesday.
        """
        assert latest_completed_nyse_session(
            datetime(2026, 9, 16, 0, 30, tzinfo=UTC)) == date(2026, 9, 15)

    def test_non_et_non_utc_zone_converts_correctly(self):
        """Tokyo: 2026-09-16 05:30 JST = 2026-09-15 16:30 EDT."""
        tokyo = ZoneInfo("Asia/Tokyo")
        assert latest_completed_nyse_session(
            datetime(2026, 9, 16, 5, 30, tzinfo=tokyo)) == date(2026, 9, 15)

    def test_london_zone_converts_correctly(self):
        london = ZoneInfo("Europe/London")
        # 21:30 BST = 16:30 EDT on the same date.
        assert latest_completed_nyse_session(
            datetime(2026, 9, 15, 21, 30, tzinfo=london)) == date(2026, 9, 15)

    def test_fixed_offset_input_is_accepted(self):
        plus2 = timezone(timedelta(hours=2))
        # 22:30 +02:00 = 16:30 EDT.
        assert latest_completed_nyse_session(
            datetime(2026, 9, 15, 22, 30, tzinfo=plus2)) == date(2026, 9, 15)

    def test_naive_input_refuses(self):
        with pytest.raises(NaiveTimestampError):
            latest_completed_nyse_session(datetime(2026, 9, 15, 16, 30))

    def test_naive_refusal_is_a_valueerror_subclass(self):
        """Existing `except ValueError` handlers must still catch it."""
        assert issubclass(NaiveTimestampError, ValueError)
        with pytest.raises(ValueError):
            latest_completed_nyse_session(datetime(2026, 9, 15))

    def test_naive_refusal_explains_why(self):
        with pytest.raises(NaiveTimestampError) as exc:
            latest_completed_nyse_session(datetime(2026, 9, 15))
        msg = str(exc.value)
        assert "timezone-aware" in msg
        assert "guess" in msg.lower()

    def test_no_silent_local_or_utc_assumption(self):
        """
        A naive value must never be interpreted. If it were assumed local or
        UTC it would return a date instead of raising.
        """
        for naive in (datetime(2026, 9, 15, 16, 30),
                      datetime(2026, 9, 13, 23, 59),
                      datetime(2026, 9, 7, 12, 0)):
            with pytest.raises(NaiveTimestampError):
                latest_completed_nyse_session(naive)

    def test_non_datetime_input_raises_typeerror(self):
        for bad in (date(2026, 9, 15), "2026-09-15", 1788756791.0, None):
            with pytest.raises(TypeError):
                latest_completed_nyse_session(bad)

    def test_pandas_timestamp_is_accepted(self):
        """
        pandas.Timestamp subclasses datetime, and every bar index in this
        repository is a tz-aware pandas Timestamp.
        """
        import pandas as pd
        ts = pd.Timestamp("2026-09-15 20:30:00+00:00")
        assert latest_completed_nyse_session(ts) == date(2026, 9, 15)

    def test_naive_pandas_timestamp_refuses(self):
        import pandas as pd
        with pytest.raises(NaiveTimestampError):
            latest_completed_nyse_session(pd.Timestamp("2026-09-15 16:30:00"))


class TestDaylightSavingTransitions:
    """
    US DST changes on the second Sunday of March and the first Sunday of
    November. Both are Sundays, so no session lands on the transition itself,
    but the offset around them differs and the close boundary must still be
    evaluated in local Eastern wall-clock time.
    """

    def test_spring_forward_2026(self):
        # DST begins Sunday 2026-03-08.
        assert _et(2026, 3, 6, 12).utcoffset() == timedelta(hours=-5)   # EST
        assert _et(2026, 3, 10, 12).utcoffset() == timedelta(hours=-4)  # EDT
        assert latest_completed_nyse_session(_et(2026, 3, 8, 12)) == date(2026, 3, 6)
        assert latest_completed_nyse_session(_et(2026, 3, 9, 16, 30)) == date(2026, 3, 9)

    def test_fall_back_2026(self):
        # DST ends Sunday 2026-11-01.
        assert _et(2026, 10, 30, 12).utcoffset() == timedelta(hours=-4)  # EDT
        assert _et(2026, 11, 3, 12).utcoffset() == timedelta(hours=-5)   # EST
        assert latest_completed_nyse_session(_et(2026, 11, 1, 12)) == date(2026, 10, 30)
        assert latest_completed_nyse_session(_et(2026, 11, 2, 16, 30)) == date(2026, 11, 2)

    def test_close_boundary_in_utc_shifts_with_dst(self):
        """
        16:00 ET is 20:00 UTC under EDT and 21:00 UTC under EST. A check that
        hardcoded a UTC hour would be wrong for half the year.
        """
        # EDT: 20:00 UTC == 16:00 EDT -> complete.
        assert latest_completed_nyse_session(
            datetime(2026, 10, 30, 20, 0, tzinfo=UTC)) == date(2026, 10, 30)
        # EST: 20:00 UTC == 15:00 EST -> not complete.
        assert latest_completed_nyse_session(
            datetime(2026, 11, 3, 20, 0, tzinfo=UTC)) == date(2026, 11, 2)
        # EST: 21:00 UTC == 16:00 EST -> complete.
        assert latest_completed_nyse_session(
            datetime(2026, 11, 3, 21, 0, tzinfo=UTC)) == date(2026, 11, 3)


# ---------------------------------------------------------------------------
# Determinism, purity, and the delegation contract
# ---------------------------------------------------------------------------

class TestDeterminismAndPurity:

    def test_repeated_calls_agree(self):
        now = _et(2026, 9, 15, 16, 30)
        assert len({latest_completed_nyse_session(now) for _ in range(50)}) == 1

    def test_results_do_not_depend_on_the_wall_clock(self):
        """
        Every helper is a pure function of its arguments, so this suite gives
        the same answer whatever day it runs on.
        """
        assert latest_completed_nyse_session(_et(2026, 9, 13, 10)) == date(2026, 9, 11)
        assert nyse_holidays(2026) == nyse_holidays(2026)

    def test_module_imports_nothing_third_party(self):
        """
        Keeps the calendar testable without the Alpaca SDK and free of network
        risk. stdlib plus zoneinfo only.
        """
        import ast
        import core.trading_calendar as mod
        tree = ast.parse(open(mod.__file__).read())
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                roots.add(node.module.split(".")[0])
        allowed = {"__future__", "functools", "datetime", "typing", "zoneinfo"}
        assert roots <= allowed, f"unexpected imports: {sorted(roots - allowed)}"

    def test_holiday_set_is_immutable(self):
        assert isinstance(nyse_holidays(2026), frozenset)


class TestMarketDataDelegationUnchanged:
    """
    `MarketData._get_market_holidays` had zero callers, so extracting the
    algorithm must not change its output at all.
    """

    @staticmethod
    def _md():
        from core.market_data import MarketData
        return MarketData.__new__(MarketData)   # no client, no network

    @pytest.mark.parametrize("year", sorted(ACTUAL_NYSE_HOLIDAYS))
    def test_delegate_returns_the_raw_list(self, year):
        assert self._md()._get_market_holidays(year) == _holiday_list(year)

    def test_delegate_still_returns_a_list(self):
        got = self._md()._get_market_holidays(2026)
        assert isinstance(got, list)
        assert got == sorted(got)

    def test_delegate_no_longer_emits_the_saturday_new_year_artifact(self):
        """
        The one authorized behaviour change. The inherited implementation
        returned 2021-12-31 for 2022; the NYSE traded that Friday, so the
        corrected rule omits it. This method had zero callers, so nothing
        observed the old output.
        """
        assert date(2021, 12, 31) not in self._md()._get_market_holidays(2022)

    @pytest.mark.parametrize("year", [2000, 2005, 2011, 2022, 2028, 2033, 2039, 2050, 2056])
    def test_delegate_matches_the_corrected_rule_in_affected_years(self, year):
        assert self._md()._get_market_holidays(year) == _holiday_list(year)
        assert date(year - 1, 12, 31) not in self._md()._get_market_holidays(year)

    def test_delegate_unchanged_in_unaffected_years(self):
        """
        Only Saturday-January-1 years changed. Every other year's output is
        what the inherited algorithm produced.
        """
        for year in (2021, 2023, 2024, 2025, 2026, 2027):
            got = self._md()._get_market_holidays(year)
            assert {d.strftime("%m-%d") for d in got} == ACTUAL_NYSE_HOLIDAYS[year]

    def test_only_one_holiday_algorithm_exists(self):
        """A second calendar would drift out of step with this one."""
        import inspect

        import core.market_data as md_mod
        src = inspect.getsource(md_mod)
        assert "Anonymous Gregorian" not in src, (
            "market_data.py still contains an Easter implementation — the "
            "algorithm was duplicated rather than extracted"
        )
        assert "_holiday_list" in src, "market_data.py no longer delegates"
