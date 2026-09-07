"""
data_freshness.py

Market-data freshness for trading decisions (R2-A1).

Why this exists. Before the Step 25 fix, `get_latest_bars("SPY", 2000, "1Day")`
returned a perfectly shaped, monotonic, duplicate-free frame ending
2024-02-26 while Alpaca had completed data through 2026-09-04, and the live
inference window ended 2024-08-19. Every existing check passed: the row count
was exact, the index was strictly increasing, there were no duplicates. The
repository validated that bars were *well formed* and never that they were
*recent*. The retrieval defect is fixed, but nothing stopped a future bug or
vendor incident from feeding a stale window into a decision again.

Scope. This module answers one question -- is this bar window recent enough to
base a NEW or INCREASED exposure decision on? -- and refuses when it is not.
It is deliberately NOT wired into `MarketData`: `get_latest_bars` also serves
training, backtests, `--mode compare` and stress research, which legitimately
read old windows. Freshness is a trading-decision policy, so it is enforced by
the caller that is making a decision.

Two asset classes, two different clocks:

  * EQUITY DAILY freshness is a question about SESSIONS, not durations.
    `now - bar < 24h` rejects a valid Friday bar every weekend and every
    holiday. The rule compares the bar's date against the latest completed
    NYSE session from core.trading_calendar.
  * CRYPTO DAILY has no sessions -- it trades continuously and Alpaca labels
    each UTC day at midnight UTC, including the current in-progress day. The
    rule is a plain UTC age bound.

Everything here is a pure function of its arguments. `now` is always explicit:
a predicate that reads the system clock cannot be tested for a Sunday and a
Tuesday in the same run.

NOT in scope, deliberately:

  * Regime freshness (R2-A2). A bar window can be fresh here while the regime
    derived from an older window is stale; those are separate lifecycles.
  * Signal provenance and the OrderExecutor backstop (R2-A3).
  * Whether the current in-progress crypto bar should be used at all -- it is
    a partial bar whose close is still moving. That is a real defect, but it
    is a completeness question, not a freshness one, and R6 owns it. This
    module must not treat a partial current-day bar as stale.
  * Persistent-stale escalation and alerting (R2-A4, with
    max_bars_without_data).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd

from core.trading_calendar import (
    NYSE_TZ,
    REGULAR_CLOSE_ET,
    NaiveTimestampError,
    latest_completed_nyse_session,
    previous_nyse_session,
)


__all__ = [
    "StaleMarketDataError",
    "FUTURE_SKEW_TOLERANCE",
    "EQUITY_PUBLICATION_GRACE",
    "EQUITY_BAR_MAX_AGE_DAYS",
    "CRYPTO_BAR_MAX_AGE_HOURS",
    "latest_bar_timestamp",
    "assert_bars_fresh",
]


class StaleMarketDataError(RuntimeError):
    """
    The market-data timestamp required for a trading decision is missing,
    invalid, or too old or too far ahead to trust.

    Raised only on the decision path. Historical retrieval is unaffected.

    Deliberately distinct from `StaleRegimeError` (R2-A2): a bar window and
    the regime inferred from one have different lifecycles, and collapsing
    them into one generic "stale" would make the diagnosis ambiguous exactly
    when it matters. Subclasses RuntimeError so it is catchable without
    swallowing unrelated ValueErrors.
    """


#: How far ahead of `now` a venue timestamp may sit before it is refused.
#: Small clock differences between the venue and this host are ordinary; a bar
#: minutes ahead is skew, a bar hours or days ahead is a bug or a bad feed.
FUTURE_SKEW_TOLERANCE = timedelta(minutes=5)

#: How long after the expected session's close the PREVIOUS session's bar may
#: still be accepted while the new daily bar is being published.
#:
#: The grace has to be time-bounded, not merely session-bounded. Just after
#: Tuesday's close, Friday's bar may legitimately still be the newest one that
#: exists. By Wednesday midday it must not be: Tuesday's bar has had ~20 hours
#: to appear, so continuing to accept Friday's would be exactly the
#: indefinite-grace failure this cap exists to prevent.
EQUITY_PUBLICATION_GRACE = timedelta(hours=2)

#: Secondary calendar-age cap for equity daily bars. The session rule is the
#: primary gate; this bounds it so the publication grace cannot become
#: indefinite if the calendar itself is ever wrong (an unmodelled ad-hoc
#: closure would make previous_nyse_session walk further back than reality).
#:
#: Measured over 2020-2035: the expected session's bar reaches at most 4
#: calendar days old, and a grace-permitted previous-session bar at most 5
#: (Monday before the close after a Thanksgiving or Christmas week). 7 leaves
#: two days of margin so a legitimate grace bar is never falsely refused,
#: while still being three orders of magnitude tighter than the 923-day
#: window this work exists to prevent.
EQUITY_BAR_MAX_AGE_DAYS = 7

#: Age bound for crypto daily bars. Crypto trades 24/7 and Alpaca labels each
#: UTC day at midnight UTC, so the newest bar is normally between 0 and 24
#: hours old. 26 allows for publication lag without admitting a bar from a
#: UTC day before last.
CRYPTO_BAR_MAX_AGE_HOURS = 26


def _require_aware_utc(now: datetime, what: str) -> pd.Timestamp:
    """Normalise an explicit `now` to a tz-aware UTC Timestamp, or refuse."""
    if not isinstance(now, datetime):
        raise TypeError(f"{what} must be a datetime, got {type(now).__name__}")
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise NaiveTimestampError(
            f"{what} must be timezone-aware. Guessing a zone would make the "
            f"freshness verdict depend on where this process runs."
        )
    return pd.Timestamp(now).tz_convert("UTC")


def latest_bar_timestamp(
    bars: object,
    *,
    symbol: str,
    timeframe: str,
) -> pd.Timestamp:
    """
    Return the newest authoritative venue timestamp in *bars*.

    This is `bars.index[-1]` after MarketData's existing parsing and
    validation, which establishes a sorted, tz-aware UTC DatetimeIndex. It is
    the ONLY acceptable market-data clock. Local fetch time, WebSocket
    callback arrival time, `self._last_bar_time`, `snapshot_time`, file mtimes
    and the model's training date all move independently of the data and would
    report fresh while the data was old -- which is precisely how the
    2024-in-2026 window went unnoticed.

    Args:
        bars:      DataFrame from MarketData.
        symbol:    Ticker, for the error message.
        timeframe: Timeframe string, for the error message.

    Returns:
        Newest bar timestamp, tz-aware UTC.

    Raises:
        StaleMarketDataError: *bars* is not a DataFrame, is empty, lacks a
            DatetimeIndex, has an empty index, or its newest timestamp is NaT
            or timezone-naive. Every one of these fails closed; none is
            repaired by substituting the current time.
    """
    if not isinstance(bars, pd.DataFrame):
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: expected a DataFrame of bars, got "
            f"{type(bars).__name__} — refusing to trade on it."
        )
    if bars.empty:
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: no bars returned — refusing to base a "
            f"decision on an empty window."
        )
    index = bars.index
    if not isinstance(index, pd.DatetimeIndex):
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: bar index is {type(index).__name__}, not a "
            f"DatetimeIndex, so the data has no verifiable timestamp."
        )
    if len(index) == 0:
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: bar index is empty."
        )

    latest = index[-1]
    if pd.isna(latest):
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: newest bar timestamp is NaT."
        )
    if latest.tzinfo is None:
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: newest bar timestamp {latest} is "
            f"timezone-naive. It is not localised to a guessed zone — a naive "
            f"venue timestamp means something upstream lost its timezone."
        )
    return latest.tz_convert("UTC")


def _assert_not_future(
    latest: pd.Timestamp,
    now_utc: pd.Timestamp,
    *,
    symbol: str,
    timeframe: str,
    future_skew: timedelta,
) -> None:
    """Refuse a bar dated materially ahead of *now*."""
    if latest > now_utc + future_skew:
        ahead = latest - now_utc
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: newest bar {latest.isoformat()} is "
            f"{ahead} ahead of now {now_utc.isoformat()}, beyond the "
            f"{future_skew} clock-skew tolerance — refusing."
        )


def _assert_equity_daily_fresh(
    latest: pd.Timestamp,
    now: datetime,
    now_utc: pd.Timestamp,
    *,
    symbol: str,
    timeframe: str,
    max_age_days: int,
    publication_grace: timedelta,
) -> None:
    """
    Session-aware equity daily freshness.

    Accepts the latest completed NYSE session. Accepts the session immediately
    before it only while the expected session's bar could still plausibly be
    unpublished -- within *publication_grace* of that session's close. Both
    bounds matter: one session of slack, for at most a couple of hours. A
    grace that were only session-bounded would still accept Friday's bar on
    Wednesday, because Friday remains "the previous session" indefinitely.

    Additionally bounded by *max_age_days* in case the calendar itself is
    wrong.
    """
    latest_bar_date: date = latest.tz_convert(NYSE_TZ).date()
    expected: date = latest_completed_nyse_session(now)
    grace: date = previous_nyse_session(expected)
    now_et = pd.Timestamp(now).tz_convert(NYSE_TZ)
    now_et_date: date = now_et.date()

    if latest_bar_date > expected:
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: newest bar dated {latest_bar_date} is "
            f"later than the latest completed NYSE session {expected} — it is "
            f"an in-progress or future session, not a completed one. "
            f"now={now.isoformat()}"
        )

    if latest_bar_date != expected:
        expected_close = pd.Timestamp(
            datetime.combine(expected, REGULAR_CLOSE_ET), tz=NYSE_TZ
        )
        within_grace = (
            latest_bar_date == grace
            and (now_et - expected_close) <= publication_grace
        )
        if not within_grace:
            since_close = now_et - expected_close
            raise StaleMarketDataError(
                f"STALE MARKET DATA — {symbol} {timeframe}: newest bar dated "
                f"{latest_bar_date}, but the latest completed NYSE session is "
                f"{expected}. The previous session {grace} is accepted only "
                f"within {publication_grace} of the {expected} close; it is "
                f"now {since_close} past that close. now={now.isoformat()}. "
                f"Refusing to base a new exposure decision on it."
            )

    age_days = (now_et_date - latest_bar_date).days
    if age_days > max_age_days:
        raise StaleMarketDataError(
            f"STALE MARKET DATA — {symbol} {timeframe}: newest bar dated "
            f"{latest_bar_date} is {age_days} calendar days old, over the "
            f"{max_age_days}-day cap, even though the NYSE session rule "
            f"admitted it (expected={expected}, grace={grace}). The trading "
            f"calendar is probably wrong. now={now.isoformat()}"
        )


def _assert_crypto_daily_fresh(
    latest: pd.Timestamp,
    now: datetime,
    now_utc: pd.Timestamp,
    *,
    symbol: str,
    timeframe: str,
    max_age: timedelta,
) -> None:
    """
    Duration-based crypto daily freshness, in UTC.

    No session calendar: crypto trades continuously, so the NYSE calendar is
    meaningless here and applying it would refuse every weekend.

    Alpaca labels each crypto daily bar at midnight UTC and returns the
    CURRENT in-progress UTC day, measured in Step 27 (the 2026-09-07T00:00Z
    bar came back at 03:11 UTC). Such a bar is only hours old and must be
    accepted: it is a *partial* bar, which is a completeness problem owned by
    R6, not a staleness problem.
    """
    age = now_utc - latest
    if age > max_age:
        raise StaleMarketDataError(
            f"STALE MARKET DATA — {symbol} {timeframe}: newest bar "
            f"{latest.isoformat()} is {age} old, over the {max_age} tolerance. "
            f"now={now_utc.isoformat()}. Refusing to base a new exposure "
            f"decision on it."
        )


def assert_bars_fresh(
    bars: object,
    *,
    symbol: str,
    timeframe: str,
    now: datetime,
    is_crypto: bool,
    equity_max_age_days: int = EQUITY_BAR_MAX_AGE_DAYS,
    equity_publication_grace: timedelta = EQUITY_PUBLICATION_GRACE,
    crypto_max_age: timedelta = timedelta(hours=CRYPTO_BAR_MAX_AGE_HOURS),
    future_skew: timedelta = FUTURE_SKEW_TOLERANCE,
) -> pd.Timestamp:
    """
    Refuse unless *bars* is fresh enough for a new or increased exposure
    decision.

    Args:
        bars:                DataFrame from MarketData.
        symbol:              Ticker, for logs and errors.
        timeframe:           Timeframe string, e.g. "1Day".
        now:                 Timezone-aware current time. Always explicit --
                             the predicate never reads the system clock, so a
                             weekend case and a weekday case can be tested in
                             the same run.
        is_crypto:           Asset class. Callers pass
                             `MarketData._is_crypto(symbol)`, the
                             repository's own classifier, rather than
                             re-deriving it.
        equity_max_age_days: Secondary calendar-age cap for equities.
        equity_publication_grace:
                             How long after the expected session's close the
                             previous session's bar is still acceptable.
        crypto_max_age:      Age bound for crypto.
        future_skew:         Tolerated clock skew ahead of *now*.

    Returns:
        The validated newest bar timestamp, tz-aware UTC, so a caller can log
        or propagate it without re-deriving it.

    Raises:
        StaleMarketDataError: The window is unusable for a decision.
        NaiveTimestampError:  *now* is timezone-naive.
        TypeError:            *now* is not a datetime.
    """
    now_utc = _require_aware_utc(now, "now")
    latest = latest_bar_timestamp(bars, symbol=symbol, timeframe=timeframe)

    _assert_not_future(
        latest, now_utc, symbol=symbol, timeframe=timeframe,
        future_skew=future_skew,
    )

    if is_crypto:
        _assert_crypto_daily_fresh(
            latest, now, now_utc, symbol=symbol, timeframe=timeframe,
            max_age=crypto_max_age,
        )
    else:
        _assert_equity_daily_fresh(
            latest, now, now_utc, symbol=symbol, timeframe=timeframe,
            max_age_days=equity_max_age_days,
            publication_grace=equity_publication_grace,
        )
    return latest
