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
from typing import NamedTuple, Optional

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
    "StaleRegimeError",
    "FUTURE_SKEW_TOLERANCE",
    "EQUITY_PUBLICATION_GRACE",
    "EQUITY_BAR_MAX_AGE_DAYS",
    "CRYPTO_BAR_MAX_AGE_HOURS",
    "latest_bar_timestamp",
    "assert_bars_fresh",
    "assert_market_data_asof_fresh",
    "EquitySessionVerdict",
    "equity_session_verdict",
    "regime_asof_from_state",
    "assert_regime_fresh",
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


class StaleRegimeError(RuntimeError):
    """
    The regime that would authorise a trading decision has missing, invalid,
    or too-old provenance.

    Distinct from `StaleMarketDataError` on purpose. A bar window and the
    regime inferred from one have separate lifecycles: market data can be
    perfectly fresh while the stored regime was computed from a window months
    old. Step 27 observed exactly that -- a live snapshot carrying
    `snapshot_time` 2026-09-06 beside a regime computed in June, which the
    crypto path then consumed after stamping it with `pd.Timestamp.now()`.
    Collapsing the two into one generic "stale" would make the diagnosis
    ambiguous precisely when it matters.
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


class EquitySessionVerdict(NamedTuple):
    """
    Outcome of judging one observation date against the NYSE session clock.

    Shared by market-data freshness (R2-A1) and regime freshness (R2-A2) so
    there is exactly ONE equity session rule. Two subtly different rules would
    eventually disagree about a Friday afternoon, and the disagreement would
    surface as an intermittent refusal nobody could reproduce.
    """
    observation_date: date
    expected_session: date
    grace_session: date
    now_et: pd.Timestamp
    since_expected_close: timedelta
    is_future_session: bool
    is_expected_session: bool
    is_within_grace: bool

    @property
    def is_fresh(self) -> bool:
        return (not self.is_future_session
                and (self.is_expected_session or self.is_within_grace))


def equity_session_verdict(
    observed: pd.Timestamp,
    now: datetime,
    *,
    publication_grace: timedelta = EQUITY_PUBLICATION_GRACE,
) -> EquitySessionVerdict:
    """
    Judge *observed* against the NYSE session clock as of *now*.

    Accepts the latest completed session. Accepts the session immediately
    before it only while the expected session's data could still plausibly be
    unpublished -- within *publication_grace* of that session's close. Both
    bounds matter: one session of slack, for at most a couple of hours. A
    grace that were only session-bounded would still accept Friday on
    Wednesday, because Friday remains "the previous session" indefinitely.

    Pure function of its arguments; *now* is always explicit.

    Args:
        observed:          Timezone-aware observation timestamp (a bar
                           timestamp, or the market observation behind a
                           regime).
        now:               Timezone-aware current time.
        publication_grace: How long past the expected session's close the
                           previous session remains acceptable.

    Returns:
        EquitySessionVerdict describing the comparison.
    """
    observation_date: date = observed.tz_convert(NYSE_TZ).date()
    expected: date = latest_completed_nyse_session(now)
    grace: date = previous_nyse_session(expected)
    now_et = pd.Timestamp(now).tz_convert(NYSE_TZ)
    expected_close = pd.Timestamp(
        datetime.combine(expected, REGULAR_CLOSE_ET), tz=NYSE_TZ
    )
    since_close = now_et - expected_close

    return EquitySessionVerdict(
        observation_date=observation_date,
        expected_session=expected,
        grace_session=grace,
        now_et=now_et,
        since_expected_close=since_close,
        is_future_session=observation_date > expected,
        is_expected_session=observation_date == expected,
        is_within_grace=(observation_date == grace
                         and since_close <= publication_grace),
    )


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
    verdict = equity_session_verdict(
        latest, now, publication_grace=publication_grace
    )
    latest_bar_date = verdict.observation_date
    expected = verdict.expected_session
    grace = verdict.grace_session
    now_et_date = verdict.now_et.date()

    if verdict.is_future_session:
        raise StaleMarketDataError(
            f"{symbol} {timeframe}: newest bar dated {latest_bar_date} is "
            f"later than the latest completed NYSE session {expected} — it is "
            f"an in-progress or future session, not a completed one. "
            f"now={now.isoformat()}"
        )

    if not verdict.is_fresh:
        raise StaleMarketDataError(
            f"STALE MARKET DATA — {symbol} {timeframe}: newest bar dated "
            f"{latest_bar_date}, but the latest completed NYSE session is "
            f"{expected}. The previous session {grace} is accepted only "
            f"within {publication_grace} of the {expected} close; it is "
            f"now {verdict.since_expected_close} past that close. "
            f"now={now.isoformat()}. "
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
    latest = latest_bar_timestamp(bars, symbol=symbol, timeframe=timeframe)
    return assert_market_data_asof_fresh(
        latest,
        now,
        symbol=symbol,
        timeframe=timeframe,
        is_crypto=is_crypto,
        equity_max_age_days=equity_max_age_days,
        equity_publication_grace=equity_publication_grace,
        crypto_max_age=crypto_max_age,
        future_skew=future_skew,
    )


def assert_market_data_asof_fresh(
    asof: Optional[pd.Timestamp],
    now: datetime,
    *,
    symbol: str,
    timeframe: str,
    is_crypto: bool,
    equity_max_age_days: int = EQUITY_BAR_MAX_AGE_DAYS,
    equity_publication_grace: timedelta = EQUITY_PUBLICATION_GRACE,
    crypto_max_age: timedelta = timedelta(hours=CRYPTO_BAR_MAX_AGE_HOURS),
    future_skew: timedelta = FUTURE_SKEW_TOLERANCE,
) -> pd.Timestamp:
    """
    Judge a single market-data observation timestamp, without a DataFrame.

    Same rule as `assert_bars_fresh` -- which now delegates here -- so there is
    exactly one market-data freshness rule regardless of whether the caller
    holds a bar window (the Orchestrator, R2-A1) or only the timestamp that
    travelled with a signal (the OrderExecutor backstop, R2-A3). A third
    subtly different rule would eventually disagree with the other two.

    Args:
        asof:      Observation timestamp, or None when provenance is unknown.
        now:       Timezone-aware current time. Always explicit.
        symbol:    Ticker, for diagnostics.
        timeframe: Timeframe string, for diagnostics.
        is_crypto: Asset class. Equity uses NYSE session semantics; crypto
                   uses a UTC age bound.

    Returns:
        The validated observation timestamp, tz-aware UTC.

    Raises:
        StaleMarketDataError: Provenance is unknown, malformed, naive, future
            or stale. None is never replaced with the current time.
        NaiveTimestampError:  *now* is timezone-naive.
    """
    now_utc = _require_aware_utc(now, "now")

    if asof is None:
        raise StaleMarketDataError(
            f"UNKNOWN MARKET-DATA PROVENANCE — {symbol} {timeframe}: no "
            f"market_data_asof travelled with this decision, so the age of "
            f"the data behind it cannot be established. now={now.isoformat()}"
        )

    latest = pd.Timestamp(asof)
    if pd.isna(latest):
        raise StaleMarketDataError(
            f"UNKNOWN MARKET-DATA PROVENANCE — {symbol} {timeframe}: "
            f"market_data_asof is NaT. now={now.isoformat()}"
        )
    if latest.tzinfo is None:
        raise StaleMarketDataError(
            f"UNKNOWN MARKET-DATA PROVENANCE — {symbol} {timeframe}: "
            f"market_data_asof {latest} is timezone-naive and is not "
            f"localised to a guessed zone. now={now.isoformat()}"
        )
    latest = latest.tz_convert("UTC")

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


# ---------------------------------------------------------------------------
# Regime freshness (R2-A2)
# ---------------------------------------------------------------------------

def regime_asof_from_state(regime: object) -> pd.Timestamp:
    """
    Extract the truthful market observation behind *regime*.

    `HMMEngine.predict_regime` sets `RegimeState.timestamp` to
    `features.index[-1]`, which is the venue bar timestamp preserved through
    feature engineering. That is the only acceptable provenance for a regime.

    Args:
        regime: A RegimeState (duck-typed: anything with `.timestamp`).

    Returns:
        The observation timestamp, tz-aware UTC.

    Raises:
        StaleRegimeError: The regime carries no usable timestamp -- missing,
            NaT, or timezone-naive. A naive value is NOT localised: a regime
            whose provenance cannot be placed on a clock cannot authorise
            exposure, and guessing a zone would invent the confidence the
            check exists to withhold.
    """
    ts = getattr(regime, "timestamp", None)
    label = getattr(regime, "label", "<unknown>")
    if ts is None:
        raise StaleRegimeError(
            f"Regime {label!r} carries no timestamp, so the market "
            f"observation behind it is unknown — refusing to authorise "
            f"exposure from it."
        )
    try:
        ts = pd.Timestamp(ts)
    except (TypeError, ValueError) as exc:
        raise StaleRegimeError(
            f"Regime {label!r} timestamp {ts!r} is not a usable timestamp: "
            f"{exc}"
        ) from None
    if pd.isna(ts):
        raise StaleRegimeError(
            f"Regime {label!r} timestamp is NaT — provenance unknown."
        )
    if ts.tzinfo is None:
        raise StaleRegimeError(
            f"Regime {label!r} timestamp {ts} is timezone-naive. It is not "
            f"localised to a guessed zone — naive provenance means something "
            f"upstream lost its timezone."
        )
    return ts.tz_convert("UTC")


def assert_regime_fresh(
    regime_asof: Optional[pd.Timestamp],
    now: datetime,
    *,
    label: str = "<unknown>",
    publication_grace: timedelta = EQUITY_PUBLICATION_GRACE,
    max_age_days: int = EQUITY_BAR_MAX_AGE_DAYS,
    future_skew: timedelta = FUTURE_SKEW_TOLERANCE,
) -> pd.Timestamp:
    """
    Refuse unless *regime_asof* is fresh enough to authorise new exposure.

    Judged by EQUITY session semantics, using the same
    `equity_session_verdict` as market-data freshness, because the regime is
    produced by the daily equity HMM. That holds even when the crypto path
    borrows the regime: a borrowed regime is judged by the market clock that
    created it, not by the clock of whatever consumes it. Applying the crypto
    26-hour rule here would refuse a perfectly valid Friday regime every
    Sunday -- the mistake this whole design exists to avoid.

    Whether crypto should borrow an equity regime at all is an architecture
    question owned by R6; this function only insists the borrowed value be
    truthfully timestamped and current.

    Args:
        regime_asof:       Observation behind the stored regime, or None when
                           provenance is unknown (a legacy snapshot).
        now:               Timezone-aware current time. Always explicit.
        label:             Regime label, for diagnostics only.
        publication_grace: Shared with R2-A1.
        max_age_days:      Secondary calendar-age backstop.
        future_skew:       Tolerated clock skew ahead of *now*.

    Returns:
        The validated `regime_asof`, tz-aware UTC.

    Raises:
        StaleRegimeError:    Provenance is unknown, naive, future, or stale.
        NaiveTimestampError: *now* is timezone-naive.
        TypeError:           *now* is not a datetime.
    """
    now_utc = _require_aware_utc(now, "now")

    if regime_asof is None:
        raise StaleRegimeError(
            f"UNKNOWN REGIME PROVENANCE — regime {label!r} has no "
            f"regime_asof, so the market observation behind it cannot be "
            f"established. now={now.isoformat()}. A regime of unknown age "
            f"may be displayed but may not authorise new exposure."
        )

    asof = pd.Timestamp(regime_asof)
    if pd.isna(asof):
        raise StaleRegimeError(
            f"UNKNOWN REGIME PROVENANCE — regime {label!r} regime_asof is "
            f"NaT. now={now.isoformat()}"
        )
    if asof.tzinfo is None:
        raise StaleRegimeError(
            f"UNKNOWN REGIME PROVENANCE — regime {label!r} regime_asof "
            f"{asof} is timezone-naive and is not localised to a guessed "
            f"zone. now={now.isoformat()}"
        )
    asof = asof.tz_convert("UTC")

    if asof > now_utc + future_skew:
        raise StaleRegimeError(
            f"UNTRUSTWORTHY REGIME PROVENANCE — regime {label!r} regime_asof "
            f"{asof.isoformat()} is {asof - now_utc} ahead of now "
            f"{now_utc.isoformat()}, beyond the {future_skew} clock-skew "
            f"tolerance."
        )

    verdict = equity_session_verdict(
        asof, now, publication_grace=publication_grace
    )
    if not verdict.is_fresh:
        raise StaleRegimeError(
            f"STALE REGIME — {label!r} was computed from market data dated "
            f"{verdict.observation_date}, but the latest completed NYSE "
            f"session is {verdict.expected_session} (the previous session "
            f"{verdict.grace_session} is accepted only within "
            f"{publication_grace} of that close; it is now "
            f"{verdict.since_expected_close} past it). "
            f"now={now.isoformat()}. Refusing to authorise new exposure from "
            f"a regime this old; it remains available for display."
        )

    age_days = (verdict.now_et.date() - verdict.observation_date).days
    if age_days > max_age_days:
        raise StaleRegimeError(
            f"STALE REGIME — {label!r} observation {verdict.observation_date} "
            f"is {age_days} calendar days old, over the {max_age_days}-day "
            f"cap, even though the session rule admitted it. The trading "
            f"calendar is probably wrong. now={now.isoformat()}"
        )
    return asof
