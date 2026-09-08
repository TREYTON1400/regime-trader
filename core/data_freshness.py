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

EXECUTION QUOTES (R2-B1) are a THIRD clock, added below, and they follow
neither rule above. A bar is a summary of a period; a quote is an instant at
which someone was willing to trade. So quote age is plain elapsed time --
`now - quote_asof` against a per-asset-class duration -- with no session
logic whatsoever. That is not an oversight but the point: A1 correctly keeps
Friday's DAILY BAR valid all weekend, and if a quote inherited that rule
Friday's PRICE would authorise a Monday order. Asset class selects only the
maximum duration, never a different kind of rule.

What the two quote bounds MEAN, however, is not the same thing, and R2-B1.1
corrects the record on this after live measurement on 2026-09-08:

  * The EQUITY bound is an EXECUTION-RECENCY bound. A consolidated or
    single-venue equity book updates continuously during regular hours, so
    a quote that has stopped advancing has genuinely stopped tracking the
    market. Age is therefore a direct proxy for price recency, and 15s is a
    real statement about how current the price is.
  * The CRYPTO bound is only a COARSE OUTAGE / GROSS-STALENESS BACKSTOP. The
    provider reports the last time the BOOK CHANGED, so on a quiet pair
    `now - quote_asof` measures QUIESCENCE, not failure. A book that nobody
    has moved for two minutes yields a two-minute-old timestamp while still
    being the current market. The crypto bound therefore says only "no
    plausible feed is this far behind"; it does NOT certify that the price
    reflects activity within the last decision bar, and the earlier claim
    that it did was false.

The consequence is a limit on what this module can prove for crypto: QUOTE
AGE ALONE CANNOT DISTINGUISH A QUIET CRYPTO BOOK FROM A DEAD FEED. Both
present as an old timestamp on a structurally perfect quote. Separating them
needs a corroborating signal that age arithmetic cannot supply -- comparing
the quote against recent trade prints, or a book-sequence/heartbeat counter
from the feed itself. No such signal exists in the repository yet, and adding
one is deliberately outside B1.1.

Also still out of scope here: spread width. A crossed or absurd quote is
refused structurally, but "is this spread too expensive to cross?" is a
policy question answered by RiskManager as a RiskDecision (R2-B2), which is
why there is no WideSpreadError in this module.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from typing import NamedTuple, Optional, Union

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
    # R2-B1 -- execution quotes
    "InvalidQuoteError",
    "StaleQuoteError",
    "EQUITY_QUOTE_MAX_AGE_SECONDS",
    "CRYPTO_QUOTE_MAX_AGE_SECONDS",
    "QuoteVerdict",
    "validate_quote_max_age_seconds",
    "quote_age_bounds_from_config",
    "assert_quote_usable",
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


class InvalidQuoteError(RuntimeError):
    """
    A provider quote cannot be trusted structurally or provenance-wise.

    Covers: no quote at all; a missing, zero, negative, NaN or infinite bid
    or ask; a CROSSED book (ask < bid); and a quote_asof that is missing,
    NaT, timezone-naive, not a timestamp, or materially in the future.

    Distinct from `StaleQuoteError` on purpose, and the distinction is
    operationally load-bearing rather than cosmetic. "The feed sent me
    something impossible" and "the feed is working but I read it too late"
    call for different responses: the first points at the data source or the
    entitlement, the second at latency or a hung stream. Collapsing them into
    one generic "bad quote" would make the diagnosis ambiguous exactly when
    an operator is trying to tell a broken feed from a slow one.

    Also distinct from `NaiveTimestampError`, which R2-B0 raises inside
    `MarketData._normalize_quote_asof`. That fires when a Quote cannot be
    truthfully BUILT; this fires when a well-formed Quote may not be USED for
    a decision. Two layers, two questions.

    Subclasses RuntimeError, like the other errors here, so it is catchable
    without swallowing unrelated ValueErrors.
    """


class StaleQuoteError(RuntimeError):
    """
    A structurally valid quote is too old to price a new exposure.

    Raised only after every structural check has passed, so its message can
    be trusted to be about age and nothing else.

    The bound is plain elapsed time, chosen by asset class. There is
    deliberately no session, calendar or publication-grace concept: a quote
    from Friday's close is not "still the newest quote that exists" on Monday
    the way Friday's daily bar genuinely is -- it is a price nobody is
    standing behind any more.
    """


#: Maximum age of an EQUITY execution quote, in seconds. An EXECUTION-RECENCY
#: bound (see the module docstring), unlike its crypto counterpart below.
#:
#: STILL PROVISIONAL, but no longer uncalibrated. Live observation on
#: 2026-09-08 (paper account, read-only, ~11:29-11:39 ET, 45 SPY samples)
#: measured the age distribution this bound was waiting on:
#:
#:     SPY   p50 0.09s   p90 0.28s   max ~0.68s   (45/45 distinct quotes)
#:
#: 15s therefore carries roughly 22x headroom over the worst observed age and
#: was UNCHANGED by R2-B1.1, which corrected only the crypto bound. Two
#: caveats keep it provisional: the window was calm midday, so the open and
#: the close (materially wider and slower) are unmeasured, and SPY was the
#: only equity sampled out of the ten in `broker.symbols`.
#:
#: The sampled feed was single-venue IEX, not a consolidated book -- the
#: account has no SIP entitlement (an explicit recent-SIP request is refused
#: outright). That does not weaken the age finding, since IEX updates
#: continuously during regular hours, but it does mean the distribution above
#: is one venue's, not the consolidated one's.
#:
#: The reasoning behind 15s rather than a round minute: during regular hours
#: the NBBO updates continuously, so a 15-second-old quote is already
#: suspect, while 15s sits comfortably inside the ~60s bar-callback cadence
#: so a healthy cycle never trips it. It is also deliberately SHORTER than
#: `broker.order_timeout_seconds` (30), which forces R2-B3's market retry to
#: re-fetch a quote rather than silently reusing one that aged out during the
#: limit-order poll.
EQUITY_QUOTE_MAX_AGE_SECONDS = 15.0

#: Coarse feed-outage / gross-staleness backstop for a CRYPTO execution
#: quote, in seconds.
#:
#: NOT an execution-recency bound, and deliberately not named as if it were.
#: It does NOT establish that the quote reflects price activity within the
#: last decision bar. See the "What the two quote bounds MEAN" section of the
#: module docstring: for crypto, `now - quote_asof` can be measuring BOOK
#: QUIESCENCE rather than feed failure, and quote age alone cannot tell those
#: two apart.
#:
#: WHY IT WAS 60 AND WHY THAT WAS WRONG. The original bound asserted that 60s
#: "matches the one-minute crypto bar cadence, so the quote is never older
#: than the bar that triggered the cycle." Live observation on 2026-09-08
#: (paper account, read-only, ~11:29-11:39 ET, 45 samples per pair) falsified
#: that premise outright. Worst LEGITIMATE observed ages:
#:
#:     BTC/USD    ~45s   (35 distinct quotes / 45 samples)
#:     ETH/USD   ~105s   ( 8 distinct quotes / 45 samples)
#:     SOL/USD   ~169s   ( 7 distinct quotes / 45 samples)
#:
#: At 60s that produced FALSE REFUSALS on healthy data: 12/45 ETH samples and
#: 16/45 SOL samples were refused as stale. One SOL book stayed BYTE-IDENTICAL
#: -- both prices and both sizes -- for ~100 consecutive seconds, and the
#: widest observed gap between two distinct SOL quotes was ~170s. Across all
#: 180 samples there was no outage, no fetch failure, no backwards timestamp,
#: no crossed book and no malformed quote. Nothing was broken; the pairs were
#: simply quiet, and a bound calibrated to bar cadence cannot tell quiet from
#: broken.
#:
#: WHY 300. It is an outage bound sized off the measured worst case, not a
#: recency claim: ~1.8x headroom over the ~169s SOL observation, which keeps
#: ordinary quiescence out of the refusal path while still refusing an age no
#: plausible working feed produces.
#:
#: 300 IS PROVISIONAL and is NOT the empirically established final value. The
#: sample behind it is SHORT -- a single ~10-minute midday window on one
#: account. Overnight and weekend crypto quiescence was NOT measured and is
#: plausibly longer, so this bound is expected to move again once a longer
#: measurement exists. 1.8x is thinner headroom than a backstop deserves.
#:
#: Still has nothing to do with CRYPTO_BAR_MAX_AGE_HOURS: 26 hours bounds a
#: daily BAR, and a 26-hour-old quote is not a price, it is history.
CRYPTO_QUOTE_MAX_AGE_SECONDS = 300.0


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


# ---------------------------------------------------------------------------
# Execution quotes (R2-B1)
#
# Pure functions of their arguments, as everywhere else in this module. In
# particular this section:
#
#   * never reads the system clock -- `now` is always explicit, because a
#     predicate that calls datetime.now() cannot be tested for "exactly at
#     the bound" and "one microsecond past it" in the same run;
#   * never retrieves a quote, and imports no Alpaca client and no
#     MarketData. It reads a quote by attribute (structural typing), so it
#     stays usable for the MarketData Quote model without depending on it
#     and without a circular import;
#   * receives `is_crypto` from its caller rather than parsing a symbol.
#     `MarketData._is_crypto` remains the repository's one classifier;
#     duplicating it here would be a second place for the answer to drift.
#
# There is deliberately NO production caller yet. R2-B2 activates this.
# ---------------------------------------------------------------------------

_MISSING = object()


class QuoteVerdict(NamedTuple):
    """
    The validated facts of a usable quote.

    Returned rather than a bare bool so R2-B2 can apply spread policy to
    values that have already been proven finite and positive, instead of
    re-deriving them from a Quote that may carry NaN in `spread_pct`.

    `mid` and `spread` are recomputed here from the validated bid/ask using
    the same canonical formula R2-B0 uses. That is not redundancy: it means
    spread policy consumes arithmetic performed on values known to be sane.
    """
    symbol: str
    bid: float
    ask: float
    mid: float
    spread: float
    quote_asof: pd.Timestamp
    age: timedelta
    max_age: timedelta
    is_crypto: bool


def validate_quote_max_age_seconds(value: object, *, key: str) -> float:
    """
    Validate a quote-age bound: a positive, finite number of seconds.

    FRACTIONAL SECONDS ARE ALLOWED, and this is a deliberate departure from
    `_validate_max_bars_without_data` (R2-A4), which requires a strict int.
    The two contracts differ because the quantities differ in kind: a count
    of consecutive failures is inherently discrete, whereas a quote-age bound
    is a duration, and a future 5.5-second threshold is a meaningful thing to
    want. The repository already reads other second-valued keys as floats
    (`duplicate_window_seconds` via `float(...)`), so real-valued seconds is
    the established convention for durations here. The contract is therefore:
    a positive finite real number, int or float, bool excluded.

    Nothing is coerced, clamped or rounded. A misconfigured safety bound
    should be refused outright rather than quietly becoming a number nobody
    chose -- a silently clamped freshness bound is a disabled freshness
    bound.

    Args:
        value: Raw config value.
        key:   Fully-qualified config key, for the message.

    Returns:
        The validated bound as a float.

    Raises:
        ValueError: not a positive finite real number.
    """
    # bool is a subclass of int, so `True` would otherwise become 1.0 second
    # -- a bound so tight it would refuse every quote ever fetched.
    if isinstance(value, bool):
        raise ValueError(
            f"{key} must be a positive number of seconds, got the boolean "
            f"{value!r}. A bool would silently become a 1-second bound."
        )
    if not isinstance(value, (int, float)):
        raise ValueError(
            f"{key} must be a positive number of seconds, got {value!r} of "
            f"type {type(value).__name__}. Strings are not parsed: a "
            f"quote-age bound that depended on string coercion could differ "
            f"between config sources."
        )
    seconds = float(value)
    if math.isnan(seconds):
        raise ValueError(
            f"{key} must be a positive number of seconds, got NaN. Every "
            f"comparison against NaN is False, so a NaN bound would accept "
            f"no quote at all while looking configured."
        )
    if math.isinf(seconds):
        raise ValueError(
            f"{key} must be finite, got {value!r}. An infinite bound would "
            f"accept a quote of any age -- a freshness check that cannot "
            f"fail."
        )
    if seconds <= 0.0:
        raise ValueError(
            f"{key} must be > 0, got {value!r}. A bound of zero or less "
            f"would refuse every quote, including one fetched microseconds "
            f"ago."
        )
    return seconds


def quote_age_bounds_from_config(config: object) -> "tuple[float, float]":
    """
    Read and validate both quote-age bounds from a full config dict.

    Pure helper with NO production caller in R2-B1. It exists now, tested
    offline, so that R2-B2 activates a bound that has already been validated
    rather than inventing the validation at the moment it starts mattering.
    Wiring it into startup in B1 would risk changing startup behaviour, and
    B1 is required to be behaviour-neutral.

    Args:
        config: Full application config dict (or its `risk` sub-dict).

    Returns:
        (equity_max_age_seconds, crypto_max_age_seconds), both validated.

    Raises:
        ValueError: either key is present but not a positive finite number.
    """
    rc = config.get("risk", config) if isinstance(config, dict) else {}
    if not isinstance(rc, dict):
        rc = {}
    equity = validate_quote_max_age_seconds(
        rc.get("equity_quote_max_age_seconds", EQUITY_QUOTE_MAX_AGE_SECONDS),
        key="risk.equity_quote_max_age_seconds",
    )
    crypto = validate_quote_max_age_seconds(
        rc.get("crypto_quote_max_age_seconds", CRYPTO_QUOTE_MAX_AGE_SECONDS),
        key="risk.crypto_quote_max_age_seconds",
    )
    return equity, crypto


def _quote_attr(quote: object, name: str) -> object:
    """Read one quote field, distinguishing 'absent' from 'present as None'."""
    return getattr(quote, name, _MISSING)


def _require_quote_price(
    raw: object, *, label: str, side: str, quote_asof: object
) -> float:
    """
    Refuse unless *raw* is a finite, strictly positive price.

    Validates the price ITSELF rather than the Quote's derived `spread_pct`.
    R2-B0 deliberately leaves `spread_pct` as NaN for a structurally broken
    quote, and a validator that inspected the derived value could be talked
    out of a refusal by arithmetic. bid and ask are the facts; everything
    else is downstream of them.

    Nothing is repaired. No abs(), no swap, no clamp, no substitution -- the
    Quote is not mutated and a bad value is reported, not corrected.
    """
    if raw is _MISSING or raw is None:
        raise InvalidQuoteError(
            f"{label}: quote has no {side}, so there is no price to trade "
            f"against. quote_asof={quote_asof!r}. It is not treated as zero: "
            f"a fabricated zero is read downstream as 'no quote provided' "
            f"and would PASS the spread check."
        )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise InvalidQuoteError(
            f"{label}: quote {side}={raw!r} of type {type(raw).__name__} is "
            f"not a number. quote_asof={quote_asof!r}"
        )
    value = float(raw)
    if math.isnan(value):
        raise InvalidQuoteError(
            f"{label}: quote {side} is NaN. Every comparison against NaN is "
            f"False, so a NaN price could slip past a naive bound check. "
            f"quote_asof={quote_asof!r}"
        )
    if math.isinf(value):
        raise InvalidQuoteError(
            f"{label}: quote {side} is {value}, not a finite price. "
            f"quote_asof={quote_asof!r}"
        )
    if value <= 0.0:
        raise InvalidQuoteError(
            f"{label}: quote {side}={value} is not strictly positive, so it "
            f"cannot be a tradeable price. quote_asof={quote_asof!r}"
        )
    return value


def _require_quote_asof(raw: object, *, label: str) -> pd.Timestamp:
    """
    Refuse unless *raw* is an aware timestamp, and return it as UTC.

    `quote_asof` is the ONLY acceptable clock for a quote. `TradeSignal.
    timestamp` is a local dedup time, `market_data_asof` is a bar clock,
    `regime_asof` is the observation behind a regime, and the local fetch
    time, the WebSocket callback time and the snapshot time all move
    independently of the price. Substituting any of them would report a
    fresh quote while the price was old, which is the whole failure this
    exists to prevent.
    """
    if raw is _MISSING or raw is None:
        raise InvalidQuoteError(
            f"{label}: quote has no quote_asof, so its age cannot be "
            f"established. UNKNOWN provenance is refused for new exposure "
            f"rather than being back-filled from the current time."
        )
    if not isinstance(raw, datetime):
        raise InvalidQuoteError(
            f"{label}: quote_asof {raw!r} is {type(raw).__name__}, not a "
            f"timestamp. It is not parsed by guesswork."
        )
    # pd.NaT IS an instance of datetime, so NaT must be caught before the
    # timezone test or it would be misreported as merely naive.
    if pd.isna(raw):
        raise InvalidQuoteError(
            f"{label}: quote_asof is NaT. A NaT compares False against every "
            f"bound, so an age check that accepted it would silently fail "
            f"OPEN."
        )
    asof = pd.Timestamp(raw)
    if asof.tzinfo is None or asof.tzinfo.utcoffset(asof) is None:
        raise InvalidQuoteError(
            f"{label}: quote_asof {asof} is timezone-naive and is not "
            f"localised to a guessed zone -- assuming the host zone would "
            f"make the age depend on where this process runs, and assuming "
            f"UTC could shift it by hours."
        )
    return asof.tz_convert("UTC")


def assert_quote_usable(
    quote: object,
    *,
    now: datetime,
    is_crypto: bool,
    symbol: Optional[str] = None,
    equity_max_age_seconds: Union[int, float] = EQUITY_QUOTE_MAX_AGE_SECONDS,
    crypto_max_age_seconds: Union[int, float] = CRYPTO_QUOTE_MAX_AGE_SECONDS,
    future_skew: timedelta = FUTURE_SKEW_TOLERANCE,
) -> QuoteVerdict:
    """
    Refuse unless *quote* may price a NEW or INCREASED exposure.

    The single deterministic answer to "is this provider quote structurally
    valid and fresh enough to act on?". It has no production caller in
    R2-B1; R2-B2 activates it.

    Checks run in a PINNED order, and the order is a safety property rather
    than a style choice. Structure is settled before provenance, and both
    are settled before age, so a malformed quote can never reach arithmetic
    that might excuse it. The crossed-book check in particular must precede
    anything spread-shaped: a crossed quote has a NEGATIVE spread, and
    `negative <= max_spread_pct` is True, so a spread-width test alone would
    wave it straight through.

      1. quote exists
      2. symbol present and non-empty
      3. bid present            7. bid > 0
      4. ask present            8. ask > 0
      5. bid finite             9. ask >= bid  (crossed refused; locked OK)
      6. ask finite
     10. quote_asof present
     11. quote_asof valid and timezone-aware
     12. quote_asof not materially future
     13. age within the asset-class bound

    Steps 1-12 raise `InvalidQuoteError`; step 13 raises `StaleQuoteError`.

    Age is plain elapsed time: `now - quote_asof`. `is_crypto` selects only
    WHICH maximum duration applies -- never a different kind of rule. There
    is no session logic, no publication grace and no 26-hour bar bound
    anywhere below, which is what makes a Friday-evening equity quote stale
    on Monday morning even though A1 still (correctly) accepts Friday's
    daily bar.

    The two bounds are the same MECHANISM but not the same CLAIM, and a
    caller acting on the verdict must not conflate them. Passing the equity
    bound means the price is recent. Passing the crypto bound means only
    that no gross staleness or feed outage was detected: a quiet crypto book
    reports the instant it last CHANGED, so an old crypto `quote_asof` on a
    structurally perfect quote is ordinary and expected. Quote age alone
    cannot separate a quiet crypto book from a dead feed, and nothing below
    attempts to -- that needs a corroborating signal this module does not
    have. See the module docstring.

    Spread WIDTH is not examined. `max_spread_pct` is never read here.

    Args:
        quote:                   Any object exposing `bid`, `ask`,
                                 `quote_asof` and (optionally) `symbol` --
                                 the R2-B0 `MarketData.Quote`, read by
                                 attribute so this module stays independent
                                 of it.
        now:                     Timezone-aware current time. Always
                                 explicit; never read from the clock here.
        is_crypto:               Supplied by the caller, which owns
                                 classification (`MarketData._is_crypto`).
        symbol:                  Optional override for diagnostics when the
                                 quote carries no symbol of its own.
        equity_max_age_seconds:  Execution-recency bound for equities.
        crypto_max_age_seconds:  Coarse outage / gross-staleness backstop
                                 for crypto. NOT a recency guarantee.
        future_skew:             Repository-wide tolerance, shared with A1
                                 and A2. Not a second skew rule.

    Returns:
        QuoteVerdict with validated facts and the measured age.

    Raises:
        InvalidQuoteError:   structural or provenance failure (steps 1-12).
        StaleQuoteError:     structurally valid but too old (step 13).
        ValueError:          the selected age bound is not a positive finite
                             number.
        NaiveTimestampError: *now* is timezone-naive.
        TypeError:           *now* is not a datetime.
    """
    now_utc = _require_aware_utc(now, "now")

    # 1. quote exists
    if quote is None:
        raise InvalidQuoteError(
            f"{symbol or '<unknown>'}: no quote available, so no price could "
            f"be established. now={now_utc.isoformat()}"
        )

    # 2. symbol present and non-empty. An unattributable quote cannot be
    #    reported against an instrument or matched to a per-symbol policy,
    #    and R2-B0 always populates this from the REQUESTED symbol, so an
    #    empty one means the quote did not come from that path.
    raw_symbol = _quote_attr(quote, "symbol")
    if raw_symbol is _MISSING or raw_symbol is None:
        raw_symbol = symbol
    label = str(raw_symbol).strip() if raw_symbol is not None else ""
    if not label:
        raise InvalidQuoteError(
            "quote carries no symbol, so it cannot be attributed to an "
            f"instrument. now={now_utc.isoformat()}"
        )

    raw_asof = _quote_attr(quote, "quote_asof")
    asof_for_message = None if raw_asof is _MISSING else raw_asof

    # 3-8. prices present, finite and strictly positive.
    bid = _require_quote_price(
        _quote_attr(quote, "bid"), label=label, side="bid",
        quote_asof=asof_for_message,
    )
    ask = _require_quote_price(
        _quote_attr(quote, "ask"), label=label, side="ask",
        quote_asof=asof_for_message,
    )

    # 9. crossed book refused; locked (ask == bid) is structurally valid.
    if ask < bid:
        raise InvalidQuoteError(
            f"{label}: CROSSED quote — ask {ask} is below bid {bid}. The "
            f"feed is internally inconsistent. Refused here, before any "
            f"spread-width policy could see the resulting negative spread "
            f"and accept it as narrow. quote_asof={asof_for_message!r}"
        )

    # 10-11. provenance present, valid and aware.
    quote_asof = _require_quote_asof(raw_asof, label=label)

    # 12. not materially ahead of now. Shared repository tolerance.
    if quote_asof > now_utc + future_skew:
        raise InvalidQuoteError(
            f"{label}: quote_asof {quote_asof.isoformat()} is "
            f"{quote_asof - now_utc} ahead of now {now_utc.isoformat()}, "
            f"beyond the {future_skew} clock-skew tolerance. The timestamp "
            f"is not clamped."
        )

    # 13. age within the asset-class bound. Elapsed time only.
    #
    # Same arithmetic, two different claims. For equities this is a recency
    # test. For crypto it is only an outage backstop: the provider timestamps
    # the last BOOK CHANGE, so a quiet pair legitimately reports an old
    # instant, and refusing on that alone would refuse healthy data (measured
    # 2026-09-08: 12/45 ETH and 16/45 SOL samples falsely refused at the
    # former 60s bound). Neither branch can distinguish quiescence from
    # failure, and neither pretends to.
    if is_crypto:
        max_seconds = validate_quote_max_age_seconds(
            crypto_max_age_seconds, key="crypto_quote_max_age_seconds")
        asset_class = "crypto"
    else:
        max_seconds = validate_quote_max_age_seconds(
            equity_max_age_seconds, key="equity_quote_max_age_seconds")
        asset_class = "equity"
    max_age = timedelta(seconds=max_seconds)

    age = now_utc - quote_asof
    # A quote inside the future-skew window yields a NEGATIVE age. That is
    # fresh by definition -- step 12 already accepted the timestamp, and
    # clamping it here would silently rewrite provenance.
    if age > max_age:
        raise StaleQuoteError(
            f"STALE QUOTE — {label} ({asset_class}): quote_asof "
            f"{quote_asof.isoformat()} is {age.total_seconds():.3f}s old at "
            f"now={now_utc.isoformat()}, over the {max_seconds:g}s bound for "
            f"{asset_class}. Age is elapsed time only: no trading session, "
            f"publication grace or daily-bar rule extends a quote's life."
        )

    # Guaranteed by steps 5-9: both prices finite and > 0, and ask >= bid.
    # So mid is finite and strictly positive, and spread is finite and
    # non-negative. Recomputed from the validated values with R2-B0's
    # canonical formula so downstream policy never touches a NaN.
    mid = (ask + bid) / 2.0
    spread = ask - bid

    return QuoteVerdict(
        symbol=label,
        bid=bid,
        ask=ask,
        mid=mid,
        spread=spread,
        quote_asof=quote_asof,
        age=age,
        max_age=max_age,
        is_crypto=bool(is_crypto),
    )
