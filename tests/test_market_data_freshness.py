"""
tests/test_market_data_freshness.py

Market-data freshness (R2-A1) must fail closed before a stale bar window can
back a new or increased exposure decision.

Why. Before the Step 25 fix, `get_latest_bars("SPY", 2000, "1Day")` returned
2000 rows ending 2024-02-26 while Alpaca had data through 2026-09-04, and the
live inference window ended 2024-08-19. Row count, monotonicity and duplicate
checks all passed -- the repository validated that bars were well formed and
never that they were recent. Both measured incidents are pinned below as
rejections.

Equity freshness is SESSION-based, not duration-based: `now - bar < 24h`
rejects a valid Friday bar every weekend and every holiday. Crypto has no
sessions, so it uses a UTC age bound.

`now` is injected into every test. A suite that read the real clock would give
different verdicts on a Sunday and a Tuesday, which for a freshness suite is
worse than no suite.

Fabricated frames and mocks only. No AlpacaClient, no network, no order.
"""
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from core.data_freshness import (
    CRYPTO_BAR_MAX_AGE_HOURS,
    EQUITY_BAR_MAX_AGE_DAYS,
    EQUITY_PUBLICATION_GRACE,
    FUTURE_SKEW_TOLERANCE,
    StaleMarketDataError,
    assert_bars_fresh,
    latest_bar_timestamp,
)
from core.trading_calendar import NYSE_TZ, NaiveTimestampError


UTC = timezone.utc


def _et(y, m, d, hh=12, mm=0, ss=0):
    """Frozen Eastern timestamp."""
    return datetime(y, m, d, hh, mm, ss, tzinfo=NYSE_TZ)


def _bars(*timestamps, tz="UTC", rows=None):
    """
    OHLCV frame whose index holds *timestamps*.

    Only the newest entry matters to freshness, but multi-row frames are used
    where realistic so the check is exercised against a real window shape.
    """
    idx = pd.DatetimeIndex(
        [pd.Timestamp(t, tz=tz) if tz else pd.Timestamp(t) for t in timestamps]
    )
    n = len(idx)
    return pd.DataFrame(
        {"open": [1.0] * n, "high": [1.0] * n, "low": [1.0] * n,
         "close": [1.0] * n, "volume": [1.0] * n},
        index=idx,
    )


def _daily_window(last_date: str, n: int = 20, tz=NYSE_TZ):
    """A realistic n-bar daily window ending on *last_date*, midnight ET."""
    end = pd.Timestamp(f"{last_date} 00:00", tz=tz)
    idx = pd.date_range(end=end, periods=n, freq="B", tz=tz).tz_convert("UTC")
    return pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
        index=idx,
    )


def _fresh(bars, now, *, symbol="SPY", crypto=False, **kw):
    """True if accepted, False if refused with StaleMarketDataError."""
    try:
        assert_bars_fresh(bars, symbol=symbol, timeframe="1Day", now=now,
                          is_crypto=crypto, **kw)
        return True
    except StaleMarketDataError:
        return False


# ---------------------------------------------------------------------------
# EQUITY — session-based freshness
# ---------------------------------------------------------------------------

class TestEquityDailyFreshness:

    def test_1_monday_bar_accepted_tuesday_before_close(self):
        assert _fresh(_daily_window("2026-09-14"), _et(2026, 9, 15, 12))

    def test_2_friday_bar_accepted_saturday(self):
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 5, 10))

    def test_3_friday_bar_accepted_sunday(self):
        """The core requirement a duration rule gets wrong."""
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 6, 12))
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 6, 23, 59))

    def test_4_friday_bar_accepted_on_labor_day_2026_09_07(self):
        """Labor Day is a closure, so Friday remains the newest session."""
        for hh in (6, 12, 16, 23):
            assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 7, hh)), hh

    def test_5_friday_bar_accepted_tuesday_2026_09_08_before_close(self):
        """Monday was Labor Day, so Friday is still the expected session."""
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 12))
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 15, 59))

    def test_6_tuesday_bar_accepted_tuesday_after_close(self):
        assert _fresh(_daily_window("2026-09-08"), _et(2026, 9, 8, 16, 5))
        assert _fresh(_daily_window("2026-09-08"), _et(2026, 9, 8, 20, 0))

    def test_11_good_friday_semantics(self):
        """Good Friday 2026-04-03 is closed, so Thursday's bar stays valid."""
        for now in (_et(2026, 4, 3, 12), _et(2026, 4, 4, 12),
                    _et(2026, 4, 5, 20), _et(2026, 4, 6, 12)):
            assert _fresh(_daily_window("2026-04-02"), now), now

    def test_11b_stale_across_good_friday_still_refused(self):
        """The holiday widens the window; it does not disable the rule."""
        assert not _fresh(_daily_window("2026-03-20"), _et(2026, 4, 6, 12))

    def test_12_year_boundary(self):
        # New Year's Day 2026-01-01 is a Thursday closure.
        assert _fresh(_daily_window("2025-12-31"), _et(2026, 1, 1, 12))
        assert _fresh(_daily_window("2025-12-31"), _et(2026, 1, 2, 12))
        assert _fresh(_daily_window("2026-01-02"), _et(2026, 1, 2, 16, 30))
        assert not _fresh(_daily_window("2025-12-24"), _et(2026, 1, 2, 12))

    def test_12b_saturday_new_year_boundary(self):
        """2021-12-31 traded even though 2022-01-01 was a Saturday."""
        assert _fresh(_daily_window("2021-12-31"), _et(2022, 1, 1, 12))
        assert _fresh(_daily_window("2021-12-31"), _et(2022, 1, 3, 9))

    def test_thanksgiving_week(self):
        # Thu 2026-11-26 closed; Fri 27 is a (half) session.
        assert _fresh(_daily_window("2026-11-25"), _et(2026, 11, 27, 11))
        assert _fresh(_daily_window("2026-11-27"), _et(2026, 11, 30, 9))
        assert not _fresh(_daily_window("2026-11-25"), _et(2026, 11, 30, 12))

    def test_multi_day_closure(self):
        # Fri 2026-07-03 observed Independence + weekend.
        assert _fresh(_daily_window("2026-07-02"), _et(2026, 7, 3, 12))
        assert _fresh(_daily_window("2026-07-02"), _et(2026, 7, 6, 9))


class TestEquityGraceAndSecondaryCap:

    def test_7_previous_session_accepted_during_explicit_grace(self):
        """
        Just after Tuesday's close, Friday's bar may still be the newest one
        published (Monday was Labor Day).
        """
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 16, 5))
        assert _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 17, 55))

    def test_8_previous_session_rejected_once_the_grace_expires(self):
        assert not _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 18, 5))
        assert not _fresh(_daily_window("2026-09-04"), _et(2026, 9, 8, 20, 0))

    def test_8b_previous_session_rejected_the_next_day(self):
        """
        Wednesday: Tuesday's bar has had ~20 hours to publish, so Friday's is
        no longer acceptable. A session-only grace would still allow it,
        because Friday stays "the previous session" forever.
        """
        assert not _fresh(_daily_window("2026-09-04"), _et(2026, 9, 9, 12))
        assert _fresh(_daily_window("2026-09-08"), _et(2026, 9, 9, 12))

    def test_grace_is_two_hours_and_named(self):
        assert EQUITY_PUBLICATION_GRACE == timedelta(hours=2)

    def test_grace_does_not_extend_two_sessions_back(self):
        """Exactly one session of slack, never two."""
        assert not _fresh(_daily_window("2026-09-03"), _et(2026, 9, 8, 16, 5))

    def test_secondary_cap_is_configurable_and_bounds_the_calendar(self):
        """
        With the cap set to 0 the session rule still admits the bar but the cap
        refuses it, proving the cap is a real second gate rather than dead
        configuration.
        """
        bars = _daily_window("2026-09-04")
        assert _fresh(bars, _et(2026, 9, 8, 12))
        assert not _fresh(bars, _et(2026, 9, 8, 12), equity_max_age_days=0)

    def test_default_cap_never_binds_in_normal_operation(self):
        """
        Measured over 2020-2035, the oldest bar the session rule accepts is 4
        calendar days. The default cap of 7 leaves margin so a legitimate
        grace bar is never falsely refused.
        """
        assert EQUITY_BAR_MAX_AGE_DAYS == 7
        for now, last in ((_et(2026, 9, 8, 12), "2026-09-04"),
                          (_et(2026, 11, 30, 9), "2026-11-27"),
                          (_et(2026, 7, 6, 9), "2026-07-02")):
            assert _fresh(_daily_window(last), now), (now, last)


class TestMeasuredIncidents:
    """The two windows actually observed against the live venue."""

    def test_9_training_window_incident_2024_02_26(self):
        bars = _daily_window("2024-02-26", n=2000)
        assert len(bars) == 2000, "row count is exact — the old checks passed"
        assert bars.index.is_monotonic_increasing
        assert not bars.index.duplicated().any()
        assert not _fresh(bars, _et(2026, 9, 7, 12)), (
            "the 923-day-stale training window was accepted"
        )

    def test_10_live_inference_incident_2024_08_19(self):
        bars = _daily_window("2024-08-19", n=1500)
        assert len(bars) == 1500
        assert not _fresh(bars, _et(2026, 9, 7, 12)), (
            "the 749-day-stale inference window was accepted"
        )

    def test_incident_error_message_is_diagnosable(self):
        with pytest.raises(StaleMarketDataError) as exc:
            assert_bars_fresh(_daily_window("2024-02-26"), symbol="SPY",
                              timeframe="1Day", now=_et(2026, 9, 7, 12),
                              is_crypto=False)
        msg = str(exc.value)
        assert "SPY" in msg and "1Day" in msg
        assert "2024-02-26" in msg
        assert "2026-09-04" in msg, "must name the expected session"
        assert "2026-09-07" in msg, "must name now"
        assert "STALE MARKET DATA" in msg


class TestDaylightSavingAwareNow:

    def test_13_utc_now_converts_to_eastern(self):
        """20:30 UTC is 16:30 EDT — after the close, so Tuesday completed."""
        assert _fresh(_daily_window("2026-09-15"),
                      datetime(2026, 9, 15, 20, 30, tzinfo=UTC))

    def test_13b_utc_now_before_eastern_close(self):
        # 19:30 UTC = 15:30 EDT, still open -> Tuesday's bar is not complete.
        assert not _fresh(_daily_window("2026-09-15"),
                          datetime(2026, 9, 15, 19, 30, tzinfo=UTC))
        assert _fresh(_daily_window("2026-09-14"),
                      datetime(2026, 9, 15, 19, 30, tzinfo=UTC))

    def test_13c_close_in_utc_shifts_with_dst(self):
        """16:00 ET is 20:00 UTC under EDT and 21:00 UTC under EST."""
        assert _fresh(_daily_window("2026-10-30"),
                      datetime(2026, 10, 30, 20, 0, tzinfo=UTC))       # EDT
        assert not _fresh(_daily_window("2026-11-03"),
                          datetime(2026, 11, 3, 20, 0, tzinfo=UTC))    # EST 15:00
        assert _fresh(_daily_window("2026-11-03"),
                      datetime(2026, 11, 3, 21, 0, tzinfo=UTC))        # EST 16:00

    def test_13d_non_utc_non_et_now(self):
        tokyo = ZoneInfo("Asia/Tokyo")
        # 2026-09-16 05:30 JST = 2026-09-15 16:30 EDT.
        assert _fresh(_daily_window("2026-09-15"),
                      datetime(2026, 9, 16, 5, 30, tzinfo=tokyo))


# ---------------------------------------------------------------------------
# CRYPTO — duration-based freshness
# ---------------------------------------------------------------------------

class TestCryptoDailyFreshness:

    def test_14_current_utc_day_bar_accepted(self):
        """
        Measured in Step 27: the 2026-09-07T00:00Z bar came back at 03:11 UTC.
        That is the current in-progress day and must be accepted -- its
        incompleteness is an R6 concern, not staleness.
        """
        bars = _bars("2026-09-05 00:00", "2026-09-06 00:00", "2026-09-07 00:00")
        assert _fresh(bars, datetime(2026, 9, 7, 3, 11, tzinfo=UTC),
                      symbol="BTC/USD", crypto=True)

    def test_14b_partial_current_day_bar_is_not_treated_as_stale(self):
        bars = _bars("2026-09-07 00:00")
        for hh in (0, 1, 12, 23):
            assert _fresh(bars, datetime(2026, 9, 7, hh, 30, tzinfo=UTC),
                          symbol="ETH/USD", crypto=True), hh

    def test_15_about_24h_old_accepted_within_tolerance(self):
        bars = _bars("2026-09-06 00:00")
        assert _fresh(bars, datetime(2026, 9, 7, 0, 30, tzinfo=UTC),
                      symbol="BTC/USD", crypto=True)      # 24.5h
        assert _fresh(bars, datetime(2026, 9, 7, 1, 55, tzinfo=UTC),
                      symbol="BTC/USD", crypto=True)      # 25.9h

    def test_16_beyond_tolerance_rejected(self):
        bars = _bars("2026-09-06 00:00")
        assert not _fresh(bars, datetime(2026, 9, 7, 6, 0, tzinfo=UTC),
                          symbol="BTC/USD", crypto=True)  # 30h
        assert not _fresh(bars, datetime(2026, 9, 7, 2, 5, tzinfo=UTC),
                          symbol="BTC/USD", crypto=True)  # 26h05m

    def test_17_multi_day_old_rejected(self):
        bars = _bars("2026-09-01 00:00")
        assert not _fresh(bars, datetime(2026, 9, 7, 3, 0, tzinfo=UTC),
                          symbol="SOL/USD", crypto=True)

    def test_tolerance_is_26_hours_and_named(self):
        assert CRYPTO_BAR_MAX_AGE_HOURS == 26

    def test_tolerance_is_configurable(self):
        bars = _bars("2026-09-06 00:00")
        now = datetime(2026, 9, 7, 6, 0, tzinfo=UTC)      # 30h
        assert not _fresh(bars, now, symbol="BTC/USD", crypto=True)
        assert _fresh(bars, now, symbol="BTC/USD", crypto=True,
                      crypto_max_age=timedelta(hours=36))

    def test_crypto_does_not_use_the_nyse_calendar(self):
        """
        A weekend crypto bar is fresh. Applying the equity session rule would
        refuse every Saturday and Sunday.
        """
        bars = _bars("2026-09-06 00:00")                  # Sunday
        assert _fresh(bars, datetime(2026, 9, 6, 12, tzinfo=UTC),
                      symbol="BTC/USD", crypto=True)
        # The same frame judged as equity is refused — different clocks.
        assert not _fresh(bars, datetime(2026, 9, 6, 12, tzinfo=UTC),
                          symbol="SPY", crypto=False)

    def test_crypto_message_is_diagnosable(self):
        with pytest.raises(StaleMarketDataError) as exc:
            assert_bars_fresh(_bars("2026-09-01 00:00"), symbol="BTC/USD",
                              timeframe="1Day",
                              now=datetime(2026, 9, 7, 3, tzinfo=UTC),
                              is_crypto=True)
        msg = str(exc.value)
        assert "BTC/USD" in msg and "1Day" in msg
        assert "2026-09-01" in msg and "2026-09-07" in msg
        assert "STALE MARKET DATA" in msg


# ---------------------------------------------------------------------------
# INVALID / MALFORMED — all fail closed
# ---------------------------------------------------------------------------

class TestTimestampValidation:

    NOW = _et(2026, 9, 8, 12)

    def test_18_empty_frame_rejected(self):
        with pytest.raises(StaleMarketDataError, match="no bars"):
            assert_bars_fresh(pd.DataFrame(), symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_19_non_datetime_index_rejected(self):
        bad = pd.DataFrame({"close": [1.0, 2.0]}, index=[0, 1])
        with pytest.raises(StaleMarketDataError, match="not a"):
            assert_bars_fresh(bad, symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_19b_string_index_rejected(self):
        bad = pd.DataFrame({"close": [1.0]}, index=["2026-09-04"])
        with pytest.raises(StaleMarketDataError):
            assert_bars_fresh(bad, symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_19c_non_dataframe_rejected(self):
        for bad in ([], {}, None, "bars", 42):
            with pytest.raises(StaleMarketDataError):
                assert_bars_fresh(bad, symbol="SPY", timeframe="1Day",
                                  now=self.NOW, is_crypto=False)

    def test_20_naive_timestamp_rejected_not_localised(self):
        """
        Silently assuming UTC or local would shift the verdict by hours and
        make it depend on where the process runs.
        """
        naive = _bars("2026-09-04 04:00", tz=None)
        assert naive.index[-1].tzinfo is None
        with pytest.raises(StaleMarketDataError, match="naive"):
            assert_bars_fresh(naive, symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_20b_naive_rejected_even_when_the_date_would_be_fresh(self):
        """The refusal is about provenance, not about the value."""
        naive = pd.DataFrame(
            {"close": [1.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-09-04 04:00")]),
        )
        with pytest.raises(StaleMarketDataError):
            assert_bars_fresh(naive, symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_21_nat_rejected(self):
        bad = pd.DataFrame(
            {"close": [1.0, 2.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-09-03", tz="UTC"), pd.NaT]),
        )
        with pytest.raises(StaleMarketDataError, match="NaT"):
            assert_bars_fresh(bad, symbol="SPY", timeframe="1Day",
                              now=self.NOW, is_crypto=False)

    def test_22_materially_future_timestamp_rejected(self):
        for ahead in ("2026-09-09 04:00", "2026-10-08 04:00", "2027-09-08 04:00"):
            with pytest.raises(StaleMarketDataError):
                assert_bars_fresh(_bars(ahead), symbol="SPY", timeframe="1Day",
                                  now=self.NOW, is_crypto=False)

    def test_22b_future_crypto_bar_rejected(self):
        with pytest.raises(StaleMarketDataError, match="ahead of now"):
            assert_bars_fresh(_bars("2026-09-09 00:00"), symbol="BTC/USD",
                              timeframe="1Day",
                              now=datetime(2026, 9, 8, 12, tzinfo=UTC),
                              is_crypto=True)

    def test_23_small_permitted_future_skew(self):
        """Minutes ahead is clock skew; beyond the bound is a fault."""
        assert FUTURE_SKEW_TOLERANCE == timedelta(minutes=5)
        now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
        assert _fresh(_bars("2026-09-07 12:04"), now,
                      symbol="BTC/USD", crypto=True)          # +4m accepted
        assert not _fresh(_bars("2026-09-07 12:06"), now,
                          symbol="BTC/USD", crypto=True)      # +6m refused

    def test_23b_skew_bound_is_configurable(self):
        now = datetime(2026, 9, 7, 12, 0, tzinfo=UTC)
        bars = _bars("2026-09-07 12:20")
        assert not _fresh(bars, now, symbol="BTC/USD", crypto=True)
        assert _fresh(bars, now, symbol="BTC/USD", crypto=True,
                      future_skew=timedelta(minutes=30))

    def test_naive_now_refused(self):
        with pytest.raises(NaiveTimestampError):
            assert_bars_fresh(_daily_window("2026-09-04"), symbol="SPY",
                              timeframe="1Day", now=datetime(2026, 9, 8, 12),
                              is_crypto=False)

    def test_non_datetime_now_refused(self):
        for bad in (date(2026, 9, 8), "2026-09-08", 1788756791.0, None):
            with pytest.raises((TypeError, NaiveTimestampError)):
                assert_bars_fresh(_daily_window("2026-09-04"), symbol="SPY",
                                  timeframe="1Day", now=bad, is_crypto=False)

    def test_latest_bar_timestamp_returns_utc_aware(self):
        ts = latest_bar_timestamp(_daily_window("2026-09-04"),
                                  symbol="SPY", timeframe="1Day")
        assert ts.tzinfo is not None
        assert str(ts.tz) == "UTC"

    def test_error_is_a_dedicated_type(self):
        assert issubclass(StaleMarketDataError, RuntimeError)
        assert StaleMarketDataError is not RuntimeError

    def test_regime_error_is_a_separate_type(self):
        """
        R2-A2 added StaleRegimeError alongside this one. They must stay
        distinct: a bar window and the regime inferred from one have separate
        lifecycles, so collapsing them would make the diagnosis ambiguous.
        """
        import core.data_freshness as mod
        assert hasattr(mod, "StaleRegimeError")
        assert mod.StaleRegimeError is not StaleMarketDataError
        assert not issubclass(mod.StaleRegimeError, StaleMarketDataError)
        assert not issubclass(StaleMarketDataError, mod.StaleRegimeError)


# ---------------------------------------------------------------------------
# INTEGRATION — Orchestrator enforcement
# ---------------------------------------------------------------------------

def _orchestrator(bars, *, dry_run=False, crypto_bars=None):
    """
    Bare Orchestrator with only the attributes the traced paths touch.
    `object.__new__` avoids __init__, so no config, client or network.
    """
    from core.orchestrator import Orchestrator
    from core.data_freshness import EQUITY_BAR_MAX_AGE_DAYS, CRYPTO_BAR_MAX_AGE_HOURS

    orc = object.__new__(Orchestrator)
    orc._dry_run = dry_run
    orc._primary = "SPY"
    orc._bar_timeframe = "1Day"
    orc._symbols = ["SPY"]
    orc._crypto_symbols = ["BTC/USD"]
    orc._crypto_allocation_scale = 0.5
    orc._equity_bar_max_age_days = EQUITY_BAR_MAX_AGE_DAYS
    orc._crypto_bar_max_age = timedelta(hours=CRYPTO_BAR_MAX_AGE_HOURS)
    orc._missed_bars = 0
    # R2-A4 feed-health state. Production __init__ always sets these; these
    # harnesses build the Orchestrator with object.__new__, so without them
    # the recovery path raises AttributeError, _on_bar swallows it, and the
    # cycle aborts before the behaviour under test.
    orc._max_missed_bars = 3
    orc._stale_since = None
    orc._feed_degraded = False
    orc._last_bar_time = None
    orc._current_regime_label = ""
    orc._current_regime_confidence = 0.0
    orc._current_regime_asof = None
    orc._regime_distribution = {}
    orc._trades_this_session = 0
    orc._hmm_lock = MagicMock()
    orc._hmm_lock.__enter__ = MagicMock(return_value=None)
    orc._hmm_lock.__exit__ = MagicMock(return_value=False)
    orc._trade_logger = MagicMock()
    orc.config = {"strategy": {"rebalance_threshold": 0.03}}

    orc.market_data = MagicMock()
    orc.market_data.get_latest_bars.return_value = (
        crypto_bars if crypto_bars is not None else bars
    )
    orc.feature_engineer = MagicMock()
    orc.hmm = MagicMock()
    orc.strategy = MagicMock()
    # Real values, not bare MagicMocks: the rebalance branch iterates
    # symbol_weights, so a MagicMock there raises and is swallowed by
    # _on_bar's except Exception, which would make the "zero executor calls"
    # assertion pass for the wrong reason.
    orc.strategy.compute_allocation.return_value = MagicMock(
        symbol_weights={"SPY": 0.9}, total_allocation=0.9, leverage=1.0
    )
    orc.strategy.should_rebalance.return_value = True
    orc.strategy.build_signal.return_value = MagicMock(
        symbol="SPY", direction=MagicMock(), confidence=0.8, entry_price=100.0,
        stop_loss=95.0, take_profit=None, position_size_pct=0.9, leverage=1.0,
        regime_id=0, regime_name="NEUTRAL", regime_probability=0.8,
        timestamp=pd.Timestamp("2026-09-04", tz="UTC"), reasoning="",
        strategy_name="s",
    )
    orc.tracker = MagicMock()
    orc.tracker.get_all_positions.return_value = []
    orc.tracker.get_weights.return_value = {}
    orc.tracker.get_portfolio_value.return_value = 100_000.0
    orc.risk_manager = MagicMock()
    orc.circuit_breaker = MagicMock()
    orc.circuit_breaker.is_halted.return_value = False
    orc.order_executor = MagicMock()
    orc.alert_manager = MagicMock()
    return orc


STALE_BARS = _daily_window("2024-02-26", n=1500)
FRESH_BARS = _daily_window("2026-09-04", n=1500)
FROZEN_NOW = datetime(2026, 9, 7, 16, 0, tzinfo=UTC)     # Labor Day, 12:00 ET


class _FrozenNow:
    """Patch only the clock the orchestrator reads for freshness."""

    def __init__(self, now):
        self.now = now

    def __enter__(self):
        self._p = patch("core.orchestrator.datetime")
        m = self._p.__enter__()
        m.now.return_value = self.now
        m.side_effect = lambda *a, **kw: datetime(*a, **kw)
        return m

    def __exit__(self, *a):
        self._p.__exit__(*a)


class TestEquityEnforcement:

    def test_24_stale_bars_do_not_reach_feature_engineer(self):
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert not orc.feature_engineer.compute_features.called

    def test_25_stale_bars_do_not_reach_hmm_inference(self):
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert not orc.hmm.predict_regime.called

    def test_26_stale_bars_do_not_update_the_current_regime(self):
        orc = _orchestrator(STALE_BARS)
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_confidence = 0.7
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_label == "NEUTRAL", "regime was overwritten"
        assert orc._current_regime_confidence == 0.7
        assert orc._regime_distribution == {}

    def test_27_stale_bars_generate_no_signals(self):
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert not orc.strategy.compute_allocation.called
        assert not orc.risk_manager.validate_signal.called

    def test_28_stale_bars_cause_zero_executor_calls(self):
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc.order_executor.method_calls == [], orc.order_executor.method_calls

    def test_28b_the_executor_is_reachable_when_data_is_fresh(self):
        """
        Positive control for test 28. Without this, "zero executor calls"
        could pass because the mock chain never reaches the executor at all,
        making the assertion vacuous rather than a guarantee.
        """
        orc = _orchestrator(FRESH_BARS)
        orc.hmm.predict_regime.return_value = MagicMock(
            label="STRONG_BULL", probability=0.8, is_confirmed=True,
            timestamp=pd.Timestamp("2026-09-04", tz="UTC"),
        )
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc.strategy.compute_allocation.called
        assert orc.strategy.should_rebalance.called, (
            "the fresh path did not reach the rebalance decision, so test 28 "
            "cannot distinguish a refusal from a broken harness"
        )

    def test_31_fresh_bars_still_proceed_downstream(self):
        """Positive control: the gate must not refuse everything."""
        orc = _orchestrator(FRESH_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc.feature_engineer.compute_features.called, (
            "fresh bars were refused — the gate is over-strict"
        )
        assert orc.hmm.predict_regime.called

    def test_fresh_bars_update_the_regime(self):
        orc = _orchestrator(FRESH_BARS)
        orc.hmm.predict_regime.return_value = MagicMock(
            label="STRONG_BULL", probability=0.8, is_confirmed=True,
            timestamp=pd.Timestamp("2026-09-04", tz="UTC"),
        )
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert orc._current_regime_label == "STRONG_BULL"

    def test_non_primary_symbol_still_short_circuits_first(self):
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("QQQ", pd.Series({"close": 1.0}))
        assert not orc.market_data.get_latest_bars.called

    def test_malformed_bars_also_refuse(self):
        orc = _orchestrator(pd.DataFrame())
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))
        assert not orc.feature_engineer.compute_features.called
        assert orc.order_executor.method_calls == []

    def test_refusal_does_not_raise_out_of_the_callback(self):
        """A data problem must not kill the WebSocket thread."""
        orc = _orchestrator(STALE_BARS)
        with _FrozenNow(FROZEN_NOW):
            orc._on_bar("SPY", pd.Series({"close": 1.0}))   # no exception


class TestCryptoEnforcement:

    @staticmethod
    def _crypto_orc(crypto_bars):
        orc = _orchestrator(FRESH_BARS, crypto_bars=crypto_bars)
        orc._current_regime_label = "NEUTRAL"
        orc._current_regime_confidence = 0.8
        # R2-A2 gates the crypto path on regime provenance as well. These
        # tests are about MARKET-DATA freshness, so the borrowed regime is
        # given a fresh, truthful asof; otherwise the A2 gate would refuse
        # first and these tests would stop measuring A1.
        orc._current_regime_asof = pd.Timestamp("2026-09-04 04:00", tz="UTC")
        orc.tracker.get_weights.return_value = {}
        orc.strategy.compute_allocation.return_value = MagicMock(
            symbol_weights={"SPY": 0.8}
        )
        orc.risk_manager.validate_signal.return_value = MagicMock(
            approved=True, reason=MagicMock(value="approved")
        )
        return orc

    def test_29_stale_crypto_bars_create_no_signal(self):
        orc = self._crypto_orc(_bars("2026-09-01 00:00"))
        with _FrozenNow(datetime(2026, 9, 7, 3, 0, tzinfo=UTC)):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert not orc.risk_manager.validate_signal.called, (
            "a signal was built from stale crypto data"
        )

    def test_30_stale_crypto_bars_cause_zero_executor_calls(self):
        orc = self._crypto_orc(_bars("2026-09-01 00:00"))
        with _FrozenNow(datetime(2026, 9, 7, 3, 0, tzinfo=UTC)):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.order_executor.method_calls == []

    def test_32_fresh_crypto_proceeds_as_far_as_a1_permits(self):
        """Positive control for the crypto gate."""
        orc = self._crypto_orc(_bars("2026-09-05 00:00", "2026-09-06 00:00",
                                     "2026-09-07 00:00"))
        with _FrozenNow(datetime(2026, 9, 7, 3, 0, tzinfo=UTC)):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.risk_manager.validate_signal.called, (
            "fresh crypto data did not reach signal construction"
        )

    def test_gate_precedes_the_swallow_all_fallback(self):
        """
        `_on_crypto_bar` wraps its price derivation in `except Exception` and
        falls back to the stream bar or a literal 1.0. The gate must sit
        outside that block or the refusal would be discarded.
        """
        import inspect
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._on_crypto_bar)
        # Anchor on the specific fallback, not on "except Exception": the
        # method has an earlier, unrelated try/except around compute_allocation.
        fallback = src.index('bar.get("close", 1.0)')
        assert src.index("_bars_are_fresh") < fallback
        # and the gate must also precede the try that guards it
        guarded_try = src.index("sym_bars = fresh_bars")
        assert src.index("_bars_are_fresh") < guarded_try

    def test_partial_current_day_crypto_bar_is_accepted(self):
        """R6 owns partial bars; A1 must not refuse them as stale."""
        orc = self._crypto_orc(_bars("2026-09-07 00:00"))
        with _FrozenNow(datetime(2026, 9, 7, 1, 30, tzinfo=UTC)):
            orc._on_crypto_bar("BTC/USD", {"close": 60000.0})
        assert orc.risk_manager.validate_signal.called


class TestNoMarketDataLayerPolicy:

    def test_33_get_latest_bars_has_no_freshness_policy(self):
        """
        Training, backtests and compare legitimately read historical windows.
        A gate in the retrieval layer would break them or need a bypass flag,
        and a bypass flag is how a guard becomes optional.
        """
        import inspect
        from core.market_data import MarketData
        for name in ("get_latest_bars", "get_historical_bars", "_validate_data"):
            src = inspect.getsource(getattr(MarketData, name))
            assert "assert_bars_fresh" not in src, name
            assert "StaleMarketDataError" not in src, name

    def test_market_data_does_not_import_the_freshness_module(self):
        import inspect
        import core.market_data as mod
        assert "data_freshness" not in inspect.getsource(mod)

    def test_historical_retrieval_returns_old_windows(self):
        """A 2024 window must still be retrievable — that is not an error."""
        from core.market_data import MarketData

        class _Resp:
            def __init__(self, df): self.df = df

        client = MagicMock()
        client._api_key, client._secret_key = "PKTEST", "SECRET"
        raw = _daily_window("2024-02-26", n=50)
        raw.index = pd.MultiIndex.from_arrays(
            [["SPY"] * len(raw), raw.index], names=["symbol", "timestamp"]
        )
        client._with_retry.side_effect = lambda fn, req, *a, **kw: _Resp(raw.copy())
        md = MarketData(client, config={}, logger=MagicMock(), cache_dir="/tmp/x-fresh")
        out = md.get_latest_bars("SPY", 50, "1Day")
        assert len(out) == 50
        assert out.index[-1].date() == date(2024, 2, 26), (
            "historical retrieval was altered by the freshness work"
        )


class TestRiskReducingPathsUnaffected:

    def test_34_risk_reducing_executor_methods_carry_no_freshness_gate(self):
        """
        Freshness gates opening and increasing exposure, never reducing it.
        Blocking a close or a cancel on stale data would turn a data problem
        into an inability to exit a position.

        R2-A3 later added a backstop on the ENTRY boundaries, so this now
        asserts the exit boundaries specifically rather than the whole file.
        """
        import inspect
        from core.order_executor import OrderExecutor
        for name in ("modify_stop", "cancel_order", "cancel_order_by_id",
                     "cancel_all_orders", "close_position",
                     "close_all_positions", "cancel_all"):
            src = inspect.getsource(getattr(OrderExecutor, name))
            assert "_refuse_if_stale_for_new_exposure" not in src, name

    def test_a1_added_no_executor_gate_of_its_own(self):
        """
        A1's enforcement is Orchestrator-side. The executor backstop belongs
        to A3 and judges signal provenance, not a bar window: the executor
        must never call assert_bars_fresh.
        """
        import inspect
        from core.order_executor import OrderExecutor
        assert "assert_bars_fresh" not in inspect.getsource(OrderExecutor)

    def test_risk_manager_has_no_freshness_check(self):
        import inspect
        import core.risk_manager as mod
        src = inspect.getsource(mod)
        assert "assert_bars_fresh" not in src
        assert "StaleMarketDataError" not in src

    def test_trailing_stop_management_is_not_gated(self):
        """
        _update_trailing_stops only tightens existing stops — risk-reducing,
        so A1 leaves it alone.
        """
        import inspect
        from core.orchestrator import Orchestrator
        src = inspect.getsource(Orchestrator._update_trailing_stops)
        assert "_bars_are_fresh" not in src

    def test_shutdown_is_not_gated(self):
        import inspect
        from core.orchestrator import Orchestrator
        assert "_bars_are_fresh" not in inspect.getsource(Orchestrator.shutdown)


class TestEnforcementPlacementIsStructural:
    """Source-level guarantees, so a refactor cannot quietly move the gate."""

    @staticmethod
    def _src(name):
        import inspect
        from core.orchestrator import Orchestrator
        return inspect.getsource(getattr(Orchestrator, name))

    def test_equity_gate_precedes_every_downstream_step(self):
        src = self._src("_on_bar")
        gate = src.index("_bars_are_fresh")
        for later in ("compute_features", "predict_regime",
                      "_current_regime_label = regime.label",
                      "compute_allocation", "validate_signal"):
            assert gate < src.index(later), later

    def test_crypto_gate_precedes_signal_construction(self):
        src = self._src("_on_crypto_bar")
        assert src.index("_bars_are_fresh") < src.index("Signal(")
        assert src.index("_bars_are_fresh") < src.index("validate_signal")

    def test_both_paths_return_on_refusal(self):
        for name in ("_on_bar", "_on_crypto_bar"):
            src = self._src(name)
            i = src.index("_bars_are_fresh")
            assert "return" in src[i:i + 220], name

    def test_freshness_uses_the_venue_timestamp_not_a_local_clock(self):
        """
        Docstrings are stripped first. The method's own docstring *names* the
        rejected clocks in order to explain why they are wrong, so a raw
        substring check would match prose rather than code — the same trap
        that has produced several false readings in this repository.
        """
        import re
        src = self._src("_bars_are_fresh")
        code = re.sub(r'\"\"\".*?\"\"\"', "", src, flags=re.S)
        code = "\n".join(l for l in code.splitlines()
                          if not l.strip().startswith("#"))
        assert "assert_bars_fresh" in code
        for forbidden in ("_last_bar_time", "snapshot_time", "st_mtime",
                          "training_date"):
            assert forbidden not in code, forbidden

    def test_asset_class_comes_from_the_repository_classifier(self):
        src = self._src("_bars_are_fresh")
        assert "MarketData._is_crypto" in src, (
            "asset class must come from the repository's own classifier"
        )

    def test_refusal_logs_at_warning_not_critical(self):
        """CRITICAL escalation for persistent staleness belongs to A4."""
        src = self._src("_bars_are_fresh")
        assert "logger.warning" in src
        assert "logger.critical" not in src

    def test_max_bars_without_data_not_touched_by_a1_itself(self):
        """
        R2-A4 later gave this control real semantics, but the counter is
        driven by the RESULT of the A1 gate in _on_bar, never from inside the
        freshness predicate. A1 stays a pure predicate.
        """
        src = self._src("_bars_are_fresh")
        assert "_missed_bars" not in src
        assert "_max_missed_bars" not in src
        assert "_feed_degraded" not in src
