"""
tests/test_risks.py
Full test suite for core/risk_manager.py — CircuitBreaker and RiskManager.
"""
import time
from unittest.mock import MagicMock

import pytest

from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskManager,
    TradeSignal,
)
from core.spread_policy import SpreadPolicyError, assess_spread

from tests.conftest import make_quote, quote_fetcher


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

BASE_CONFIG = {
    "risk": {
        "max_risk_per_trade":           0.01,
        "max_exposure":                 0.80,
        "max_leverage":                 1.25,
        "max_single_position":          0.15,
        "max_concurrent":               5,
        "max_daily_trades":             20,
        "daily_dd_reduce":              0.02,
        "daily_dd_halt":                0.03,
        "weekly_dd_reduce":             0.05,
        "weekly_dd_halt":               0.07,
        "max_dd_from_peak":             0.10,
        "max_sector_exposure":          0.30,
        "min_position_dollars":         100.0,
        "duplicate_window_seconds":     60.0,
        "overnight_gap_multiplier":     3.0,
        "overnight_gap_portfolio_pct":  0.02,
        "correlation_reduce_threshold": 0.70,
        "correlation_reject_threshold": 0.85,
        "correlation_lookback_days":    60,
        "leverage_min_confidence":      0.55,
        "leverage_max_flicker_rate":    0.30,
        # Execution spread policy (R2-B2a), needed by the R2-B2b quote gate.
        "equity_max_spread_bps":        100,
        "crypto_max_spread_bps":        {"BTC/USD": 15},
    },
    "broker": {
        "crypto_symbols": ["BTC/USD"],
    },
}


@pytest.fixture
def cfg():
    return BASE_CONFIG


@pytest.fixture
def rm(cfg, tmp_path):
    """
    RiskManager wired with an offline quote fetcher (R2-B2b).

    The gate refuses every BUY without one, by design, so a RiskManager under
    test needs an evidence source exactly as production does. The fake is a
    plain function -- no client, no MarketData, no network.
    """
    lock = str(tmp_path / "trading_halted.lock")
    return RiskManager(cfg, lock_file_path=lock,
                       quote_fetcher=quote_fetcher())


@pytest.fixture
def portfolio():
    return PortfolioState(
        equity=100_000.0,
        buying_power=100_000.0,
        positions={},
        sector_exposure={},
        trades_today=0,
        daily_start_equity=100_000.0,
        weekly_start_equity=100_000.0,
        peak_equity=100_000.0,
    )


def make_signal(
    symbol="SPY",
    side="buy",
    entry=400.0,
    stop=390.0,
    weight=0.10,
    sector="etf",
    bid=399.5,
    ask=400.5,
) -> TradeSignal:
    return TradeSignal(
        symbol=symbol,
        side=side,
        entry_price=entry,
        stop_loss=stop,
        proposed_weight=weight,
        sector=sector,
        bid=bid,
        ask=ask,
    )


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------

class TestCircuitBreaker:

    def test_starts_clear(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        assert cb.status == CircuitBreakerStatus.CLEAR

    def test_daily_reduce_triggers(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.025, weekly_dd=0.0, peak_dd=0.0)
        assert cb.status == CircuitBreakerStatus.REDUCED_DAILY

    def test_daily_halt_triggers(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        assert cb.status == CircuitBreakerStatus.HALTED_DAILY

    def test_weekly_halt_triggers(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=0.0, weekly_dd=-0.08, peak_dd=0.0)
        assert cb.status == CircuitBreakerStatus.HALTED_WEEKLY

    def test_peak_halt_triggers_and_writes_lock(self, cfg, tmp_path):
        lock = tmp_path / "lock"
        cb = CircuitBreaker(cfg, lock_file_path=str(lock))
        cb.evaluate(daily_dd=0.0, weekly_dd=0.0, peak_dd=-0.12)
        assert cb.status == CircuitBreakerStatus.HALTED_PEAK
        assert lock.exists()

    def test_severity_only_escalates(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        assert cb.status == CircuitBreakerStatus.HALTED_DAILY
        cb.evaluate(daily_dd=-0.005, weekly_dd=0.0, peak_dd=0.0)
        assert cb.status == CircuitBreakerStatus.HALTED_DAILY

    def test_size_multiplier_halted_is_zero(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        assert cb.size_multiplier() == 0.0

    def test_size_multiplier_reduced_is_half(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.025, weekly_dd=0.0, peak_dd=0.0)
        assert cb.size_multiplier() == 0.5

    def test_reset_daily_clears_daily_states(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        cb.reset_daily()
        assert cb.status == CircuitBreakerStatus.CLEAR

    def test_reset_daily_does_not_clear_weekly(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=0.0, weekly_dd=-0.08, peak_dd=0.0)
        cb.reset_daily()
        assert cb.status == CircuitBreakerStatus.HALTED_WEEKLY

    def test_was_hmm_wrong_set_on_peak_halt_bullish(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=0.0, weekly_dd=0.0, peak_dd=-0.12, regime_label="bullish")
        assert cb.was_hmm_wrong is True

    def test_lock_file_blocks_trading_on_startup(self, cfg, tmp_path):
        lock = tmp_path / "trading_halted.lock"
        lock.write_text("halted")
        rm = RiskManager(cfg, lock_file_path=str(lock),
                         quote_fetcher=quote_fetcher())
        port = PortfolioState(equity=100_000, buying_power=100_000)
        decision = rm.validate_signal(make_signal(), port)
        assert decision.approved is False
        assert decision.reason == RejectionReason.LOCK_FILE_EXISTS

    def test_history_records_transitions(self, cfg, tmp_path):
        cb = CircuitBreaker(cfg, lock_file_path=str(tmp_path / "lock"))
        cb.evaluate(daily_dd=-0.025, weekly_dd=0.0, peak_dd=0.0)
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        hist = cb.get_history()
        assert len(hist) == 2
        assert hist[0]["to"] == CircuitBreakerStatus.REDUCED_DAILY.value
        assert hist[1]["to"] == CircuitBreakerStatus.HALTED_DAILY.value


# ---------------------------------------------------------------------------
# RiskManager — validate_signal
# ---------------------------------------------------------------------------

class TestValidateSignal:

    def test_clean_signal_approved(self, rm, portfolio):
        decision = rm.validate_signal(make_signal(), portfolio)
        assert decision.approved is True
        assert decision.reason == RejectionReason.APPROVED
        assert decision.adjusted_size is not None
        assert decision.adjusted_size > 0

    def test_cb_halted_rejects(self, rm, portfolio):
        rm.circuit_breaker.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        decision = rm.validate_signal(make_signal(), portfolio)
        assert decision.reason == RejectionReason.CIRCUIT_BREAKER_HALTED

    def test_bad_stop_loss_rejects(self, rm, portfolio):
        sig = make_signal(entry=400.0, stop=410.0, side="buy")
        decision = rm.validate_signal(sig, portfolio)
        assert decision.reason == RejectionReason.STOP_LOSS_TRIGGERED

    def test_insufficient_buying_power_rejects(self, rm, portfolio):
        portfolio.buying_power = 0.0
        decision = rm.validate_signal(make_signal(weight=0.10), portfolio)
        assert decision.reason == RejectionReason.INSUFFICIENT_BUYING_POWER

    def test_wide_spread_rejects(self, cfg, tmp_path, portfolio):
        """
        R2-B2b: spread comes from the FETCHED quote, not from signal.bid/ask.
        Setting wide bid/ask on the signal no longer does anything -- the gate
        overwrites them from the validated quote -- so the wide book has to be
        what the fetcher returns.
        """
        rm = RiskManager(
            cfg, lock_file_path=str(tmp_path / "lock"),
            quote_fetcher=quote_fetcher(bid=380.0, ask=420.0),   # ~500 bps
        )
        decision = rm.validate_signal(make_signal(), portfolio)
        assert decision.approved is False
        assert decision.reason == RejectionReason.SPREAD_TOO_WIDE

    def test_duplicate_signal_rejects(self, rm, portfolio):
        sig = make_signal()
        rm.validate_signal(sig, portfolio)
        sig2 = make_signal()
        decision = rm.validate_signal(sig2, portfolio)
        assert decision.reason == RejectionReason.DUPLICATE_SIGNAL

    def test_max_daily_trades_rejects(self, rm, portfolio):
        rm._trades_today = 20
        decision = rm.validate_signal(make_signal(), portfolio)
        assert decision.reason == RejectionReason.MAX_DAILY_TRADES

    def test_max_concurrent_rejects(self, rm, portfolio):
        for i in range(5):
            portfolio.positions[f"SYM{i}"] = 20_000.0
        decision = rm.validate_signal(make_signal(symbol="NEW"), portfolio)
        assert decision.reason == RejectionReason.MAX_CONCURRENT

    def test_zero_position_size_rejects(self, rm, portfolio):
        sig = make_signal(entry=400.0, stop=400.0)
        decision = rm.validate_signal(sig, portfolio)
        assert not decision.approved

    def test_total_exposure_rejects(self, rm, portfolio):
        portfolio.positions = {"QQQ": 79_000.0}
        decision = rm.validate_signal(make_signal(weight=0.10), portfolio)
        assert decision.reason == RejectionReason.TOTAL_EXPOSURE

    def test_sector_exposure_rejects(self, rm, portfolio):
        portfolio.sector_exposure = {"tech": 29_500.0}
        sig = make_signal(sector="tech", weight=0.10, entry=100.0, stop=90.0)
        decision = rm.validate_signal(sig, portfolio)
        assert decision.reason == RejectionReason.SECTOR_EXPOSURE

    def test_sell_bypasses_buying_power(self, rm, portfolio):
        portfolio.buying_power = 0.0
        sig = make_signal(side="sell", stop=410.0)
        decision = rm.validate_signal(sig, portfolio)
        assert decision.reason != RejectionReason.INSUFFICIENT_BUYING_POWER


# ---------------------------------------------------------------------------
# Position sizing
# ---------------------------------------------------------------------------

class TestPositionSizing:

    def test_basic_size(self, rm):
        sig = make_signal(entry=400.0, stop=390.0)
        shares = rm.calculate_position_size(sig, equity=100_000.0, cb_multiplier=1.0)
        assert 0 < shares <= 100.0

    def test_zero_stop_distance_returns_zero(self, rm):
        sig = make_signal(entry=400.0, stop=400.0)
        assert rm.calculate_position_size(sig, 100_000.0) == 0.0

    def test_cb_multiplier_scales_cap(self, rm):
        sig = make_signal(entry=400.0, stop=300.0)
        full = rm.calculate_position_size(sig, 100_000.0, cb_multiplier=1.0)
        half = rm.calculate_position_size(sig, 100_000.0, cb_multiplier=0.5)
        assert half <= full

    def test_sell_gets_no_gap_adjustment(self, rm):
        sig = make_signal(side="sell", entry=400.0, stop=410.0)
        adj = rm.overnight_gap_adjustment(sig, 100_000.0)
        assert adj == 1.0

    def test_buy_gap_adjustment_lte_1(self, rm):
        sig = make_signal(side="buy", entry=400.0, stop=390.0)
        adj = rm.overnight_gap_adjustment(sig, 100_000.0)
        assert 0.0 < adj <= 1.0


# ---------------------------------------------------------------------------
# Leverage
# ---------------------------------------------------------------------------

class TestLeverage:

    def test_high_confidence_allows_leverage(self, rm):
        assert rm.get_permitted_leverage(0.80, 0.10) == 1.25

    def test_low_confidence_disables_leverage(self, rm):
        assert rm.get_permitted_leverage(0.40, 0.10) == 1.0

    def test_high_flicker_disables_leverage(self, rm):
        assert rm.get_permitted_leverage(0.80, 0.50) == 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestHelpers:

    def test_is_duplicate_false_initially(self, rm):
        assert rm.is_duplicate(make_signal()) is False

    def test_is_duplicate_true_after_record(self, rm):
        sig = make_signal()
        rm._record_signal(sig)
        assert rm.is_duplicate(sig) is True

    def test_duplicate_expires_after_window(self, rm):
        rm._recent_signals.append(("SPY", time.time() - 120))
        assert rm.is_duplicate(make_signal()) is False

    # ---- check_spread after R2-B2b -------------------------------------
    #
    # It now takes a QuoteVerdict (structure and freshness already settled)
    # and returns a SpreadAssessment, delegating the threshold to
    # core/spread_policy.py. The pre-B2 signature took a TradeSignal,
    # re-derived spread from signal.bid/ask, and had a fail-OPEN guard that
    # returned True whenever bid/ask were absent -- which production always
    # made them. Both halves are gone.

    def _verdict(self, rm, bid, ask, symbol="SPY", is_crypto=False):
        from core.data_freshness import assert_quote_usable
        from datetime import datetime, timezone
        return assert_quote_usable(
            make_quote(symbol=symbol, bid=bid, ask=ask),
            now=datetime.now(timezone.utc), is_crypto=is_crypto,
            equity_max_age_seconds=15.0, crypto_max_age_seconds=300.0)

    def test_check_spread_ok(self, rm):
        a = rm.check_spread(self._verdict(rm, 399.5, 400.5))
        assert a.acceptable is True
        assert a.max_bps == 100.0

    def test_check_spread_wide(self, rm):
        a = rm.check_spread(self._verdict(rm, 390.0, 420.0))
        assert a.acceptable is False
        assert a.spread_bps > 100.0

    def test_check_spread_absence_can_no_longer_be_expressed(self, rm):
        """
        The pre-B2 fail-open case is now UNREACHABLE by construction: a zero
        bid/ask pair cannot become a QuoteVerdict, because assert_quote_usable
        refuses it first. That is the point of taking a verdict rather than a
        signal -- the ordering cannot be bypassed.
        """
        from core.data_freshness import InvalidQuoteError, assert_quote_usable
        from datetime import datetime, timezone
        with pytest.raises(InvalidQuoteError):
            assert_quote_usable(make_quote(bid=0.0, ask=0.0),
                                now=datetime.now(timezone.utc),
                                is_crypto=False)

    def test_check_spread_refuses_without_a_policy(self, tmp_path):
        """No usable policy must raise, never silently pass."""
        rm = RiskManager({"risk": {}}, lock_file_path=str(tmp_path / "lock"),
                         quote_fetcher=quote_fetcher())
        with pytest.raises(SpreadPolicyError):
            rm.check_spread(self._verdict(rm, 399.5, 400.5))


# ---------------------------------------------------------------------------
# Batch validation
# ---------------------------------------------------------------------------

class TestValidateAll:

    def test_batch_all_approved(self, rm, portfolio):
        sigs = [make_signal(symbol="SPY"), make_signal(symbol="QQQ")]
        results = rm.validate_all(sigs, portfolio)
        assert len(results) == 2

    def test_batch_stops_on_cb_halt(self, rm, portfolio):
        rm.circuit_breaker.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        sigs = [make_signal(symbol=f"SYM{i}") for i in range(5)]
        results = rm.validate_all(sigs, portfolio)
        assert len(results) == 5
        assert all(r.reason == RejectionReason.CIRCUIT_BREAKER_HALTED for r in results)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class TestLogging:

    def test_log_called_on_approved(self, cfg, tmp_path):
        mock_logger = MagicMock()
        rm = RiskManager(cfg, logger=mock_logger,
                         lock_file_path=str(tmp_path / "lock"),
                         quote_fetcher=quote_fetcher())
        port = PortfolioState(equity=100_000, buying_power=100_000)
        rm.validate_signal(make_signal(), port)
        mock_logger.log_risk_event.assert_called_once()

    def test_log_not_called_on_rejection(self, cfg, tmp_path):
        mock_logger = MagicMock()
        rm = RiskManager(cfg, logger=mock_logger,
                         lock_file_path=str(tmp_path / "lock"),
                         quote_fetcher=quote_fetcher())
        port = PortfolioState(equity=100_000, buying_power=0.0)
        rm.validate_signal(make_signal(), port)
        mock_logger.log_risk_event.assert_not_called()


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

class TestStateManagement:

    def test_reset_daily_clears_trade_count(self, rm):
        rm._trades_today = 15
        rm.reset_daily_counters()
        assert rm._trades_today == 0

    def test_reset_daily_clears_recent_signals(self, rm):
        rm._recent_signals.append(("SPY", time.time()))
        rm.reset_daily_counters()
        assert len(rm._recent_signals) == 0

    def test_increment_trade_count(self, rm):
        rm.increment_trade_count()
        assert rm._trades_today == 1


# ---------------------------------------------------------------------------
# Risk summary
# ---------------------------------------------------------------------------

class TestRiskSummary:

    def test_summary_keys(self, rm):
        summary = rm.get_risk_summary()
        for key in ("cb_status", "cb_halted", "cb_multiplier", "trades_today",
                    "lock_file", "was_hmm_wrong"):
            assert key in summary

    def test_summary_reflects_halt(self, rm):
        rm.circuit_breaker.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)
        summary = rm.get_risk_summary()
        assert summary["cb_halted"] is True
        assert summary["cb_multiplier"] == 0.0
