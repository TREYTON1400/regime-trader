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
        "max_spread_pct":               0.005,
        "duplicate_window_seconds":     60.0,
        "overnight_gap_multiplier":     3.0,
        "overnight_gap_portfolio_pct":  0.02,
        "correlation_reduce_threshold": 0.70,
        "correlation_reject_threshold": 0.85,
        "correlation_lookback_days":    60,
        "leverage_min_confidence":      0.55,
        "leverage_max_flicker_rate":    0.30,
    }
}


@pytest.fixture
def cfg():
    return BASE_CONFIG


@pytest.fixture
def rm(cfg, tmp_path):
    lock = str(tmp_path / "trading_halted.lock")
    return RiskManager(cfg, lock_file_path=lock)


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
        rm = RiskManager(cfg, lock_file_path=str(lock))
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

    def test_wide_spread_rejects(self, rm, portfolio):
        sig = make_signal(bid=380.0, ask=420.0)
        decision = rm.validate_signal(sig, portfolio)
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

    def test_check_spread_ok(self, rm):
        assert rm.check_spread(make_signal(bid=399.5, ask=400.5)) is True

    def test_check_spread_wide(self, rm):
        assert rm.check_spread(make_signal(bid=390.0, ask=420.0)) is False

    def test_check_spread_no_bid_ask(self, rm):
        assert rm.check_spread(make_signal(bid=0.0, ask=0.0)) is True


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
        rm = RiskManager(cfg, logger=mock_logger, lock_file_path=str(tmp_path / "lock"))
        port = PortfolioState(equity=100_000, buying_power=100_000)
        rm.validate_signal(make_signal(), port)
        mock_logger.log_risk_event.assert_called_once()

    def test_log_not_called_on_rejection(self, cfg, tmp_path):
        mock_logger = MagicMock()
        rm = RiskManager(cfg, logger=mock_logger, lock_file_path=str(tmp_path / "lock"))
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
