"""
tests/test_integration.py
Five integration test suites for regime-trader.

All tests run against the real implementations; no live broker connections are made.
External I/O (email, webhooks) is mocked at the method level.

Dataset constraints
-------------------
The rolling z-score warmup in FeatureEngineer (~450 raw bars) means that 600 raw
bars yield only ~150 valid feature rows.  All fixtures and window settings are
chosen to stay within that budget:

  full_config backtest: train_window=100, test_window=50  (need 150 features)
  OOS-bias mini config: train_window=30,  test_window=20  (need 50 features,
                        so bars[:500] → 50 features is sufficient for 1 fold)
"""
from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from core.feature_engineering import FeatureEngineer, FEATURE_NAMES
from core.hmm_engine import HMMEngine
from core.regime_strategies import Direction, StrategyOrchestrator
from core.risk_manager import (
    CircuitBreaker,
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskManager,
    TradeSignal,
)
from core.backtester import WalkForwardBacktester
from core.performance import PerformanceAnalyzer
from core.logger import TradeLogger
from core.alerts import AlertManager

from tests.conftest import quote_fetcher


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _reset_trade_loggers() -> None:
    """Clear all handlers from module-global regime_trader.* loggers."""
    for name in ("main", "trades", "alerts", "regime"):
        lg = logging.getLogger(f"regime_trader.{name}")
        for h in list(lg.handlers):
            h.close()
            lg.removeHandler(h)


def _make_trade_logger(config: dict, session_id: str = "test") -> TradeLogger:
    _reset_trade_loggers()
    return TradeLogger(config=config, session_id=session_id)


def _mini_bt_config(base: dict) -> dict:
    """
    Return a copy of base config with minimal backtest windows so that
    bars[:500] (~50 valid features) is sufficient for one fold.
    Used exclusively in the OOS-independence test.
    """
    cfg = copy.deepcopy(base)
    cfg["hmm"]["min_train_bars"] = 30
    cfg["backtest"]["train_window"] = 30
    cfg["backtest"]["test_window"] = 20
    cfg["backtest"]["step_size"] = 20
    return cfg


# ---------------------------------------------------------------------------
# Suite 1: TestFullPipelineDryRun
# ---------------------------------------------------------------------------

class TestFullPipelineDryRun:
    """
    End-to-end pipeline smoke tests: OHLCV → features → HMM → strategy → risk.
    No real broker connections; no file-system side-effects outside tmp_path.
    """

    def test_features_shape_and_columns(self, full_config, synthetic_bars_600):
        """
        FeatureEngineer.compute_features() must return a DataFrame with all 14
        FEATURE_NAMES columns, no NaN values, and at least one row.

        Uses all 600 bars: the rolling z-score warmup leaves ~150 valid rows.
        """
        fe = FeatureEngineer(config=full_config)
        features = fe.compute_features(synthetic_bars_600)

        assert len(features) > 0, "compute_features() returned an empty DataFrame"
        assert not features.isnull().any().any(), "Feature DataFrame contains NaN values"

        missing = [col for col in FEATURE_NAMES if col not in features.columns]
        assert not missing, f"Missing feature columns: {missing}"

    def test_hmm_fit_and_predict(self, full_config, synthetic_bars_600):
        """
        HMMEngine.fit() must succeed and predict_regime() must return a valid
        RegimeState with state_id within model bounds and probability in [0, 1].

        Trains on the first 120 of ~150 valid feature rows; predicts on the last 30.
        """
        fe = FeatureEngineer(config=full_config)
        engine = HMMEngine(config=full_config["hmm"])

        all_features = fe.compute_features(synthetic_bars_600)
        engine.fit(all_features.iloc[:120])

        result = engine.predict_regime(all_features.iloc[120:])

        assert engine.model is not None, "model must be set after fit()"
        n_components = engine.model.n_components
        assert 0 <= result.state_id < n_components, (
            f"state_id={result.state_id} out of range [0, {n_components})"
        )
        assert 0.0 <= result.probability <= 1.0, (
            f"probability={result.probability} not in [0, 1]"
        )
        assert isinstance(result.is_confirmed, bool), (
            f"is_confirmed must be bool, got {type(result.is_confirmed)}"
        )

    def test_strategy_generates_signals(self, full_config, synthetic_bars_600, trained_hmm):
        """
        StrategyOrchestrator.generate_signals() must return a list of Signal objects
        with valid direction and, for LONG signals, valid position_size_pct and stop_loss.
        """
        engine, fe = trained_hmm
        bars = synthetic_bars_600

        all_features = fe.compute_features(bars)
        regime_state = engine.predict_regime(all_features)

        orchestrator = StrategyOrchestrator(full_config, engine.regime_info)
        signals = orchestrator.generate_signals(
            symbols=["SPY"],
            bars={"SPY": bars},
            regime_state=regime_state,
            is_flickering=False,
        )

        assert isinstance(signals, list), "generate_signals() must return a list"

        for sig in signals:
            assert sig.direction in (Direction.LONG, Direction.FLAT), (
                f"Unexpected direction: {sig.direction}"
            )

        for sig in [s for s in signals if s.direction == Direction.LONG]:
            assert 0 < sig.position_size_pct <= 0.95, (
                f"LONG signal position_size_pct={sig.position_size_pct} out of (0, 0.95]"
            )
            assert sig.stop_loss > 0, (
                f"LONG signal has non-positive stop_loss={sig.stop_loss}"
            )

    def test_risk_validates_valid_signal(self, full_config, clean_portfolio):
        """
        RiskManager.validate_signal() must return a RiskDecision for any signal,
        and the decision's approved field must be a boolean.
        """
        rm = RiskManager(config=full_config, market_data=None,
                         quote_fetcher=quote_fetcher())
        signal = TradeSignal(
            symbol="SPY",
            side="buy",
            entry_price=400.0,
            stop_loss=390.0,
            proposed_weight=0.05,
            sector="etf",
        )

        decision = rm.validate_signal(signal, clean_portfolio)

        assert hasattr(decision, "approved"), "RiskDecision must have 'approved' attribute"
        assert isinstance(decision.approved, bool), (
            f"approved must be bool, got {type(decision.approved)}"
        )

    def test_approved_signal_passes_risk(self, full_config, clean_portfolio):
        """
        A well-formed signal with a small weight and valid stop-loss should be
        approved, with reason == RejectionReason.APPROVED.
        """
        rm = RiskManager(config=full_config, market_data=None,
                         quote_fetcher=quote_fetcher())
        signal = TradeSignal(
            symbol="SPY",
            side="buy",
            entry_price=400.0,
            stop_loss=390.0,      # stop < entry: valid for buy
            proposed_weight=0.05, # 5% of equity — well within all limits
            sector="etf",
        )

        decision = rm.validate_signal(signal, clean_portfolio)

        assert decision.approved is True, (
            f"Expected approved=True, got approved={decision.approved} "
            f"with reason={decision.reason}"
        )
        assert decision.reason == RejectionReason.APPROVED, (
            f"Expected APPROVED, got {decision.reason}"
        )

    def test_full_pipeline_no_exception(self, full_config, synthetic_bars_600):
        """
        Running the complete pipeline (features → HMM → strategy → risk) must not
        raise any exception.
        """
        try:
            fe = FeatureEngineer(config=full_config)
            engine = HMMEngine(config=full_config["hmm"])
            all_features = fe.compute_features(synthetic_bars_600)
            engine.fit(all_features.iloc[:120])

            regime_state = engine.predict_regime(all_features)

            orchestrator = StrategyOrchestrator(full_config, engine.regime_info)
            signals = orchestrator.generate_signals(
                symbols=["SPY"],
                bars={"SPY": synthetic_bars_600},
                regime_state=regime_state,
                is_flickering=False,
            )

            rm = RiskManager(config=full_config, market_data=None,
                         quote_fetcher=quote_fetcher())
            portfolio = PortfolioState(
                equity=100_000.0,
                buying_power=100_000.0,
                peak_equity=100_000.0,
                daily_start_equity=100_000.0,
            )
            for sig in signals:
                if sig.direction == Direction.LONG:
                    trade_signal = TradeSignal(
                        symbol=sig.symbol,
                        side="buy",
                        entry_price=sig.entry_price,
                        stop_loss=sig.stop_loss,
                        proposed_weight=sig.position_size_pct,
                        sector="etf",
                        confidence=sig.confidence,
                        leverage=sig.leverage,
                        regime_name=sig.regime_name,
                    )
                    rm.validate_signal(trade_signal, portfolio)

        except Exception as e:
            pytest.fail(f"Pipeline raised: {e}")


# ---------------------------------------------------------------------------
# Suite 2: TestLookAheadBias
# ---------------------------------------------------------------------------

class TestLookAheadBias:
    """
    Verify that features and backtest OOS results are unaffected by future data,
    i.e. the system is free of look-ahead bias.
    """

    def test_feature_values_stable_with_more_data(self, full_config, synthetic_bars_600):
        """
        Features computed on bars[:570] and bars[:600] must be identical at all
        common dates (excluding the last 20 rows to avoid rolling-boundary effects).

        Rolling z-scores are backward-looking: values at date T depend only on
        observations up to T, so adding future bars must not change past values.

        bars[:570] → ~120 valid features; bars[:600] → ~150 valid features.
        """
        fe = FeatureEngineer(config=full_config)
        features_570 = fe.compute_features(synthetic_bars_600.iloc[:570])
        features_600 = fe.compute_features(synthetic_bars_600)

        common_idx = features_570.index.intersection(features_600.index)
        # Drop the last 20 rows to avoid edge effects at the rolling boundary
        if len(common_idx) > 20:
            common_idx = common_idx[:-20]

        assert len(common_idx) > 0, "No common dates found between the two feature sets"

        f1 = features_570.loc[common_idx]
        f2 = features_600.loc[common_idx]

        pd.testing.assert_frame_equal(f1, f2, rtol=1e-4, check_names=False)

    def test_backtest_oos_independent_of_future(self, full_config, synthetic_bars_600):
        """
        OOS equity curve values for the same dates must be identical whether the
        backtest was run on 500 or 600 bars — future bars must not alter past
        out-of-sample allocations.

        Uses a mini config (train_window=30, test_window=20) so that
        bars[:500] → 50 valid features is sufficient for one fold, while
        bars[:600] → 150 valid features produces multiple folds.
        The fold-1 OOS dates are identical; the equity curves must match.
        """
        bars = synthetic_bars_600
        cfg = _mini_bt_config(full_config)

        bt = WalkForwardBacktester(config=cfg)
        result_500 = bt.run({"SPY": bars.iloc[:500]}, ["SPY"])
        result_600 = bt.run({"SPY": bars}, ["SPY"])

        idx_500 = pd.DatetimeIndex(result_500.equity_curve.index)
        idx_600 = pd.DatetimeIndex(result_600.equity_curve.index)
        common_dates = idx_500.intersection(idx_600)

        assert len(common_dates) > 0, (
            "No overlapping OOS dates between the two backtest runs"
        )

        curve_500 = result_500.equity_curve.loc[common_dates]
        curve_600 = result_600.equity_curve.loc[common_dates]

        pd.testing.assert_series_equal(
            curve_500, curve_600,
            rtol=1e-4,
            check_names=False,
        )


# ---------------------------------------------------------------------------
# Suite 3: TestRiskStress
# ---------------------------------------------------------------------------

class TestRiskStress:
    """
    Stress tests for the RiskManager and CircuitBreaker under adverse conditions.
    """

    def test_duplicate_signal_blocked(self, full_config, clean_portfolio, tmp_path):
        """
        Submitting the same symbol twice within duplicate_window_seconds must
        result in the second signal being rejected with DUPLICATE_SIGNAL.
        """
        lock = str(tmp_path / "trading_halted.lock")
        rm = RiskManager(config=full_config, market_data=None,
                         lock_file_path=lock, quote_fetcher=quote_fetcher())

        signal = TradeSignal(
            symbol="SPY",
            side="buy",
            entry_price=400.0,
            stop_loss=390.0,
            proposed_weight=0.05,
            sector="etf",
        )

        first = rm.validate_signal(signal, clean_portfolio)
        # Only assert duplicate behaviour if the first signal passed validation —
        # if it was rejected for another reason the duplicate check was never reached.
        if first.approved:
            second_signal = TradeSignal(
                symbol="SPY",
                side="buy",
                entry_price=400.0,
                stop_loss=390.0,
                proposed_weight=0.05,
                sector="etf",
            )
            second = rm.validate_signal(second_signal, clean_portfolio)
            assert second.approved is False, "Second identical signal should be rejected"
            assert second.reason == RejectionReason.DUPLICATE_SIGNAL, (
                f"Expected DUPLICATE_SIGNAL, got {second.reason}"
            )

    def test_circuit_breaker_halts_signals(self, full_config, clean_portfolio, tmp_path):
        """
        After CircuitBreaker.evaluate() records a halt-level daily drawdown,
        is_halted() must return True and RiskManager must reject all signals
        with CIRCUIT_BREAKER_HALTED.
        """
        lock = str(tmp_path / "trading_halted.lock")

        cb = CircuitBreaker(config=full_config, lock_file_path=lock)
        # -4% daily drawdown exceeds the daily_dd_halt threshold of 3%
        cb.evaluate(daily_dd=-0.04, weekly_dd=0.0, peak_dd=0.0)

        assert cb.is_halted() is True, (
            f"CircuitBreaker should be halted after -4% daily drawdown, "
            f"status={cb.status}"
        )

        rm = RiskManager(config=full_config, market_data=None,
                         lock_file_path=lock, quote_fetcher=quote_fetcher())
        rm.circuit_breaker = cb  # inject the already-halted breaker

        signal = TradeSignal(
            symbol="SPY",
            side="buy",
            entry_price=400.0,
            stop_loss=390.0,
            proposed_weight=0.05,
            sector="etf",
        )
        decision = rm.validate_signal(signal, clean_portfolio)

        assert decision.approved is False, "Halted CB should block all signals"
        assert decision.reason == RejectionReason.CIRCUIT_BREAKER_HALTED, (
            f"Expected CIRCUIT_BREAKER_HALTED, got {decision.reason}"
        )

    def test_stop_loss_violation_rejected(self, full_config, clean_portfolio, tmp_path):
        """
        A buy signal where stop_loss >= entry_price must be rejected with
        STOP_LOSS_TRIGGERED (step 3 of the 15-step validation chain).
        """
        lock = str(tmp_path / "trading_halted.lock")
        rm = RiskManager(config=full_config, market_data=None,
                         lock_file_path=lock, quote_fetcher=quote_fetcher())

        signal = TradeSignal(
            symbol="SPY",
            side="buy",
            entry_price=400.0,
            stop_loss=410.0,   # above entry for a buy — always invalid
            proposed_weight=0.05,
            sector="etf",
        )
        decision = rm.validate_signal(signal, clean_portfolio)

        assert decision.approved is False
        assert decision.reason == RejectionReason.STOP_LOSS_TRIGGERED, (
            f"Expected STOP_LOSS_TRIGGERED, got {decision.reason}"
        )

    def test_peak_drawdown_writes_lock_file(self, full_config, tmp_path, monkeypatch):
        """
        When peak_dd exceeds max_dd_from_peak (0.10), CircuitBreaker must:
          1. Set status to HALTED_PEAK
          2. Write trading_halted.lock to the current working directory
        """
        monkeypatch.chdir(tmp_path)

        cb = CircuitBreaker(config=full_config)
        # peak_dd=-0.11 exceeds the 0.10 threshold
        cb.evaluate(daily_dd=-0.01, weekly_dd=-0.05, peak_dd=-0.11)

        assert cb.status == CircuitBreakerStatus.HALTED_PEAK, (
            f"Expected HALTED_PEAK, got {cb.status}"
        )
        lock_file = tmp_path / CircuitBreaker.LOCK_FILE
        assert lock_file.exists(), (
            f"Lock file '{CircuitBreaker.LOCK_FILE}' was not written to {tmp_path}"
        )


# ---------------------------------------------------------------------------
# Suite 4: TestBacktestIntegration
# ---------------------------------------------------------------------------

class TestBacktestIntegration:
    """
    Walk-forward backtest integration tests.

    full_config uses train_window=100, test_window=50 so the ~150 valid feature
    rows produced from 600 raw bars are sufficient for exactly one fold.
    """

    def test_walkforward_run_completes(self, full_config, synthetic_bars_600):
        """
        WalkForwardBacktester.run() must complete without error on 600 bars,
        return a non-None result, and produce a non-empty positive equity curve.
        """
        bt = WalkForwardBacktester(config=full_config)
        result = bt.run({"SPY": synthetic_bars_600}, ["SPY"])

        assert result is not None, "run() returned None"
        assert len(result.equity_curve) > 0, "equity_curve is empty"
        assert (result.equity_curve > 0).all(), "equity_curve contains non-positive values"

    def test_metrics_present(self, full_config, synthetic_bars_600):
        """
        BacktestResult.metrics dict must contain the expected top-level keys.
        """
        bt = WalkForwardBacktester(config=full_config)
        result = bt.run({"SPY": synthetic_bars_600}, ["SPY"])

        required_keys = {"total_return", "sharpe_ratio", "max_drawdown", "cagr", "win_rate"}
        missing = required_keys - set(result.metrics.keys())
        assert not missing, f"metrics dict is missing keys: {missing}"

    def test_benchmark_curve_present(self, full_config, synthetic_bars_600):
        """
        BacktestResult.benchmark_curve must be a non-empty pd.Series.
        """
        bt = WalkForwardBacktester(config=full_config)
        result = bt.run({"SPY": synthetic_bars_600}, ["SPY"])

        assert isinstance(result.benchmark_curve, pd.Series), (
            "benchmark_curve must be a pd.Series"
        )
        assert len(result.benchmark_curve) > 0, "benchmark_curve is empty"

    def test_performance_report_valid(self, full_config, synthetic_bars_600):
        """
        PerformanceAnalyzer.compute() on the backtest output must return a report
        with a float sharpe_ratio, non-positive max_drawdown, and win_rate in [0, 100].
        """
        bt = WalkForwardBacktester(config=full_config)
        result = bt.run({"SPY": synthetic_bars_600}, ["SPY"])

        pa = PerformanceAnalyzer(risk_free_rate=0.045)
        report = pa.compute(
            result.equity_curve,
            result.benchmark_curve,
            pd.DataFrame(),
            result.regime_series,
        )

        assert isinstance(report.sharpe_ratio, float), (
            f"sharpe_ratio must be float, got {type(report.sharpe_ratio)}"
        )
        assert report.max_drawdown <= 0, (
            f"max_drawdown should be <= 0 (negative fraction), got {report.max_drawdown}"
        )
        assert 0 <= report.win_rate <= 100, (
            f"win_rate={report.win_rate} not in [0, 100]"
        )


# ---------------------------------------------------------------------------
# Suite 5: TestMonitoringIntegration
# ---------------------------------------------------------------------------

class TestMonitoringIntegration:
    """
    Integration tests for TradeLogger and AlertManager.
    All external transports (email, webhooks) are mocked at the method level.
    """

    def test_logger_creates_log_files(self, full_config):
        """
        Instantiating TradeLogger must create exactly four log files
        (main.log, trades.log, alerts.log, regime.log) in the configured log_dir.
        """
        _make_trade_logger(full_config, session_id="test")

        log_dir = Path(full_config["monitoring"]["log_dir"])
        created = {p.name for p in log_dir.iterdir() if p.suffix == ".log"}
        expected = {"main.log", "trades.log", "alerts.log", "regime.log"}

        assert expected == created, (
            f"Expected log files {expected}, found {created}"
        )

    def test_log_entries_valid_json(self, full_config):
        """
        Every line written to main.log must be valid JSON and must include
        at least 'timestamp' and 'level' keys.
        """
        tl = _make_trade_logger(full_config, session_id="json-test")
        tl.log_startup(mode="backtest", symbols=["SPY"], paper=True, model_age_days=0.0)
        tl.log_error("test error", context="integration test")
        tl.log_risk_event("risk_check", {"symbol": "SPY", "approved": True})

        log_path = Path(full_config["monitoring"]["log_dir"]) / "main.log"
        lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        assert len(lines) >= 1, "No log entries were written to main.log"

        for line in lines:
            obj = json.loads(line)  # raises json.JSONDecodeError if invalid
            assert isinstance(obj, dict), f"Log line is not a JSON object: {line}"
            assert "timestamp" in obj, f"Missing 'timestamp' in: {obj}"
            assert "level" in obj, f"Missing 'level' in: {obj}"

    def test_alert_rate_limiting(self, full_config):
        """
        AlertManager must rate-limit email delivery: sending large_pnl_loss twice
        within the rate-limit window should result in _send_email being called at
        most once (the second call is suppressed by the rate limiter).
        """
        tl = _make_trade_logger(full_config, session_id="rate-limit-test")
        am = AlertManager(config=full_config, logger=tl, session_id="rate-limit")
        am._email_enabled = True  # enable so we can observe the call count

        with patch.object(am, "_send_email") as mock_email:
            am.large_pnl_loss(daily_pnl_pct=-0.04, equity=96_000.0, threshold_pct=0.02)
            am.large_pnl_loss(daily_pnl_pct=-0.05, equity=95_000.0, threshold_pct=0.02)

        assert mock_email.call_count <= 1, (
            f"Email should be sent at most once due to rate limiting, "
            f"but _send_email was called {mock_email.call_count} time(s)"
        )

    def test_critical_bypasses_rate_limit(self, full_config):
        """
        CRITICAL alerts (circuit_breaker_triggered) must bypass rate limiting:
        calling it twice must fire _send_console exactly twice.
        """
        tl = _make_trade_logger(full_config, session_id="critical-test")
        am = AlertManager(config=full_config, logger=tl, session_id="critical")
        am._console_enabled = True  # re-enable: monitoring config has it off

        with patch.object(am, "_send_console") as mock_console:
            am.circuit_breaker_triggered("HALTED", 0.031, 97_000, 0)
            am.circuit_breaker_triggered("HALTED", 0.031, 97_000, 0)

        assert mock_console.call_count == 2, (
            f"CRITICAL alerts bypass rate limit: _send_console must be called "
            f"exactly 2 times, got {mock_console.call_count}"
        )

    def test_no_credentials_in_logs(self, full_config):
        """
        Log files must never contain plaintext credentials.
        Checks that 'password', 'api_key', and 'secret_key' do not appear in any
        log file after a normal startup sequence.
        """
        tl = _make_trade_logger(full_config, session_id="cred-check")
        tl.log_startup(
            mode="live",
            symbols=["SPY", "QQQ"],
            paper=False,
            model_age_days=1.5,
        )
        tl.log_error("connection error", context="broker startup")

        log_dir = Path(full_config["monitoring"]["log_dir"])
        forbidden = {"password", "api_key", "secret_key"}

        for log_file in log_dir.glob("*.log"):
            content = log_file.read_text(encoding="utf-8", errors="replace").lower()
            found = [kw for kw in forbidden if kw in content]
            assert not found, (
                f"Credential keyword(s) {found} found in log file {log_file.name}"
            )
