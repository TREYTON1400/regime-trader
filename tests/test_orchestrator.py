"""
test_orchestrator.py
Tests for core/orchestrator.py — Orchestrator class.
"""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from core.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def base_config(tmp_path):
    return {
        "broker": {
            "paper_trading": True,
            "symbols": ["SPY", "QQQ"],
            "timeframe": "1Day",
            "limit_order_offset_pct": 0.001,
            "order_timeout_seconds": 30,
            "default_rr_ratio": 2.0,
            "max_requests_per_minute": 200,
            "reconnect_max_attempts": 10,
            "reconnect_base_delay_seconds": 1,
            "retry_as_market": True,
            "websocket_timeout_seconds": 30,
        },
        "hmm": {
            "n_candidates": [3, 4, 5],
            "n_init": 2,
            "covariance_type": "full",
            "min_train_bars": 252,
            "stability_bars": 3,
            "flicker_window": 20,
            "flicker_threshold": 4,
            "min_confidence": 0.55,
        },
        "strategy": {
            "low_vol_allocation": 0.95,
            "mid_vol_allocation_trend": 0.95,
            "mid_vol_allocation_no_trend": 0.60,
            "high_vol_allocation": 0.60,
            "low_vol_leverage": 1.25,
            "rebalance_threshold": 0.10,
            "uncertainty_size_mult": 0.50,
        },
        "risk": {
            "max_risk_per_trade": 0.01,
            "max_exposure": 0.80,
            "max_leverage": 1.25,
            "max_single_position": 0.15,
            "max_concurrent": 5,
            "max_daily_trades": 20,
            "daily_dd_reduce": 0.02,
            "daily_dd_halt": 0.03,
            "weekly_dd_reduce": 0.05,
            "weekly_dd_halt": 0.07,
            "max_dd_from_peak": 0.10,
            "max_sector_exposure": 0.30,
            "min_position_dollars": 100,
            "duplicate_window_seconds": 60,
            "overnight_gap_multiplier": 3.0,
            "overnight_gap_portfolio_pct": 0.02,
            "correlation_reduce_threshold": 0.70,
            "correlation_reject_threshold": 0.85,
            "correlation_lookback_days": 60,
            "leverage_min_confidence": 0.55,
            "leverage_max_flicker_rate": 0.30,
        },
        "backtest": {
            "slippage_pct": 0.0005,
            "initial_capital": 100000,
            "train_window": 252,
            "test_window": 126,
            "step_size": 126,
            "risk_free_rate": 0.045,
        },
        "monitoring": {
            "dashboard_refresh_seconds": 5,
            "alert_rate_limit_minutes": 15,
            "log_dir": str(tmp_path / "logs"),
            "log_level": "INFO",
        },
        "system": {
            "model_max_age_days": 7,
            "state_snapshot_path": str(tmp_path / "state_snapshot.json"),
            "model_save_path": str(tmp_path / "models" / "hmm_model.pkl"),
            "bar_timeframe": "1Day",
            "retrain_day": "Monday",
            "pid_file": str(tmp_path / "regime_trader.pid"),
            "dry_run": False,
            "max_bars_without_data": 3,
        },
    }


@pytest.fixture()
def orchestrator(base_config):
    return Orchestrator(config=base_config, session_id="test-session-001")


def _make_regime(label="low_vol", prob=0.80, confirmed=True, state_id=0):
    """
    Return a mock RegimeState-like object.

    `timestamp` is the newest observation the bars fixture ends on, matching
    what HMMEngine.predict_regime produces (`features.index[-1]`). It used to
    be `pd.Timestamp.now()`, a naive local value: regime provenance (R2-A2)
    refuses a naive or untruthful timestamp rather than storing it, so the old
    value made `_on_bar` return before reaching the behaviour these tests
    assert. Deriving it from the fixture keeps the two consistent.
    """
    r = MagicMock()
    r.label = label
    r.probability = prob
    r.is_confirmed = confirmed
    r.state_id = state_id
    r.timestamp = _make_bars(2).index[-1]
    return r


def _make_bars(n=100):
    """
    Return a minimal OHLCV DataFrame shaped like real MarketData output.

    The index is timezone-aware UTC and ends on the latest completed NYSE
    session, because that is what MarketData produces:
    `_parse_bars_response` always applies `pd.to_datetime(df.index, utc=True)`,
    and the live loop only ever sees recent windows.

    It used to be a naive index starting 2024-01-01. That is not a shape
    MarketData can return, and once market-data freshness enforcement (R2-A1)
    landed those bars were refused twice over -- naive timestamps and a
    two-year-old window, the latter being the exact incident the enforcement
    exists to catch. Anchoring to the latest completed session keeps these
    tests exercising the downstream `_on_bar` behaviour they were written for,
    and is self-correcting: it can never itself go stale.
    """
    from datetime import datetime, timezone

    from core.trading_calendar import NYSE_TZ, latest_completed_nyse_session

    last_session = latest_completed_nyse_session(datetime.now(timezone.utc))
    end = pd.Timestamp(f"{last_session} 00:00", tz=NYSE_TZ)
    idx = pd.date_range(end=end, periods=n, freq="B", tz=NYSE_TZ).tz_convert("UTC")
    return pd.DataFrame(
        {
            "open":  [150.0] * n,
            "high":  [151.0] * n,
            "low":   [149.0] * n,
            "close": [150.0 + i * 0.01 for i in range(n)],
            "volume": [1_000_000] * n,
        },
        index=idx,
    )


# ---------------------------------------------------------------------------
# TestConstruction
# ---------------------------------------------------------------------------

class TestConstruction:
    def test_construction_is_cheap_no_network(self, base_config):
        """Orchestrator.__init__ must not open any sockets."""
        with patch("core.alpaca_client.AlpacaClient") as mock_client:
            orc = Orchestrator(config=base_config, session_id="s1")
        mock_client.assert_not_called()
        assert orc.client is None

    def test_config_shortcuts_populated(self, orchestrator, base_config):
        assert orchestrator._dry_run == base_config["system"]["dry_run"]
        assert orchestrator._symbols == base_config["broker"]["symbols"]
        assert orchestrator._primary == "SPY"
        assert orchestrator._bar_timeframe == base_config["system"]["bar_timeframe"]

    def test_default_session_id_generated_when_empty(self, base_config):
        orc = Orchestrator(config=base_config, session_id="")
        assert orc.session_id != ""

    def test_hmm_lock_is_threading_lock(self, orchestrator):
        assert isinstance(orchestrator._hmm_lock, type(threading.Lock()))


# ---------------------------------------------------------------------------
# TestStartup
# ---------------------------------------------------------------------------

def _safe_runtime_double():
    """A MutationRuntime stand-in whose journal reports SAFE_TO_MUTATE."""
    from core.mutation_replay_gate import ReplayEligibility
    runtime = MagicMock()
    runtime.replay_verdict.eligibility = ReplayEligibility.SAFE_TO_MUTATE
    runtime.replay_verdict.blocking_client_order_ids = ()
    # L2-B: the double's journal holds no durably accepted risk trip. Left
    # as a MagicMock it would be a truthy non-record, which the trip
    # coordinator correctly refuses to restore as a halt.
    runtime.session.replay.accepted_risk_trip = None
    # F17 K1 (authorized fixture correction): the double's replay is a
    # WELL-FORMED, EMPTY, PAPER replay -- the shape a verified RESUMED
    # journal with no acknowledged history has. Left as a MagicMock, K1
    # correctly refuses it as `k1_replay_malformed` before the phase these
    # tests exercise. K1's refusal of a malformed replay is pinned in
    # tests/test_acknowledged_restart_assessment.py.
    from core.mutation_journal import JournalMode
    runtime.session.replay.acknowledged = ()
    runtime.session.replay.intents = {}
    runtime.session.replay.mode = JournalMode.PAPER
    return runtime


class TestStartup:
    def _patch_startup(self, orchestrator, *, lock_exists=False):
        """
        Return a context manager stack that stubs out all _startup I/O.

        TIER-1 STUB, INCLUDING THE F17 BOOTSTRAP. These tests are about
        startup plumbing -- the lock gate, the market-hours gate, the
        initialized flag -- not about mutation safety, so the bootstrap is
        replaced by a runtime double reporting SAFE_TO_MUTATE. The real
        journal/runtime semantics are exercised against a real temporary
        journal in `tests/test_orchestrator_mutation_bootstrap.py`; stubbing
        here would only make those blind if it were the ONLY coverage.
        """
        import contextlib

        @contextlib.contextmanager
        def _cm():
            with (
                patch("core.alpaca_client.AlpacaClient") as mock_client_cls,
                patch("core.orchestrator.Path") as mock_path_cls,
                patch("core.market_data.MarketData"),
                patch("core.feature_engineering.FeatureEngineer"),
                patch("core.risk_manager.RiskManager"),
                patch("core.risk_manager.CircuitBreaker"),
                patch("core.regime_strategies.RegimeStrategy") as mock_strat,
                patch("core.position_tracker.PositionTracker") as mock_tracker,
                patch("core.order_executor.OrderExecutor"),
                patch("core.alerts.AlertManager"),
                patch("core.dashboard.TerminalDashboard"),
                patch.object(orchestrator, "_load_or_train_hmm", return_value=MagicMock()),
                patch.object(orchestrator, "_restore_snapshot"),
                patch("core.orchestrator.bootstrap_mutation_runtime",
                      return_value=_safe_runtime_double()),
            ):
                mock_path_cls.return_value.exists.return_value = lock_exists
                # F17 K1 (authorized fixture correction): the client double
                # resolves to PAPER, as the bootstrap already requires.
                mock_client_cls.return_value.is_paper = True
                mock_strat.return_value.initialize = MagicMock()
                t = mock_tracker.return_value
                t.start = t.sync = t.reconcile = MagicMock()
                t.get_portfolio_value.return_value = 100_000.0
                yield

        return _cm()

    def test_startup_raises_if_lock_file_exists(self, orchestrator):
        with self._patch_startup(orchestrator, lock_exists=True):
            with pytest.raises(RuntimeError, match="trading_halted.lock"):
                orchestrator._startup()

    def test_startup_dry_run_skips_market_hours_check(self, orchestrator):
        orchestrator._dry_run = True
        with self._patch_startup(orchestrator, lock_exists=False):
            with patch.object(orchestrator, "_check_market_hours") as mock_hours:
                orchestrator._startup()
        mock_hours.assert_not_called()

    def test_startup_sets_components_initialized(self, orchestrator):
        orchestrator._dry_run = True
        with self._patch_startup(orchestrator, lock_exists=False):
            orchestrator._startup()
        assert orchestrator._components_initialized is True


# ---------------------------------------------------------------------------
# TestSnapshotPersistence
# ---------------------------------------------------------------------------

class TestSnapshotPersistence:
    def test_snapshot_has_all_required_keys(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)
        orchestrator.tracker = MagicMock()
        orchestrator.tracker.get_all_positions.return_value = []
        orchestrator.tracker.get_peak_equity.return_value = 105_000.0
        orchestrator.tracker.get_portfolio_value.return_value = 100_000.0
        orchestrator.tracker.get_snapshot.return_value = MagicMock(weekly_pnl=0.0)
        orchestrator.circuit_breaker = MagicMock()
        orchestrator.circuit_breaker.status.value = "clear"

        orchestrator._save_snapshot()

        assert snap_path.exists()
        data = json.loads(snap_path.read_text())
        required_keys = {
            "current_regime", "regime_confidence", "hmm_model_path",
            "last_bar_time", "session_start_equity", "peak_equity",
            "circuit_breaker_status", "trades_today", "weekly_pnl",
            "weekly_pnl_pct", "positions_at_close", "session_id",
            "snapshot_time",
        }
        assert required_keys.issubset(data.keys())

    def test_snapshot_atomic_write_no_partial_file(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)
        orchestrator.tracker = MagicMock()
        orchestrator.tracker.get_all_positions.return_value = []
        orchestrator.tracker.get_peak_equity.return_value = 0.0
        orchestrator.tracker.get_portfolio_value.return_value = 0.0
        orchestrator.tracker.get_snapshot.return_value = MagicMock(weekly_pnl=0.0)
        orchestrator.circuit_breaker = MagicMock()
        orchestrator.circuit_breaker.status.value = "clear"

        orchestrator._save_snapshot()

        # .tmp must be cleaned up after atomic rename
        assert not snap_path.with_suffix(".tmp").exists()
        assert snap_path.exists()

    def test_restore_snapshot_same_day_restores_trades_today(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)

        snap_data = {
            "current_regime": "low_vol",
            "regime_confidence": 0.85,
            "trades_today": 7,
            "snapshot_time": datetime.now().isoformat(),
            "last_bar_time": "",
        }
        snap_path.write_text(json.dumps(snap_data))

        orchestrator._restore_snapshot()

        assert orchestrator._trades_this_session == 7
        assert orchestrator._current_regime_label == "low_vol"

    def test_restore_snapshot_new_day_resets_daily_counters(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)

        yesterday = (datetime.now() - timedelta(days=1)).isoformat()
        snap_data = {
            "current_regime": "high_vol",
            "regime_confidence": 0.70,
            "trades_today": 15,
            "snapshot_time": yesterday,
            "last_bar_time": "",
        }
        snap_path.write_text(json.dumps(snap_data))

        orchestrator._restore_snapshot()

        # trades_today should NOT be restored on a new day
        assert orchestrator._trades_this_session == 0
        # regime label SHOULD still be restored
        assert orchestrator._current_regime_label == "high_vol"

    def test_restore_snapshot_handles_corrupt_json(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)
        snap_path.write_text("<<<not valid json>>>")

        # Should not raise; silently skip
        orchestrator._restore_snapshot()
        assert orchestrator._current_regime_label == ""

    def test_restore_snapshot_handles_missing_file(self, orchestrator, tmp_path):
        orchestrator._snapshot_path = str(tmp_path / "nonexistent.json")
        orchestrator._restore_snapshot()  # must not raise
        assert orchestrator._current_regime_label == ""


# ---------------------------------------------------------------------------
# TestOnBar
# ---------------------------------------------------------------------------

class TestOnBar:
    def _setup_bar_mocks(self, orc, regime_label="low_vol"):
        """Wire just enough mocks to let _on_bar run without crashing."""
        bars = _make_bars()
        regime = _make_regime(label=regime_label)

        orc.market_data = MagicMock()
        orc.market_data.get_latest_bars.return_value = bars

        orc.feature_engineer = MagicMock()
        orc.feature_engineer.compute_features.return_value = MagicMock()

        mock_hmm = MagicMock()
        mock_hmm.predict_regime.return_value = regime
        orc.hmm = mock_hmm

        orc.tracker = MagicMock()
        orc.tracker.get_weights.return_value = {}
        orc.tracker.get_portfolio_value.return_value = 100_000.0
        orc.tracker.get_all_positions.return_value = []
        orc.tracker.get_peak_equity.return_value = 100_000.0
        snap_mock = MagicMock()
        snap_mock.weekly_pnl = 0.0
        orc.tracker.get_snapshot.return_value = snap_mock
        orc.tracker.snapshot.return_value = {"daily_pnl": 0.0, "cash": 20_000.0}

        orc.strategy = MagicMock()
        orc.strategy.compute_allocation.return_value = MagicMock(
            symbol_weights={}, leverage=1.0
        )
        orc.strategy.should_rebalance.return_value = False

        orc.risk_manager = MagicMock()
        orc.circuit_breaker = MagicMock()
        orc.circuit_breaker.is_halted.return_value = False
        orc.circuit_breaker.status.value = "clear"

        orc.order_executor = MagicMock()
        orc.alert_manager = MagicMock()
        orc.dashboard = None

        return regime

    def test_ignores_non_primary_symbol(self, orchestrator):
        """_on_bar must be a no-op for non-primary symbols."""
        orchestrator.market_data = MagicMock()
        orchestrator._on_bar("QQQ", pd.Series())
        orchestrator.market_data.get_latest_bars.assert_not_called()

    def test_missed_bar_counter_resets_on_valid_bar(self, orchestrator):
        orchestrator._missed_bars = 3
        self._setup_bar_mocks(orchestrator)

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_check_weekly_retrain"):
                orchestrator._on_bar("SPY", pd.Series())

        assert orchestrator._missed_bars == 0

    def test_hmm_exception_holds_last_regime(self, orchestrator):
        self._setup_bar_mocks(orchestrator)
        orchestrator.hmm.predict_regime.side_effect = ValueError("model error")
        orchestrator._current_regime_label = "low_vol"

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_check_weekly_retrain"):
                orchestrator._on_bar("SPY", pd.Series())

        # Should still hold the previous label
        assert orchestrator._current_regime_label == "low_vol"

    def test_dry_run_skips_order_submission(self, orchestrator):
        orchestrator._dry_run = True
        self._setup_bar_mocks(orchestrator)

        # Simulate a rebalance signal being produced
        orchestrator.strategy.should_rebalance.return_value = True
        orchestrator.strategy.compute_allocation.return_value = MagicMock(
            symbol_weights={"SPY": 0.50}, leverage=1.0
        )
        orchestrator.tracker.get_weights.return_value = {"SPY": 0.10}

        risk_ok = MagicMock()
        risk_ok.approved = True
        orchestrator.risk_manager.validate_signal.return_value = risk_ok

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_check_weekly_retrain"):
                with patch.object(orchestrator, "_update_trailing_stops"):
                    orchestrator._on_bar("SPY", pd.Series())

        orchestrator.order_executor.submit_order.assert_not_called()

    def test_snapshot_saved_each_bar(self, orchestrator):
        self._setup_bar_mocks(orchestrator)

        with patch.object(orchestrator, "_save_snapshot") as mock_save:
            with patch.object(orchestrator, "_check_weekly_retrain"):
                orchestrator._on_bar("SPY", pd.Series())

        mock_save.assert_called_once()

    def test_circuit_breaker_halt_is_observed_not_liquidated(self,
                                                            orchestrator):
        """
        INVERTED BY CIRCUIT-BREAKER L1. A halt used to make the bar thread
        call `close_all_positions` directly. That unprotected liquidation is
        retired: the bar thread now only OBSERVES the halt -- alerting once
        -- and neither evaluates the breaker, nor liquidates, nor consumes
        the worker's trip latch.
        """
        self._setup_bar_mocks(orchestrator)
        orchestrator._dry_run = False
        orchestrator.circuit_breaker.is_halted.return_value = True
        orchestrator.circuit_breaker.is_halted.side_effect = None
        orchestrator.circuit_breaker.get_history.return_value = [
            {"peak_dd": -0.11}]

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_check_weekly_retrain"):
                with patch.object(orchestrator, "_update_trailing_stops"):
                    orchestrator._on_bar("SPY", pd.Series())
                    orchestrator._on_bar("SPY", pd.Series())

        orchestrator.order_executor.close_all_positions.assert_not_called()
        orchestrator.circuit_breaker.evaluate.assert_not_called()
        orchestrator.circuit_breaker.consume_trip.assert_not_called()
        # Alerted exactly once across two halted bars.
        assert orchestrator.alert_manager.circuit_breaker_triggered \
            .call_count == 1
        assert orchestrator._cb_events_this_session == 1

    def test_regime_distribution_tracked(self, orchestrator):
        self._setup_bar_mocks(orchestrator, regime_label="low_vol")

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_check_weekly_retrain"):
                orchestrator._on_bar("SPY", pd.Series())
                orchestrator._on_bar("SPY", pd.Series())

        assert orchestrator._regime_distribution.get("low_vol", 0) == 2


# ---------------------------------------------------------------------------
# TestTrailingStops
# ---------------------------------------------------------------------------

class TestTrailingStops:
    def test_skips_unconfirmed_regime(self, orchestrator):
        regime = _make_regime(confirmed=False)
        orchestrator.tracker = MagicMock()
        orchestrator.order_executor = MagicMock()

        orchestrator._update_trailing_stops(regime)

        orchestrator.tracker.get_all_positions.assert_not_called()

    def test_skips_uncertainty_regime(self, orchestrator):
        regime = _make_regime(label="uncertainty_high", confirmed=True)
        orchestrator.tracker = MagicMock()
        orchestrator.order_executor = MagicMock()

        orchestrator._update_trailing_stops(regime)

        orchestrator.tracker.get_all_positions.assert_not_called()

    def test_low_vol_uses_2x_atr(self, orchestrator):
        regime = _make_regime(label="low_vol", confirmed=True)
        bars = _make_bars(30)

        pos = MagicMock()
        pos.symbol = "SPY"
        pos.stop_loss = 1.0  # very low → new stop will be higher → tighten

        orchestrator.tracker = MagicMock()
        orchestrator.tracker.get_all_positions.return_value = [pos]
        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = bars
        orchestrator.order_executor = MagicMock()
        orchestrator.order_executor.modify_stop.return_value = True

        orchestrator._update_trailing_stops(regime)

        orchestrator.order_executor.modify_stop.assert_called_once()
        new_stop = orchestrator.order_executor.modify_stop.call_args[0][1]
        # Verify new_stop is above old stop (1.0) — i.e., tightened
        assert new_stop > 1.0

    def test_high_vol_uses_4x_atr(self, orchestrator):
        regime_high = _make_regime(label="high_vol", confirmed=True)
        regime_low = _make_regime(label="low_vol", confirmed=True)
        bars = _make_bars(30)

        def _run(regime):
            pos = MagicMock()
            pos.symbol = "SPY"
            pos.stop_loss = 1.0
            orchestrator.tracker = MagicMock()
            orchestrator.tracker.get_all_positions.return_value = [pos]
            orchestrator.market_data = MagicMock()
            orchestrator.market_data.get_latest_bars.return_value = bars
            oe = MagicMock()
            oe.modify_stop.return_value = True
            orchestrator.order_executor = oe
            orchestrator._update_trailing_stops(regime)
            return oe.modify_stop.call_args[0][1]

        stop_high = _run(regime_high)
        stop_low = _run(regime_low)
        # High-vol uses 4× ATR → wider buffer → lower absolute stop price
        assert stop_high < stop_low

    def test_stop_never_widened(self, orchestrator):
        regime = _make_regime(label="low_vol", confirmed=True)
        bars = _make_bars(30)

        pos = MagicMock()
        pos.symbol = "SPY"
        pos.stop_loss = 999_999.0  # already very tight — new calc will be lower

        orchestrator.tracker = MagicMock()
        orchestrator.tracker.get_all_positions.return_value = [pos]
        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = bars
        orchestrator.order_executor = MagicMock()

        orchestrator._update_trailing_stops(regime)

        orchestrator.order_executor.modify_stop.assert_not_called()


# ---------------------------------------------------------------------------
# TestBackgroundRetrain
# ---------------------------------------------------------------------------

class TestBackgroundRetrain:
    def test_retrain_not_triggered_twice_same_day(self, orchestrator):
        today = datetime.now().date()
        orchestrator._last_retrain_date = today
        orchestrator._retrain_day = today.strftime("%A")

        with patch.object(orchestrator, "_retrain_background") as mock_bg:
            orchestrator._check_weekly_retrain()

        mock_bg.assert_not_called()

    def test_retrain_triggered_on_correct_day(self, orchestrator):
        today = datetime.now().date()
        orchestrator._retrain_day = today.strftime("%A")
        orchestrator._last_retrain_date = None

        with patch("threading.Thread") as mock_thread_cls:
            mock_thread = MagicMock()
            mock_thread_cls.return_value = mock_thread
            orchestrator._check_weekly_retrain()

        mock_thread.start.assert_called_once()
        assert orchestrator._last_retrain_date == today

    def test_retrain_rejected_if_new_bic_worse(self, orchestrator):
        old_hmm = MagicMock()
        old_hmm.bic = 1000.0
        orchestrator.hmm = old_hmm

        new_hmm = MagicMock()
        new_hmm.bic = 1200.0  # > 1000 * 1.05 = 1050 → reject

        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = _make_bars()
        orchestrator.feature_engineer = MagicMock()
        orchestrator.feature_engineer.compute_features.return_value = MagicMock()

        with patch("core.hmm_engine.HMMEngine", return_value=new_hmm):
            orchestrator._retrain_background()

        assert orchestrator.hmm is old_hmm

    def test_retrain_accepted_if_new_bic_within_threshold(self, orchestrator, tmp_path):
        old_hmm = MagicMock()
        old_hmm.bic = 1000.0
        orchestrator.hmm = old_hmm

        new_hmm = MagicMock()
        new_hmm.bic = 990.0  # < 1000 * 1.05 = 1050 → accept
        new_hmm.regime_info = {}

        orchestrator._model_path = str(tmp_path / "hmm_model.pkl")
        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = _make_bars()
        orchestrator.feature_engineer = MagicMock()
        orchestrator.feature_engineer.compute_features.return_value = MagicMock()
        orchestrator.strategy = MagicMock()

        with patch("core.hmm_engine.HMMEngine", return_value=new_hmm):
            orchestrator._retrain_background()

        assert orchestrator.hmm is new_hmm


# ---------------------------------------------------------------------------
# TestShutdown
# ---------------------------------------------------------------------------

class TestShutdown:
    def test_shutdown_sets_flag(self, orchestrator):
        orchestrator.dashboard = None
        orchestrator.market_data = None
        orchestrator.tracker = None
        orchestrator.order_executor = None

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_print_session_summary"):
                orchestrator.shutdown()

        assert orchestrator._shutdown_requested is True

    def test_shutdown_idempotent(self, orchestrator):
        """
        REWRITTEN FOR THE D8-A RETRY CORRECTION. Idempotency is now keyed on
        COMPLETION, not on the admission flag: forging
        `_shutdown_requested = True` no longer means "already shut down",
        because a refused shutdown leaves exactly that state and must stay
        retryable. A COMPLETED shutdown is still a no-op: the second call
        tears nothing down again and finalizes nothing again.
        """
        orchestrator.dashboard = MagicMock()
        orchestrator.market_data = None
        orchestrator.tracker = None

        with patch.object(orchestrator, "_save_snapshot") as snap, \
                patch.object(orchestrator, "_print_session_summary") as summ:
            orchestrator.shutdown()
            orchestrator.shutdown()

        orchestrator.dashboard.stop.assert_called_once()
        snap.assert_called_once()
        summ.assert_called_once()
        assert orchestrator._shutdown_requested is True

    def test_shutdown_does_not_close_positions(self, orchestrator):
        orchestrator.dashboard = None
        orchestrator.market_data = None
        orchestrator.tracker = None
        orchestrator.order_executor = MagicMock()
        orchestrator.order_executor.cancel_all_orders.return_value = 0

        with patch.object(orchestrator, "_save_snapshot"):
            with patch.object(orchestrator, "_print_session_summary"):
                orchestrator.shutdown()

        orchestrator.order_executor.close_all_positions.assert_not_called()

    @pytest.mark.parametrize("dry_run", [False, True])
    def test_shutdown_cancels_pending_orders(self, orchestrator, caplog,
                                             dry_run):
        """
        INVERTED, NOT DELETED (D8-A containment). Shutdown used to call the
        executor's unjournalled bulk cancel and log its count. It now makes
        NO executor or broker mutation call at all, logs no cancellation
        count, and says plainly what it did not do.
        """
        orchestrator.dashboard = None
        orchestrator.market_data = None
        orchestrator.tracker = None
        orchestrator._dry_run = dry_run
        orchestrator.order_executor = MagicMock()
        orchestrator.order_executor.cancel_all_orders.return_value = 3

        with patch.object(orchestrator, "_save_snapshot"), \
                patch.object(orchestrator, "_print_session_summary"), \
                caplog.at_level("INFO"):
            orchestrator.shutdown()

        for name in ("cancel_all_orders", "cancel_all", "cancel_order",
                     "cancel_order_by_id", "close_all_positions",
                     "close_position", "liquidate_all"):
            getattr(orchestrator.order_executor, name).assert_not_called()
        assert "Cancelled" not in caplog.text
        assert "pending orders on shutdown" not in caplog.text
        if dry_run:
            assert "[DRY RUN] Shutdown performed no broker cancellation" \
                in caplog.text
            assert "was not checked" in caplog.text
            assert "SHUTDOWN: automatic broker cancellation" not in caplog.text
        else:
            warn = [r for r in caplog.records
                    if "SHUTDOWN: automatic broker cancellation was NOT "
                       "performed" in r.getMessage()]
            assert len(warn) == 1 and warn[0].levelname == "WARNING"
            text = warn[0].getMessage()
            for phrase in ("may remain at the broker", "may fill after "
                           "shutdown", "positions were not closed",
                           "Check broker orders and positions separately",
                           "D8 remains OPEN"):
                assert phrase in text, phrase

    def test_shutdown_saves_snapshot(self, orchestrator):
        orchestrator.dashboard = None
        orchestrator.market_data = None
        orchestrator.tracker = None
        orchestrator.order_executor = None

        with patch.object(orchestrator, "_save_snapshot") as mock_save:
            with patch.object(orchestrator, "_print_session_summary"):
                orchestrator.shutdown()

        mock_save.assert_called_once()


# ---------------------------------------------------------------------------
# L2-A: the mutation runtime never closes under a live risk-off worker
# ---------------------------------------------------------------------------

class _ControlledWorker:
    """A risk-off worker double whose stop() answers are scripted."""

    def __init__(self, results, events, *, start_exc=None):
        self.results = list(results)
        self.events = events
        self.start_exc = start_exc
        self.stop_timeouts = []

    def start(self):
        self.events.append("start")
        if self.start_exc is not None:
            raise self.start_exc

    def stop(self, timeout):
        self.events.append("stop")
        self.stop_timeouts.append(timeout)
        r = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        if isinstance(r, BaseException):
            raise r
        return r

    def nudge(self):
        return False


def _runtime_recording(events):
    runtime = _safe_runtime_double()
    runtime.close.side_effect = lambda: events.append("close")
    return runtime


def _quiet_shutdown(orc):
    orc.dashboard = None
    orc.market_data = None
    orc.tracker = None
    orc.order_executor = MagicMock()
    orc.order_executor.cancel_all_orders.return_value = 0


class TestRiskWorkerRuntimeCloseBarrier:

    def test_quiescent_worker_stops_before_runtime_closes(self, orchestrator):
        from core.orchestrator import RISK_WORKER_STOP_TIMEOUT_SECONDS
        from core.risk_off_worker import WorkerStopResult
        events = []
        orchestrator._risk_worker = _ControlledWorker(
            [WorkerStopResult.QUIESCENT], events)
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        _quiet_shutdown(orchestrator)
        with patch.object(orchestrator, "_save_snapshot") as save, \
                patch.object(orchestrator, "_print_session_summary"):
            orchestrator.shutdown()
        assert events == ["stop", "stop", "close"]
        assert runtime.close.call_count == 1
        assert orchestrator._mutation_runtime is None
        # PROPOSAL PR-4: a stand-in runtime is NEVER D8-capable; the pass
        # is explicitly not applicable (no swallowed-error P4).
        from core.d8_shutdown import D8PassPhase
        assert orchestrator._d8_pass_state is D8PassPhase.P6_NOT_APPLICABLE
        assert orchestrator._d8_pass_detail == "no D8-capable runtime"
        assert orchestrator._risk_worker.stop_timeouts == [
            RISK_WORKER_STOP_TIMEOUT_SECONDS] * 2
        save.assert_called_once()

    def test_not_quiescent_worker_fails_shutdown_and_keeps_runtime(
            self, orchestrator, caplog):
        from core.orchestrator import WorkerNotQuiescentError
        from core.risk_off_worker import WorkerStopResult
        events = []
        orchestrator._risk_worker = _ControlledWorker(
            [WorkerStopResult.NOT_QUIESCENT], events)
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        _quiet_shutdown(orchestrator)
        with patch.object(orchestrator, "_save_snapshot"), \
                patch.object(orchestrator, "_print_session_summary"), \
                caplog.at_level("WARNING"):
            with pytest.raises(WorkerNotQuiescentError):
                orchestrator.shutdown()
        assert runtime.close.call_count == 0
        assert "close" not in events
        assert orchestrator._mutation_runtime is runtime
        # D8-A: shutdown sends no cancellation even while the journal is
        # still open; the operator warning was still emitted.
        orchestrator.order_executor.cancel_all_orders.assert_not_called()
        assert "SHUTDOWN: automatic broker cancellation was NOT performed" \
            in caplog.text
        assert "System offline" not in caplog.text
        assert any(r.levelname == "CRITICAL" for r in caplog.records)

    @pytest.mark.parametrize("answer", [None, True, "quiescent", 1,
                                        "NOT_QUIESCENT"])
    def test_anything_but_quiescent_refuses_close(self, orchestrator,
                                                  answer):
        from core.orchestrator import WorkerNotQuiescentError
        events = []
        orchestrator._risk_worker = _ControlledWorker([answer], events)
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        with pytest.raises(WorkerNotQuiescentError):
            orchestrator._release_mutation_runtime()
        assert runtime.close.call_count == 0

    def test_failing_stop_refuses_close(self, orchestrator):
        from core.orchestrator import WorkerNotQuiescentError
        events = []
        orchestrator._risk_worker = _ControlledWorker(
            [OSError("stop blew up")], events)
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        with pytest.raises(WorkerNotQuiescentError):
            orchestrator._release_mutation_runtime()
        assert runtime.close.call_count == 0

    def test_close_proceeds_once_the_worker_becomes_quiescent(
            self, orchestrator):
        from core.orchestrator import WorkerNotQuiescentError
        from core.risk_off_worker import WorkerStopResult
        events = []
        orchestrator._risk_worker = _ControlledWorker(
            [WorkerStopResult.NOT_QUIESCENT, WorkerStopResult.QUIESCENT],
            events)
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        with pytest.raises(WorkerNotQuiescentError):
            orchestrator._release_mutation_runtime()
        assert runtime.close.call_count == 0
        orchestrator._release_mutation_runtime()
        assert events == ["stop", "stop", "close"]
        assert runtime.close.call_count == 1

    def test_no_worker_releases_normally(self, orchestrator):
        events = []
        orchestrator._risk_worker = None
        runtime = orchestrator._mutation_runtime = _runtime_recording(events)
        orchestrator._release_mutation_runtime()
        assert runtime.close.call_count == 1


class TestLiquidationPolicyDeclarationFailure:
    """
    CIRCUIT-BREAKER L2-C: a failing liquidation-policy declaration fails
    startup closed, through the SAME cleanup every startup failure uses.
    """

    @staticmethod
    def _refusal():
        from core.liquidation_permit import (
            LiquidationAuthorizationError, LiquidationRefusal)
        return LiquidationAuthorizationError(
            "pre-declared by another holder",
            refusal=LiquidationRefusal.POLICY_ALREADY_DECLARED)

    def _run(self, orchestrator, runtime, components):
        stack = TestStartup()._patch_startup(orchestrator)
        with stack, patch("core.orchestrator.bootstrap_mutation_runtime",
                          return_value=runtime), \
                patch.object(orchestrator, "_startup_components",
                             components):
            orchestrator._startup()

    def test_declaration_failure_fails_closed_and_releases(self,
                                                          orchestrator):
        events = []
        exc = self._refusal()
        runtime = _runtime_recording(events)
        runtime.liquidation_authorizer.declare_execution_policy \
            .side_effect = exc
        components = MagicMock(
            side_effect=AssertionError("components must not start"))
        with pytest.raises(type(exc)) as info:
            self._run(orchestrator, runtime, components)
        assert info.value is exc, "the declaration failure is the one raised"
        components.assert_not_called()
        assert orchestrator._components_initialized is False
        assert events == ["close"]
        assert runtime.close.call_count == 1
        assert orchestrator._mutation_runtime is None
        runtime.liquidation_authorizer.declare_execution_policy \
            .assert_called_once_with(dry_run=orchestrator._dry_run)

    def test_non_quiescent_worker_still_blocks_the_release(self,
                                                           orchestrator):
        from core.orchestrator import WorkerNotQuiescentError
        from core.risk_off_worker import WorkerStopResult
        events = []
        exc = self._refusal()
        runtime = _runtime_recording(events)
        runtime.liquidation_authorizer.declare_execution_policy \
            .side_effect = exc
        orchestrator._risk_worker = _ControlledWorker(
            [WorkerStopResult.NOT_QUIESCENT], events)
        components = MagicMock()
        with pytest.raises(WorkerNotQuiescentError) as info:
            self._run(orchestrator, runtime, components)
        components.assert_not_called()
        assert events == ["stop"], "the runtime must NOT be closed"
        assert runtime.close.call_count == 0
        assert orchestrator._mutation_runtime is runtime
        assert info.value.__context__ is exc, \
            "the declaration failure rides along, not replaced"

    def test_a_real_predeclared_runtime_refuses_startup(self, orchestrator,
                                                        tmp_path):
        from core.liquidation_permit import (
            LiquidationAuthorizationError, LiquidationRefusal)
        from core.mutation_journal import JournalMode
        from core.mutation_journal_session import open_journal_session
        from core.mutation_runtime import MutationRuntime
        # F17 K1 (reviewed fixture correction): production bootstrap only
        # ever yields a RESUMED session, so the journal is created, closed
        # and RESUMED -- an empty acknowledged history K1 admits -- and the
        # node still reaches and pins the declaration failure. A CREATED
        # session's `replay` is None, which K1 refuses.
        journal_path = str(tmp_path / "mj" / "j.jsonl")
        open_journal_session(
            mode=JournalMode.PAPER, account_id="acct-orc-l2c",
            base=str(tmp_path), path=journal_path,
            allow_create=True).close()
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id="acct-orc-l2c",
            base=str(tmp_path), path=journal_path, allow_create=False)
        assert session.replay is not None
        assert session.replay.acknowledged == ()
        runtime = MutationRuntime(session=session)
        runtime.liquidation_authorizer.declare_execution_policy(dry_run=False)
        orchestrator._dry_run = True
        components = MagicMock()
        with pytest.raises(LiquidationAuthorizationError) as info:
            self._run(orchestrator, runtime, components)
        assert info.value.refusal is LiquidationRefusal.POLICY_ALREADY_DECLARED
        components.assert_not_called()
        assert orchestrator._mutation_runtime is None
        assert runtime.liquidation_authorizer.closed is True
        assert session.writer.state.value == "closed"


class TestBusyLiquidationRelease:
    """
    CIRCUIT-BREAKER L2-D2B: a runtime whose protected liquidation is still
    in flight is never closed or forgotten by the release path. Uses a REAL
    composed runtime over a temporary journal and a strict fake adapter; no
    broker is contacted and nothing in production calls `execute`.
    """

    @staticmethod
    def _armed_runtime(tmp_path, on_call):
        from core.alpaca_client import AlpacaClient
        from core.liquidation_boundary import issue_paper_liquidation_adapter
        from core.mutation_runtime import MutationRuntime
        from tests.test_liquidation_permit import (
            ACCOUNT,
            accept_trip,
            open_session,
        )

        class StrictClient:
            def __init__(self):
                self.calls = 0

            def liquidate_all(self):
                self.calls += 1
                on_call()
                return ()

        session = open_session(tmp_path)
        client = StrictClient()
        # TEST-ONLY: a genuine AlpacaClient (no __init__, no network) whose
        # instance-level `liquidate_all` is the strict fake.
        genuine = AlpacaClient.__new__(AlpacaClient)
        genuine._paper = True
        genuine._account_id = ACCOUNT
        genuine.liquidate_all = client.liquidate_all
        rt = MutationRuntime(
            session=session,
            liquidation_adapter=issue_paper_liquidation_adapter(genuine))
        rt.liquidation_authorizer.declare_execution_policy(dry_run=False)
        accept_trip(rt, tmp_path)
        return rt, client

    @staticmethod
    def _owner(runtime):
        orc = object.__new__(Orchestrator)
        orc._mutation_runtime = runtime
        orc._risk_worker = None
        return orc

    def test_busy_release_refuses_keeps_the_runtime_then_closes_it(
            self, tmp_path):
        from core.liquidation_boundary import LiquidationRuntimeBusyError
        entered, release = threading.Event(), threading.Event()

        def on_call():
            entered.set()
            assert release.wait(10)

        rt, client = self._armed_runtime(tmp_path, on_call)
        cap = rt.liquidation_authorizer.issue_capability()
        done, errors = [], []

        def run():
            try:
                done.append(rt.liquidation_boundary.execute(capability=cap))
            except BaseException as exc:            # pragma: no cover
                errors.append(exc)

        worker = threading.Thread(target=run)
        worker.start()
        assert entered.wait(10)
        orc = self._owner(rt)
        try:
            with pytest.raises(LiquidationRuntimeBusyError):
                orc._release_mutation_runtime()
            assert orc._mutation_runtime is rt, "the runtime was forgotten"
            assert rt.session.writer.state.value == "ready"
            assert rt.liquidation_authorizer.closed is False
            assert rt._liquidation_lifecycle.active == 1
        finally:
            release.set()
            worker.join(10)
        assert not worker.is_alive() and errors == [] and len(done) == 1
        assert client.calls == 1
        orc._release_mutation_runtime()             # now quiescent
        assert orc._mutation_runtime is None
        assert rt.session.writer.state.value == "closed"

    def test_busy_refusal_during_startup_cleanup_keeps_the_original_cause(
            self, orchestrator):
        from core.liquidation_boundary import LiquidationRuntimeBusyError
        events = []
        runtime = _runtime_recording(events)
        runtime.close.side_effect = LiquidationRuntimeBusyError("busy")
        original = RuntimeError("component construction exploded")

        def boom():
            raise original

        stack = TestStartup()._patch_startup(orchestrator)
        with stack, patch("core.orchestrator.bootstrap_mutation_runtime",
                          return_value=runtime), \
                patch.object(orchestrator, "_startup_components", boom):
            with pytest.raises(LiquidationRuntimeBusyError) as info:
                orchestrator._startup()
        assert info.value.__context__ is original
        assert orchestrator._mutation_runtime is runtime
        assert runtime.close.call_count == 1

    def test_an_ordinary_close_failure_is_still_logged_and_forgotten(
            self, orchestrator):
        runtime = MagicMock()
        runtime.close.side_effect = OSError("disk went away")
        orchestrator._mutation_runtime = runtime
        orchestrator._risk_worker = None
        orchestrator._release_mutation_runtime()       # unchanged: no raise
        assert orchestrator._mutation_runtime is None

    def test_a_quiescent_release_is_unchanged(self, tmp_path):
        rt, _ = self._armed_runtime(tmp_path, lambda: None)
        orc = self._owner(rt)
        orc._release_mutation_runtime()
        assert orc._mutation_runtime is None
        assert rt.session.writer.state.value == "closed"

    def test_a_live_risk_worker_still_refuses_first(self, tmp_path):
        from core.orchestrator import WorkerNotQuiescentError
        from core.risk_off_worker import WorkerStopResult
        rt, _ = self._armed_runtime(tmp_path, lambda: None)
        orc = self._owner(rt)
        events = []
        orc._risk_worker = _ControlledWorker(
            [WorkerStopResult.NOT_QUIESCENT], events)
        try:
            with pytest.raises(WorkerNotQuiescentError):
                orc._release_mutation_runtime()
            assert orc._mutation_runtime is rt
            assert rt.session.writer.state.value == "ready"
        finally:
            orc._risk_worker = None
            orc._release_mutation_runtime()
        assert rt.session.writer.state.value == "closed"


class TestRiskWorkerStartupCleanup:
    """Startup-failure paths run through the real `_startup`."""

    def _run(self, orchestrator, worker, runtime, **patches):
        stack = TestStartup()._patch_startup(orchestrator)
        with stack, patch("core.orchestrator.bootstrap_mutation_runtime",
                          return_value=runtime), \
                patch("core.risk_off_worker.RiskOffWorker",
                      lambda **_kw: worker):
            orchestrator._startup()

    def test_start_failure_before_alive_closes_after_stop(self,
                                                          orchestrator):
        from core.risk_off_worker import WorkerStopResult
        orchestrator._dry_run = True
        events = []
        worker = _ControlledWorker([WorkerStopResult.QUIESCENT], events,
                                   start_exc=OSError("no thread"))
        runtime = _runtime_recording(events)
        with pytest.raises(RuntimeError, match="risk-off worker failed"):
            self._run(orchestrator, worker, runtime)
        assert events == ["start", "stop", "close"]
        assert runtime.close.call_count == 1
        assert orchestrator._mutation_runtime is None

    def test_start_failure_with_live_thread_keeps_runtime_open(
            self, orchestrator):
        from core.orchestrator import WorkerNotQuiescentError
        from core.risk_off_worker import WorkerStopResult
        orchestrator._dry_run = True
        events = []
        worker = _ControlledWorker([WorkerStopResult.NOT_QUIESCENT], events,
                                   start_exc=OSError("half started"))
        runtime = _runtime_recording(events)
        with pytest.raises(WorkerNotQuiescentError) as info:
            self._run(orchestrator, worker, runtime)
        assert runtime.close.call_count == 0
        assert orchestrator._mutation_runtime is runtime
        # the original startup failure is preserved, not replaced silently
        assert isinstance(info.value.__context__, RuntimeError)
        assert "risk-off worker failed" in str(info.value.__context__)

    def test_failure_before_worker_start_closes_normally(self, orchestrator):
        """Partial startup: the real worker was built but never started."""
        orchestrator._dry_run = True
        events = []
        runtime = _runtime_recording(events)
        stack = TestStartup()._patch_startup(orchestrator)
        with stack, patch("core.orchestrator.bootstrap_mutation_runtime",
                          return_value=runtime), \
                patch.object(orchestrator, "_restore_snapshot",
                             side_effect=ValueError("bad snapshot")):
            with pytest.raises(ValueError, match="bad snapshot"):
                orchestrator._startup()
        assert runtime.close.call_count == 1
        worker = orchestrator._risk_worker
        assert worker is not None and worker._thread is None
        assert worker.nudge() is False


# ---------------------------------------------------------------------------
# TestLoadOrTrainHMM
# ---------------------------------------------------------------------------

class TestLoadOrTrainHMM:
    def test_trains_from_scratch_if_no_model_file(self, orchestrator, tmp_path):
        orchestrator._model_path = str(tmp_path / "nonexistent.pkl")
        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = _make_bars()
        orchestrator.feature_engineer = MagicMock()
        orchestrator.feature_engineer.compute_features.return_value = MagicMock()

        mock_hmm = MagicMock()

        with patch("core.hmm_engine.HMMEngine", return_value=mock_hmm):
            result = orchestrator._load_or_train_hmm()

        mock_hmm.fit.assert_called_once()
        assert result is mock_hmm

    def test_loads_fresh_model_without_retraining(self, orchestrator, tmp_path):
        model_file = tmp_path / "hmm_model.pkl"
        model_file.write_bytes(b"fake")
        # Set mtime to NOW so age = 0 days
        os.utime(model_file, None)

        orchestrator._model_path = str(model_file)
        orchestrator._model_max_age_days = 7

        mock_hmm = MagicMock()

        with patch("core.hmm_engine.HMMEngine", return_value=mock_hmm):
            result = orchestrator._load_or_train_hmm()

        mock_hmm.load.assert_called_once()
        mock_hmm.fit.assert_not_called()
        assert result is mock_hmm

    def test_retrains_stale_model(self, orchestrator, tmp_path):
        model_file = tmp_path / "hmm_model.pkl"
        model_file.write_bytes(b"old")
        # Set mtime to 30 days ago
        old_mtime = time.time() - 30 * 86400
        os.utime(model_file, (old_mtime, old_mtime))

        orchestrator._model_path = str(model_file)
        orchestrator._model_max_age_days = 7

        orchestrator.market_data = MagicMock()
        orchestrator.market_data.get_latest_bars.return_value = _make_bars()
        orchestrator.feature_engineer = MagicMock()
        orchestrator.feature_engineer.compute_features.return_value = MagicMock()

        mock_hmm = MagicMock()

        with patch("core.hmm_engine.HMMEngine", return_value=mock_hmm):
            result = orchestrator._load_or_train_hmm()

        mock_hmm.fit.assert_called_once()
        assert result is mock_hmm


# ---------------------------------------------------------------------------
# TestPrintStatus
# ---------------------------------------------------------------------------

class TestPrintStatus:
    def test_print_status_no_snapshot_does_not_raise(self, orchestrator, tmp_path):
        orchestrator._snapshot_path = str(tmp_path / "nonexistent.json")
        orchestrator.print_status()  # must not raise

    def test_print_status_with_snapshot(self, orchestrator, tmp_path):
        snap_path = tmp_path / "state_snapshot.json"
        orchestrator._snapshot_path = str(snap_path)

        snap = {
            "snapshot_time": datetime.now().isoformat(),
            "session_id": "test-123",
            "current_regime": "low_vol",
            "regime_confidence": 0.85,
            "circuit_breaker_status": "clear",
            "session_start_equity": 100_000.0,
            "peak_equity": 105_000.0,
            "trades_today": 3,
            "weekly_pnl": 500.0,
            "weekly_pnl_pct": 0.005,
            "last_bar_time": "",
            "hmm_model_path": "models/hmm_model.pkl",
            "positions_at_close": {},
        }
        snap_path.write_text(json.dumps(snap))

        orchestrator.print_status()  # must not raise


# ---------------------------------------------------------------------------
# TestUnhandledException
# ---------------------------------------------------------------------------

class TestUnhandledException:
    def test_unhandled_exception_saves_snapshot_and_exits(self, orchestrator):
        with patch.object(orchestrator, "_save_snapshot") as mock_save:
            with patch.object(orchestrator, "shutdown") as mock_shutdown:
                with pytest.raises(SystemExit):
                    orchestrator._handle_unhandled_exception(
                        ValueError("boom"), context="test"
                    )

        mock_save.assert_called_once()
        mock_shutdown.assert_called_once()
