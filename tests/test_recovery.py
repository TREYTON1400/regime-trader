"""
tests/test_recovery.py

State recovery and restart resilience tests.
Verifies Orchestrator handles snapshot restore, corrupt data,
and new-day resets correctly.
No real broker connections — all mocked.
"""
from __future__ import annotations

import inspect
import json
import os
import stat
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from core.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def base_config(tmp_path):
    """Full config with tmp_path for all file-system paths."""
    return {
        "broker": {
            "paper_trading": True,
            "symbols": ["SPY"],
            "timeframe": "1Day",
        },
        "hmm": {
            "n_candidates": [3],
            "n_init": 1,
            "covariance_type": "diag",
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
            "min_position_dollars": 100.0,
            "max_spread_pct": 0.005,
            "duplicate_window_seconds": 60.0,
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
            "initial_capital": 100_000,
            "train_window": 252,
            "test_window": 126,
            "step_size": 126,
            "risk_free_rate": 0.045,
        },
        "monitoring": {
            "log_dir": str(tmp_path / "logs") + "/",
            "log_max_bytes": 1_048_576,
            "log_backup_count": 3,
            "alert_console": False,
            "alert_email_enabled": False,
            "alert_webhook_enabled": False,
            "dashboard_refresh_seconds": 60,
            "alert_rate_limit_minutes": 1,
        },
        "system": {
            "model_max_age_days": 7,
            "state_snapshot_path": str(tmp_path / "state_snapshot.json"),
            "model_save_path": str(tmp_path / "hmm_model.pkl"),
            "bar_timeframe": "1Day",
            "retrain_day": "Monday",
            "pid_file": str(tmp_path / "regime_trader.pid"),
            "dry_run": True,
            "max_bars_without_data": 3,
        },
    }


@pytest.fixture()
def valid_snapshot(base_config, tmp_path):
    """Write a valid 13-field snapshot to the configured path and return it."""
    snapshot = {
        "current_regime": "low_vol",
        "regime_confidence": 0.82,
        "hmm_model_path": str(tmp_path / "hmm_model.pkl"),
        "last_bar_time": datetime.now().isoformat(),
        "session_start_equity": 100_000.0,
        "peak_equity": 102_500.0,
        "circuit_breaker_status": "clear",
        "trades_today": 3,
        "weekly_pnl": 1_200.0,
        "weekly_pnl_pct": 0.012,
        "positions_at_close": {
            "SPY": {"qty": 22, "entry_price": 450.0, "stop_loss": 441.0}
        },
        "session_id": "prev-session-abc123",
        "snapshot_time": datetime.now().isoformat(),
    }
    Path(base_config["system"]["state_snapshot_path"]).write_text(
        json.dumps(snapshot)
    )
    return snapshot


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_REQUIRED_SNAPSHOT_KEYS = frozenset({
    "current_regime",
    "regime_confidence",
    "hmm_model_path",
    "last_bar_time",
    "session_start_equity",
    "peak_equity",
    "circuit_breaker_status",
    "trades_today",
    "weekly_pnl",
    "weekly_pnl_pct",
    "positions_at_close",
    "session_id",
    "snapshot_time",
})


def _mocked_orchestrator_for_shutdown(base_config, session_id="test-shutdown"):
    """
    Return an Orchestrator with all subsystems set to None (or minimal mocks)
    so that shutdown() only exercises snapshot-writing and flag-setting.
    """
    orch = Orchestrator(config=base_config, session_id=session_id)
    orch.tracker = None
    orch.circuit_breaker = None
    orch.market_data = None
    orch.order_executor = None
    orch.dashboard = None
    return orch


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSnapshotOnShutdown:
    def test_snapshot_saved_on_shutdown(self, base_config):
        """shutdown() must write a snapshot file with all 13 required fields."""
        orch = _mocked_orchestrator_for_shutdown(base_config, session_id="test-shutdown")

        with patch.object(orch, "_print_session_summary"):
            orch.shutdown()

        snap_path = Path(base_config["system"]["state_snapshot_path"])
        assert snap_path.exists(), "Snapshot file must exist after shutdown()"

        data = json.loads(snap_path.read_text())
        assert _REQUIRED_SNAPSHOT_KEYS.issubset(data.keys()), (
            f"Missing keys: {_REQUIRED_SNAPSHOT_KEYS - data.keys()}"
        )

    def test_snapshot_has_all_thirteen_fields(self, base_config):
        """Explicitly assert every one of the 13 required fields is present."""
        orch = _mocked_orchestrator_for_shutdown(base_config, session_id="test-13-fields")

        with patch.object(orch, "_print_session_summary"):
            orch.shutdown()

        snap_path = Path(base_config["system"]["state_snapshot_path"])
        data = json.loads(snap_path.read_text())

        for key in _REQUIRED_SNAPSHOT_KEYS:
            assert key in data, f"Required snapshot key missing: '{key}'"


class TestSnapshotRestore:
    def test_snapshot_restored_same_day(self, base_config, valid_snapshot):
        """Same-day restore: regime label, confidence, and trade count all come back."""
        orch = Orchestrator(config=base_config, session_id="test-restore")
        orch._restore_snapshot()

        assert orch._current_regime_label == "low_vol"
        assert orch._current_regime_confidence == pytest.approx(0.82, abs=0.01)
        assert orch._trades_this_session == 3

    def test_snapshot_new_day_resets_trades(self, base_config, tmp_path):
        """On a new calendar day trades_today must reset to 0; regime is preserved."""
        yesterday_iso = (datetime.now() - timedelta(days=1)).isoformat()
        snapshot = {
            "current_regime": "low_vol",
            "regime_confidence": 0.75,
            "hmm_model_path": str(tmp_path / "hmm_model.pkl"),
            "last_bar_time": yesterday_iso,
            "session_start_equity": 100_000.0,
            "peak_equity": 101_000.0,
            "circuit_breaker_status": "clear",
            "trades_today": 12,
            "weekly_pnl": 500.0,
            "weekly_pnl_pct": 0.005,
            "positions_at_close": {},
            "session_id": "prev-session-yesterday",
            "snapshot_time": yesterday_iso,
        }
        Path(base_config["system"]["state_snapshot_path"]).write_text(
            json.dumps(snapshot)
        )

        orch = Orchestrator(config=base_config, session_id="test-new-day")
        orch._restore_snapshot()

        # Daily counter must be reset on a new day
        assert orch._trades_this_session == 0, (
            "trades_this_session must reset to 0 on a new calendar day"
        )
        # Regime label is cross-day state and must be preserved
        assert orch._current_regime_label == "low_vol", (
            "Regime label should be preserved across day boundaries"
        )

    def test_corrupt_snapshot_handled_gracefully(self, base_config, tmp_path):
        """A JSON-corrupt snapshot file must not raise; state stays at defaults."""
        Path(base_config["system"]["state_snapshot_path"]).write_text(
            "{ NOT VALID JSON }"
        )

        orch = Orchestrator(config=base_config, session_id="test-corrupt")
        orch._restore_snapshot()  # must not raise

        assert orch._current_regime_label == "", (
            "Corrupt snapshot: _current_regime_label must default to ''"
        )

    def test_missing_snapshot_handled_gracefully(self, base_config, tmp_path):
        """A missing snapshot file must not raise; state stays at defaults."""
        snap_path = Path(base_config["system"]["state_snapshot_path"])
        if snap_path.exists():
            snap_path.unlink()

        orch = Orchestrator(config=base_config, session_id="test-missing")
        orch._restore_snapshot()  # must not raise

        assert orch._current_regime_label == "", (
            "Missing snapshot: _current_regime_label must default to ''"
        )

    def test_session_id_preserved_across_restore(self, base_config, valid_snapshot):
        """
        The new session_id passed to the constructor must NOT be overwritten
        by the session_id stored in the snapshot file.
        """
        orch = Orchestrator(config=base_config, session_id="new-session-xyz")
        orch._restore_snapshot()

        assert orch.session_id == "new-session-xyz", (
            "Orchestrator.session_id must not be overwritten by the snapshot's session_id"
        )


class TestShutdownBehavior:
    def test_shutdown_idempotent(self, base_config):
        """Calling shutdown() twice must not raise; second call is a no-op."""
        orch = _mocked_orchestrator_for_shutdown(base_config, session_id="test-idempotent")

        with patch.object(orch, "_print_session_summary"):
            orch.shutdown()
            orch.shutdown()  # must not raise

        assert orch._shutdown_requested is True

    def test_dry_run_flag_respected(self, base_config):
        """When dry_run=True in config, _dry_run must be True after construction."""
        cfg = {**base_config}
        cfg["system"] = {**base_config["system"], "dry_run": True}

        orch = Orchestrator(config=cfg, session_id="test-dry-run")

        assert orch._dry_run is True, (
            "Orchestrator._dry_run must be True when config['system']['dry_run'] is True"
        )


class TestLockFileStartup:
    def test_lock_file_prevents_startup(self, base_config, tmp_path, monkeypatch):
        """
        If trading_halted.lock exists in the working directory, _startup()
        must raise RuntimeError mentioning 'trading_halted.lock'.
        """
        monkeypatch.chdir(tmp_path)
        (tmp_path / "trading_halted.lock").write_text("halted")

        orch = Orchestrator(config=base_config, session_id="test-lock")

        # Patch all I/O so the only thing that can raise is the lock-file check.
        # The lock-file check runs AFTER AlpacaClient is created and BEFORE
        # market-hours or any other subsystem, so we let Path() work normally
        # for the lock path but mock everything else.
        with (
            patch("core.alpaca_client.AlpacaClient"),
            patch("core.market_data.MarketData"),
            patch("core.feature_engineering.FeatureEngineer"),
            patch("core.risk_manager.RiskManager"),
            patch("core.risk_manager.CircuitBreaker"),
            patch("core.regime_strategies.RegimeStrategy"),
            patch("core.position_tracker.PositionTracker"),
            patch("core.order_executor.OrderExecutor"),
            patch("core.alerts.AlertManager"),
            patch("core.dashboard.TerminalDashboard"),
            patch.object(orch, "_load_or_train_hmm", return_value=MagicMock()),
            patch.object(orch, "_restore_snapshot"),
            patch.object(orch, "_check_market_hours"),
        ):
            with pytest.raises(RuntimeError, match="trading_halted.lock"):
                orch._startup()


# ---------------------------------------------------------------------------
# Snapshot permissions (umask-independent)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_SNAPSHOT = REPO_ROOT / "state_snapshot.json"


def _mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def _real_snapshot_fingerprint():
    """(exists, size, mtime_ns, mode) — never reads the contents."""
    if not REAL_SNAPSHOT.exists():
        return (False, None, None, None)
    st = os.stat(REAL_SNAPSHOT)
    return (True, st.st_size, st.st_mtime_ns, stat.S_IMODE(st.st_mode))


@pytest.fixture(autouse=True)
def _real_snapshot_must_not_change():
    """
    The live state_snapshot.json must never be written by these tests. Every
    test in this module redirects system.state_snapshot_path into tmp_path,
    but that is asserted rather than assumed.
    """
    before = _real_snapshot_fingerprint()
    yield
    assert _real_snapshot_fingerprint() == before, (
        "the real state_snapshot.json was modified by a test"
    )


def _snapshot_writer(base_config, tmp_path):
    """
    Orchestrator wired so _save_snapshot() is the only thing exercised.
    Snapshot path already points inside tmp_path via base_config.
    """
    orch = Orchestrator(config=base_config, session_id="test-perms")
    orch.tracker = None
    orch.circuit_breaker = None
    return orch


class TestSnapshotIsOwnerOnly:
    """
    A persisted snapshot must be 0o600 regardless of umask.

    _save_snapshot writes a same-directory temp with tmp_path.open("w"), which
    honours the umask (0o644 under the common 022), and Path.replace() carries
    that mode onto the destination. Without an explicit chmod the live snapshot
    silently became world-readable on the first write of any session — and it
    holds equity, peak equity, weekly PnL, and every open position with
    quantity, entry price and stop level.
    """

    def test_new_snapshot_is_600(self, base_config, tmp_path):
        orch = _snapshot_writer(base_config, tmp_path)
        orch._save_snapshot()
        snap = Path(base_config["system"]["state_snapshot_path"])
        assert snap.exists()
        assert _mode(snap) == 0o600, oct(_mode(snap))

    @pytest.mark.parametrize("umask_value", [0o000, 0o022, 0o002, 0o077])
    def test_600_under_any_umask(self, base_config, tmp_path, umask_value):
        orch = _snapshot_writer(base_config, tmp_path)
        previous = os.umask(umask_value)
        try:
            orch._save_snapshot()
        finally:
            os.umask(previous)
        snap = Path(base_config["system"]["state_snapshot_path"])
        assert _mode(snap) == 0o600, f"umask {oct(umask_value)} -> {oct(_mode(snap))}"

    def test_replacing_a_600_snapshot_stays_600(self, base_config, tmp_path):
        snap = Path(base_config["system"]["state_snapshot_path"])
        snap.write_text('{"old": true}', encoding="utf-8")
        os.chmod(snap, 0o600)
        _snapshot_writer(base_config, tmp_path)._save_snapshot()
        assert _mode(snap) == 0o600

    def test_replacing_a_644_snapshot_becomes_600(self, base_config, tmp_path):
        """The state the live file would have been left in without the fix."""
        snap = Path(base_config["system"]["state_snapshot_path"])
        snap.write_text('{"old": true}', encoding="utf-8")
        os.chmod(snap, 0o644)
        assert _mode(snap) == 0o644
        _snapshot_writer(base_config, tmp_path)._save_snapshot()
        assert _mode(snap) == 0o600, "a loose existing mode was preserved"

    def test_chmod_precedes_replace(self):
        """
        Static: hardening must happen on the temp, before the replacement.
        Doing it after leaves the destination briefly loose, and a chmod
        failure then arrives after the old snapshot is already gone.
        """
        src = inspect.getsource(Orchestrator._save_snapshot)
        assert "os.chmod(tmp_path" in src, "temp file is not hardened"
        assert src.index("os.chmod(tmp_path") < src.index("tmp_path.replace(snap_path)"), (
            "chmod must precede the replace"
        )
        from core.orchestrator import SNAPSHOT_MODE
        assert SNAPSHOT_MODE == 0o600

    def test_snapshot_data_round_trips(self, base_config, tmp_path):
        """Permission work must not disturb the payload."""
        orch = _snapshot_writer(base_config, tmp_path)
        orch._current_regime_label = "NEUTRAL"
        orch._current_regime_confidence = 0.61
        orch._save_snapshot()

        snap = Path(base_config["system"]["state_snapshot_path"])
        data = json.loads(snap.read_text(encoding="utf-8"))
        assert _REQUIRED_SNAPSHOT_KEYS.issubset(data.keys())
        assert data["current_regime"] == "NEUTRAL"
        assert data["regime_confidence"] == pytest.approx(0.61)
        assert data["session_id"] == "test-perms"
        assert _mode(snap) == 0o600


class TestSnapshotFailureSemantics:
    """
    _save_snapshot logs and swallows failures by design — losing a snapshot
    must not stop the trading loop. The previous snapshot must survive, and no
    temp file may be left behind.
    """

    @staticmethod
    def _existing(base_config):
        snap = Path(base_config["system"]["state_snapshot_path"])
        snap.write_text('{"previous": true}', encoding="utf-8")
        os.chmod(snap, 0o600)
        return snap, snap.read_bytes()

    def test_failed_serialization_preserves_previous(self, base_config, tmp_path):
        snap, before = self._existing(base_config)
        orch = _snapshot_writer(base_config, tmp_path)
        with patch("core.orchestrator.json.dump", side_effect=RuntimeError("boom")):
            orch._save_snapshot()          # must not raise

        assert snap.exists(), "previous snapshot was destroyed"
        assert snap.read_bytes() == before
        assert _mode(snap) == 0o600

    def test_failed_chmod_preserves_previous(self, base_config, tmp_path):
        snap, before = self._existing(base_config)
        orch = _snapshot_writer(base_config, tmp_path)
        with patch("core.orchestrator.os.chmod", side_effect=PermissionError("nope")):
            orch._save_snapshot()          # must not raise

        assert snap.exists(), "previous snapshot was destroyed"
        assert snap.read_bytes() == before, "previous snapshot was modified"
        assert _mode(snap) == 0o600

    def test_failed_replace_preserves_previous(self, base_config, tmp_path):
        snap, before = self._existing(base_config)
        orch = _snapshot_writer(base_config, tmp_path)
        with patch("pathlib.Path.replace", side_effect=OSError("cross-device")):
            orch._save_snapshot()          # must not raise

        assert snap.exists()
        assert snap.read_bytes() == before
        assert _mode(snap) == 0o600

    @pytest.mark.parametrize(
        "target, exc",
        [
            ("core.orchestrator.json.dump", RuntimeError("boom")),
            ("core.orchestrator.os.chmod", PermissionError("nope")),
            ("pathlib.Path.replace", OSError("cross-device")),
        ],
    )
    def test_failures_clean_up_temp(self, base_config, tmp_path, target, exc):
        self._existing(base_config)
        orch = _snapshot_writer(base_config, tmp_path)
        with patch(target, side_effect=exc):
            orch._save_snapshot()

        leftovers = list(Path(base_config["system"]["state_snapshot_path"]).parent.glob("*.tmp"))
        assert leftovers == [], f"temp left behind: {leftovers}"

    def test_success_leaves_no_temp(self, base_config, tmp_path):
        orch = _snapshot_writer(base_config, tmp_path)
        orch._save_snapshot()
        snap = Path(base_config["system"]["state_snapshot_path"])
        assert snap.exists()
        assert list(snap.parent.glob("*.tmp")) == []
