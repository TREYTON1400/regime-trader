"""tests/test_monitoring.py — Tests for TradeLogger, TerminalDashboard, AlertManager."""
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from datetime import datetime, timedelta

from core.logger import TradeLogger
from core.dashboard import TerminalDashboard, DashboardData
from core.alerts import AlertManager, AlertSeverity, AlertEvent, AlertEventType


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def _reset_trade_loggers() -> None:
    """
    Clear all handlers from the module-global 'regime_trader.*' loggers.

    TradeLogger uses logging.getLogger(f"regime_trader.{name}") and only
    adds a handler when none exist.  Because loggers are process-global
    singletons, a second test that creates a TradeLogger would reuse the
    handlers from the first test — which point to an already-deleted tmp_path.
    Clearing the handlers before each instantiation forces a fresh handler
    pointed at the new tmp_path.
    """
    import logging
    for name in ("main", "trades", "alerts", "regime"):
        lg = logging.getLogger(f"regime_trader.{name}")
        for h in list(lg.handlers):
            h.close()
            lg.removeHandler(h)


def _make_logger(tmp_path, session_id: str = "test") -> TradeLogger:
    _reset_trade_loggers()
    config = {
        "monitoring": {
            "log_dir": str(tmp_path),
            "log_level": "DEBUG",
            "log_max_bytes": 1_048_576,
            "log_backup_count": 5,
        }
    }
    return TradeLogger(config=config, session_id=session_id)


def _make_alerts(tmp_path) -> AlertManager:
    logger = _make_logger(tmp_path)
    config = {
        "monitoring": {
            "alert_rate_limit_minutes": 15,
            "alert_console": False,
            "alert_email_enabled": False,
            "alert_webhook_enabled": False,
        }
    }
    return AlertManager(config=config, logger=logger, session_id="test")


def _make_event(
    event_type: AlertEventType = AlertEventType.REGIME_CHANGE,
    severity: AlertSeverity = AlertSeverity.INFO,
    message: str = "test alert",
    bypasses_rate_limit: bool = False,
) -> AlertEvent:
    return AlertEvent(
        event_type=event_type,
        severity=severity,
        message=message,
        context={},
        bypasses_rate_limit=bypasses_rate_limit,
    )


# ---------------------------------------------------------------------------
# TradeLogger — file creation
# ---------------------------------------------------------------------------

class TestTradeLoggerFiles:

    def test_logger_creates_four_log_files(self, tmp_path):
        """Instantiating TradeLogger must create exactly four log files in log_dir."""
        _make_logger(tmp_path)
        expected = {"main.log", "trades.log", "alerts.log", "regime.log"}
        created = {p.name for p in tmp_path.iterdir() if p.suffix == ".log"}
        assert expected == created

    def test_log_entry_is_valid_json(self, tmp_path):
        """A log_error call must write a single valid JSON line to main.log."""
        logger = _make_logger(tmp_path)
        logger.log_error("something broke")
        log_path = tmp_path / "main.log"
        lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
        assert len(lines) >= 1
        # Each line must parse cleanly
        for line in lines:
            obj = json.loads(line)
            assert isinstance(obj, dict)

    def test_log_entry_has_required_fields(self, tmp_path):
        """JSON log entries must include timestamp, level, message, and regime."""
        logger = _make_logger(tmp_path)
        logger.log_error("check fields")
        log_path = tmp_path / "main.log"
        lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
        entry = json.loads(lines[-1])
        for field in ("timestamp", "level", "message", "regime"):
            assert field in entry, f"Missing field: {field}"

    def test_set_context_updates_entries(self, tmp_path):
        """After set_context(), logged entries must carry the updated regime value."""
        logger = _make_logger(tmp_path)
        logger.set_context(regime="high_volatility", equity=99_000.0)
        logger.log_error("context check")
        log_path = tmp_path / "main.log"
        lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
        entry = json.loads(lines[-1])
        assert entry["regime"] == "high_volatility"

    def test_log_trade_string_backward_compat(self, tmp_path):
        """log_trade() called with a plain string must not raise an exception."""
        logger = _make_logger(tmp_path)
        # Must not raise
        logger.log_trade("close_position: SPY qty=10 side=sell reason=halt")

    def test_log_error_dict_context(self, tmp_path):
        """log_error() called with a dict context must not raise."""
        logger = _make_logger(tmp_path)
        logger.log_error("err", {"key": "val", "code": 42})

    def test_get_recent_trades_empty_on_missing_file(self, tmp_path):
        """get_recent_trades() must return [] when trades.log has never been written."""
        # Use a separate empty directory so trades.log does not exist
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        config = {
            "monitoring": {
                "log_dir": str(empty_dir),
                "log_level": "DEBUG",
                "log_max_bytes": 1_048_576,
                "log_backup_count": 5,
            }
        }
        logger = TradeLogger(config=config, session_id="test")
        # Remove the trades.log created at init time to simulate missing file
        trades_log = empty_dir / "trades.log"
        trades_log.unlink(missing_ok=True)
        result = logger.get_recent_trades()
        assert result == []


# ---------------------------------------------------------------------------
# AlertManager — dispatch and rate limiting
# ---------------------------------------------------------------------------

class TestAlertManagerDispatch:

    def test_alert_console_fires(self, tmp_path):
        """send() must call _send_console for every event regardless of rate limit."""
        am = _make_alerts(tmp_path)
        event = _make_event()
        with patch.object(am, "_send_console") as mock_console:
            am.send(event)
        mock_console.assert_called_once_with(event)

    def test_rate_limit_blocks_repeated(self, tmp_path):
        """Sending the same INFO event type twice should suppress email on the second."""
        am = _make_alerts(tmp_path)
        # Enable email so we can assert it was skipped on second send
        am._email_enabled = True

        event1 = _make_event(event_type=AlertEventType.REGIME_CHANGE, severity=AlertSeverity.INFO)
        event2 = _make_event(event_type=AlertEventType.REGIME_CHANGE, severity=AlertSeverity.INFO)

        with patch.object(am, "_send_email") as mock_email:
            am.send(event1)   # first: goes through
            am.send(event2)   # second: rate-limited — email must be skipped
            assert mock_email.call_count == 1, (
                "Email should only be sent once; second call must be rate-limited"
            )

    def test_critical_bypasses_rate_limit(self, tmp_path):
        """CRITICAL events with bypasses_rate_limit=True must fire email both times."""
        am = _make_alerts(tmp_path)
        am._email_enabled = True

        event1 = _make_event(
            event_type=AlertEventType.CIRCUIT_BREAKER,
            severity=AlertSeverity.CRITICAL,
            bypasses_rate_limit=True,
        )
        event2 = _make_event(
            event_type=AlertEventType.CIRCUIT_BREAKER,
            severity=AlertSeverity.CRITICAL,
            bypasses_rate_limit=True,
        )

        with patch.object(am, "_send_email") as mock_email:
            am.send(event1)
            am.send(event2)
            assert mock_email.call_count == 2, (
                "CRITICAL / bypasses_rate_limit events must always reach email"
            )


# ---------------------------------------------------------------------------
# AlertManager — typed alert methods
# ---------------------------------------------------------------------------

class TestAlertManagerMethods:

    def test_order_rejected_silent_below_threshold(self, tmp_path):
        """order_rejected() with consecutive_rejections < 3 must NOT call send()."""
        am = _make_alerts(tmp_path)
        with patch.object(am, "send") as mock_send:
            am.order_rejected("SPY", "circuit_breaker_halted", consecutive_rejections=1)
            mock_send.assert_not_called()

    def test_order_rejected_fires_at_3(self, tmp_path):
        """order_rejected() with consecutive_rejections == 3 must call send() once."""
        am = _make_alerts(tmp_path)
        with patch.object(am, "send") as mock_send:
            am.order_rejected("SPY", "circuit_breaker_halted", consecutive_rejections=3)
            mock_send.assert_called_once()

    def test_trading_halted_lock_is_critical(self, tmp_path):
        """trading_halted_lock_written() must dispatch an AlertEvent with CRITICAL severity."""
        am = _make_alerts(tmp_path)
        captured: list[AlertEvent] = []

        def _capture(event: AlertEvent) -> None:
            captured.append(event)

        with patch.object(am, "send", side_effect=_capture):
            am.trading_halted_lock_written(drawdown_pct=0.11, equity=89_000.0)

        assert len(captured) == 1
        assert captured[0].severity == AlertSeverity.CRITICAL

    def test_circuit_breaker_reason_kwarg(self, tmp_path):
        """circuit_breaker_triggered(reason=..., drawdown=...) must not raise."""
        am = _make_alerts(tmp_path)
        # Should complete without exception
        am.circuit_breaker_triggered(reason="halted_peak", drawdown=0.1)

    def test_regime_changed_three_args(self, tmp_path):
        """regime_changed(old, new, conf) must work without an equity argument."""
        am = _make_alerts(tmp_path)
        # Must not raise; equity defaults to 0.0
        am.regime_changed("low_vol", "high_vol", 0.87)


# ---------------------------------------------------------------------------
# DashboardData
# ---------------------------------------------------------------------------

class TestDashboardData:

    def test_dashboard_data_defaults(self):
        """DashboardData() must instantiate with all required fields at sensible defaults."""
        data = DashboardData()
        # Regime
        assert data.regime_name == "unknown"
        assert data.regime_probability == 0.0
        assert data.stability_bars == 0
        assert data.flicker_count == 0
        assert data.is_flickering is False
        # Portfolio
        assert data.equity == 0.0
        assert data.session_start_equity == 0.0
        assert data.daily_pnl == 0.0
        assert data.peak_equity == 0.0
        assert data.current_drawdown == 0.0
        # Risk
        assert data.daily_dd_pct == 0.0
        assert data.daily_dd_limit == pytest.approx(0.03)
        assert data.weekly_dd_pct == 0.0
        assert data.weekly_dd_limit == pytest.approx(0.07)
        assert data.peak_dd_pct == 0.0
        assert data.peak_dd_limit == pytest.approx(0.10)
        assert data.circuit_breaker_status == "clear"
        # Collections default to empty
        assert data.positions == []
        assert data.recent_signals == []
        # System
        assert data.paper_mode is True
        assert data.data_feed_ok is True
        assert data.session_id == ""


# ---------------------------------------------------------------------------
# TerminalDashboard — _color_risk_bar
# ---------------------------------------------------------------------------

class TestColorRiskBar:
    """Unit tests for TerminalDashboard._color_risk_bar."""

    @pytest.fixture
    def dash(self):
        config = {"monitoring": {"dashboard_refresh_seconds": 5}}
        return TerminalDashboard(config=config)

    def test_color_risk_bar_green(self, dash):
        """30% of limit → green bar."""
        from rich.text import Text
        result = dash._color_risk_bar(0.3, 1.0)
        assert isinstance(result, Text)
        assert result.style == "green"

    def test_color_risk_bar_red(self, dash):
        """90% of limit → red bar (between 0.8 and 1.0)."""
        from rich.text import Text
        result = dash._color_risk_bar(0.9, 1.0)
        assert isinstance(result, Text)
        assert result.style == "red"

    def test_color_risk_bar_limit(self, dash):
        """100% of limit (ratio == 1.0) → bold red bar."""
        from rich.text import Text
        result = dash._color_risk_bar(1.0, 1.0)
        assert isinstance(result, Text)
        assert result.style == "bold red"


# ---------------------------------------------------------------------------
# TerminalDashboard — thread safety
# ---------------------------------------------------------------------------

class TestDashboardThreadSafety:

    def test_dashboard_update_thread_safe(self):
        """Concurrent calls to update() must not raise or corrupt state."""
        config = {"monitoring": {"dashboard_refresh_seconds": 5}}
        dash = TerminalDashboard(config=config)

        errors: list[Exception] = []

        def _updater(n: int) -> None:
            try:
                for _ in range(n):
                    data = DashboardData(
                        regime_name="low_vol",
                        equity=100_000.0 + _,
                    )
                    dash.update(data)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_updater, args=(50,)) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        assert errors == [], f"Concurrent update() raised: {errors}"
        # Final state must be a DashboardData instance
        assert isinstance(dash._data, DashboardData)
