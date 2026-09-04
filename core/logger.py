"""
core/logger.py
Structured JSON logging for regime-trader.
Four rotating log files — each focused on one concern:
  - main.log    : system events, startup, shutdown, errors
  - trades.log  : every order, fill, rejection, modification
  - alerts.log  : all alert events with severity
  - regime.log  : regime changes, HMM predictions, flicker events
Every log entry is a single-line JSON object.
Console output uses Rich for human-readable formatting.
"""
from __future__ import annotations

import json
import logging
import traceback
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.theme import Theme

# ---------------------------------------------------------------------------
# Standard logging record attributes to exclude from the extras dict
# ---------------------------------------------------------------------------
_STDLIB_LOG_FIELDS: frozenset[str] = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "taskName",
})

# ---------------------------------------------------------------------------
# Rich console theme
# ---------------------------------------------------------------------------
CONSOLE_THEME = Theme({
    "regime":   "bold cyan",
    "trade":    "bold green",
    "warning":  "bold yellow",
    "error":    "bold red",
    "critical": "bold white on red",
})

# ---------------------------------------------------------------------------
# Log file names
# ---------------------------------------------------------------------------
LOG_FILES = {
    "main":   "main.log",
    "trades": "trades.log",
    "alerts": "alerts.log",
    "regime": "regime.log",
}


# ---------------------------------------------------------------------------
# JSON formatter
# ---------------------------------------------------------------------------
class JSONFormatter(logging.Formatter):
    """Formats every log record as a single-line JSON string."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        # Ensure message is rendered
        record.message = record.getMessage()

        # Build always-present context fields (with safe defaults)
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).strftime("%Y-%m-%dT%H:%M:%S.") + f"{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
            "session_id": getattr(record, "session_id", ""),
            "regime": getattr(record, "regime", ""),
            "regime_probability": getattr(record, "regime_probability", 0.0),
            "equity": getattr(record, "equity", 0.0),
            "position_count": getattr(record, "position_count", 0),
            "daily_pnl": getattr(record, "daily_pnl", 0.0),
        }

        # Merge any extra fields that are not stdlib record attributes
        _context_keys = {"session_id", "regime", "regime_probability",
                         "equity", "position_count", "daily_pnl"}
        _exclude = _STDLIB_LOG_FIELDS | _context_keys
        for key, val in record.__dict__.items():
            if key.startswith("_") or key in _exclude:
                continue
            payload[key] = val

        # Exception info
        if record.exc_info:
            payload["exception"] = "".join(
                traceback.format_exception(*record.exc_info)
            )

        return json.dumps(payload, default=str)


# ---------------------------------------------------------------------------
# TradeLogger
# ---------------------------------------------------------------------------
class TradeLogger:
    """
    Structured logger with trade-specific event methods.

    Writes four rotating JSON log files and mirrors important events to
    the console via Rich for human-readable output.
    """

    def __init__(self, config: dict, session_id: str = "") -> None:
        mc: dict = config.get("monitoring", {})
        log_dir: str = mc.get("log_dir", "logs/")
        log_level_str: str = mc.get("log_level", "INFO")
        log_max_bytes: int = int(mc.get("log_max_bytes", 10_485_760))
        log_backup_count: int = int(mc.get("log_backup_count", 30))

        Path(log_dir).mkdir(parents=True, exist_ok=True)

        self._log_dir = log_dir
        self._session_id = session_id
        self._log_level = getattr(logging, log_level_str.upper(), logging.INFO)
        self._log_max_bytes = log_max_bytes
        self._log_backup_count = log_backup_count

        self._context: dict[str, Any] = dict(
            regime="",
            regime_probability=0.0,
            equity=0.0,
            position_count=0,
            daily_pnl=0.0,
        )

        # Create one logger per concern
        self._loggers: dict[str, logging.Logger] = {}
        for name, filename in LOG_FILES.items():
            lg = logging.getLogger(f"regime_trader.{name}")
            lg.setLevel(self._log_level)
            # Avoid duplicate handlers if re-instantiated in same process
            if not lg.handlers:
                handler = self._make_handler(log_dir, filename)
                lg.addHandler(handler)
            lg.propagate = False
            self._loggers[name] = lg

        self._console = Console(theme=CONSOLE_THEME)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_handler(self, log_dir: str, filename: str) -> RotatingFileHandler:
        path = str(Path(log_dir) / filename)
        handler = RotatingFileHandler(
            path,
            maxBytes=self._log_max_bytes,
            backupCount=self._log_backup_count,
            encoding="utf-8",
        )
        handler.setFormatter(JSONFormatter())
        return handler

    def set_context(
        self,
        regime: str = "",
        regime_probability: float = 0.0,
        equity: float = 0.0,
        position_count: int = 0,
        daily_pnl: float = 0.0,
    ) -> None:
        """Update the ambient context injected into every log record."""
        self._context = dict(
            regime=regime,
            regime_probability=regime_probability,
            equity=equity,
            position_count=position_count,
            daily_pnl=daily_pnl,
        )

    def _extra(self, **kwargs: Any) -> dict[str, Any]:
        """Build the extra dict merged into every log call."""
        return {"session_id": self._session_id, **self._context, **kwargs}

    def _log(
        self,
        logger_name: str,
        level: int,
        message: str,
        extra: dict[str, Any] | None = None,
        exc_info: bool = False,
    ) -> None:
        """Core logging call — never raises."""
        try:
            lg = self._loggers[logger_name]
            lg.log(level, message, extra=extra or self._extra(), exc_info=exc_info)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # System / main logger methods
    # ------------------------------------------------------------------

    def log_startup(
        self,
        mode: str,
        symbols: list[str],
        paper: bool,
        model_age_days: float,
    ) -> None:
        try:
            extra = self._extra(
                mode=mode,
                symbols=symbols,
                paper=paper,
                model_age_days=model_age_days,
            )
            self._log("main", logging.INFO, "regime-trader starting", extra=extra)

            border = "green" if paper else "red"
            account_label = "[green]PAPER[/green]" if paper else "[bold red]LIVE[/bold red]"
            sym_display = ", ".join(symbols[:6]) + ("…" if len(symbols) > 6 else "")
            content = (
                f"Mode:      [bold]{mode}[/bold]\n"
                f"Account:   {account_label}\n"
                f"Symbols:   {sym_display}\n"
                f"Model age: {model_age_days:.1f} days"
            )
            self._console.print(
                Panel(
                    content,
                    title="[bold cyan]regime-trader starting[/bold cyan]",
                    border_style=border,
                )
            )
        except Exception:
            pass

    def log_shutdown(self, reason: str, session_duration_seconds: float) -> None:
        try:
            extra = self._extra(
                reason=reason,
                session_duration_seconds=session_duration_seconds,
            )
            self._log("main", logging.INFO, "regime-trader shutting down", extra=extra)
        except Exception:
            pass

    def log_error(
        self,
        error: Any,
        context: Any = "",
        exc_info: bool = False,
    ) -> None:
        """
        Log an error at ERROR level.
        Backward compat: context may be a dict (from main.py signal handler)
        or a plain string.
        """
        try:
            if isinstance(context, dict):
                extra = self._extra(**context)
            else:
                extra = self._extra(context=context)

            message = str(error)
            self._log("main", logging.ERROR, message, extra=extra, exc_info=exc_info)
            self._console.print(f"[error]ERROR:[/error] {message}")
        except Exception:
            pass

    def log_critical(
        self,
        error: Any,
        context: Any = "",
        exc_info: bool = False,
    ) -> None:
        try:
            if isinstance(context, dict):
                extra = self._extra(**context)
            else:
                extra = self._extra(context=context)

            message = str(error)
            self._log("main", logging.CRITICAL, message, extra=extra, exc_info=exc_info)
            self._console.print(f"[critical]CRITICAL:[/critical] {message}")
        except Exception:
            pass

    def log_risk_event(self, event: str, details: dict) -> None:
        """
        Backward-compatible method kept for old callers (risk_manager, etc.).
        Logs a risk management event at WARNING level to the main log.
        """
        try:
            extra = self._extra(event=event, **details)
            self._log("main", logging.WARNING, f"risk_event: {event}", extra=extra)
        except Exception:
            pass

    def log_market_status(
        self,
        is_open: bool,
        next_event: str,
        seconds_until: float,
    ) -> None:
        try:
            extra = self._extra(
                is_open=is_open,
                next_event=next_event,
                seconds_until=seconds_until,
            )
            status = "open" if is_open else "closed"
            self._log("main", logging.INFO, f"market_status: {status}", extra=extra)
        except Exception:
            pass

    def log_hmm_retrain(
        self,
        n_regimes: int,
        bic_score: float,
        training_bars: int,
        duration_seconds: float,
    ) -> None:
        try:
            extra = self._extra(
                n_regimes=n_regimes,
                bic_score=bic_score,
                training_bars=training_bars,
                duration_seconds=duration_seconds,
            )
            self._log(
                "main",
                logging.INFO,
                f"hmm_retrain: n_regimes={n_regimes} bic={bic_score:.2f}",
                extra=extra,
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Trade methods → trades logger
    # ------------------------------------------------------------------

    def log_trade(self, *args: Any, **kwargs: Any) -> None:
        """
        Flexible trade logger supporting two call forms:

        Old form (backward compat):
            log_trade("close_position: SPY qty=10 side=sell reason=halt")

        New form:
            log_trade(trade_id, symbol, side, qty, price, order_type,
                      stop_loss, take_profit, regime, confidence,
                      risk_decision_id, dry_run=False)
        """
        try:
            _new_positional_fields = {
                "trade_id", "symbol", "side", "qty", "price", "order_type",
                "stop_loss", "take_profit", "confidence", "risk_decision_id",
            }
            is_old_form = (
                len(args) == 1
                and isinstance(args[0], str)
                and not any(k in kwargs for k in _new_positional_fields)
            )

            if is_old_form:
                message = args[0]
                extra = self._extra()
                self._log("trades", logging.INFO, message, extra=extra)
                # Determine a console color from the message content
                if "buy" in message.lower():
                    self._console.print(f"[trade]TRADE:[/trade] {message}")
                else:
                    self._console.print(f"[error]TRADE:[/error] {message}")
                return

            # New structured form
            pos_names = [
                "trade_id", "symbol", "side", "qty", "price",
                "order_type", "stop_loss", "take_profit", "regime",
                "confidence", "risk_decision_id",
            ]
            bound: dict[str, Any] = {}
            for i, val in enumerate(args):
                if i < len(pos_names):
                    bound[pos_names[i]] = val
            bound.update(kwargs)

            dry_run: bool = bool(bound.pop("dry_run", False))
            symbol: str = str(bound.get("symbol", ""))
            side: str = str(bound.get("side", "")).lower()
            qty = bound.get("qty", 0)
            price = bound.get("price", 0.0)

            prefix = "[DRY RUN] " if dry_run else ""
            message = f"{prefix}trade: {symbol} {side} qty={qty} price={price}"

            extra = self._extra(**bound, dry_run=dry_run)
            self._log("trades", logging.INFO, message, extra=extra)

            color = "trade" if "buy" in side else "error"
            self._console.print(f"[{color}]TRADE:[/{color}] {message}")
        except Exception:
            pass

    def log_fill(
        self,
        trade_id: str,
        symbol: str,
        side: str,
        filled_qty: float,
        filled_avg_price: float,
        slippage_pct: float,
        holding_cost: float,
    ) -> None:
        try:
            extra = self._extra(
                trade_id=trade_id,
                symbol=symbol,
                side=side,
                filled_qty=filled_qty,
                filled_avg_price=filled_avg_price,
                slippage_pct=slippage_pct,
                holding_cost=holding_cost,
            )
            message = (
                f"fill: {symbol} {side} qty={filled_qty} "
                f"avg={filled_avg_price:.4f} slip={slippage_pct:.4f}"
            )
            self._log("trades", logging.INFO, message, extra=extra)
        except Exception:
            pass

    def log_rejection(
        self,
        trade_id: str,
        symbol: str,
        side: str,
        rejection_reason: str,
        proposed_weight: float,
        regime: str,
    ) -> None:
        try:
            extra = self._extra(
                trade_id=trade_id,
                symbol=symbol,
                side=side,
                rejection_reason=rejection_reason,
                proposed_weight=proposed_weight,
                regime=regime,
            )
            message = f"rejection: {symbol} {side} reason={rejection_reason}"
            self._log("trades", logging.WARNING, message, extra=extra)
            self._console.print(f"[warning]REJECTION:[/warning] {message}")
        except Exception:
            pass

    def log_stop_modification(
        self,
        symbol: str,
        old_stop: float,
        new_stop: float,
        regime: str,
    ) -> None:
        try:
            tightened_by_pct = (
                (new_stop - old_stop) / old_stop if old_stop > 0 else 0.0
            )
            extra = self._extra(
                symbol=symbol,
                old_stop=old_stop,
                new_stop=new_stop,
                regime=regime,
                tightened_by_pct=tightened_by_pct,
            )
            message = (
                f"stop_modification: {symbol} {old_stop:.4f} → {new_stop:.4f} "
                f"({tightened_by_pct:+.2%})"
            )
            self._log("trades", logging.INFO, message, extra=extra)
        except Exception:
            pass

    def log_position_closed(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        qty: float,
        realized_pnl: float,
        realized_pnl_pct: float,
        holding_hours: float,
        regime_at_entry: str,
        regime_at_exit: str,
        close_reason: str,
    ) -> None:
        try:
            extra = self._extra(
                symbol=symbol,
                side=side,
                entry_price=entry_price,
                exit_price=exit_price,
                qty=qty,
                realized_pnl=realized_pnl,
                realized_pnl_pct=realized_pnl_pct,
                holding_hours=holding_hours,
                regime_at_entry=regime_at_entry,
                regime_at_exit=regime_at_exit,
                close_reason=close_reason,
            )
            message = (
                f"position_closed: {symbol} {side} pnl={realized_pnl:.2f} "
                f"({realized_pnl_pct:+.2%}) reason={close_reason}"
            )
            self._log("trades", logging.INFO, message, extra=extra)

            color = "trade" if realized_pnl >= 0 else "error"
            self._console.print(
                f"[{color}]CLOSED:[/{color}] {symbol} {side} "
                f"pnl={realized_pnl:+.2f} ({realized_pnl_pct:+.2%})"
            )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Regime methods → regime logger
    # ------------------------------------------------------------------

    def log_regime_change(
        self,
        old_regime: str,
        new_regime: str,
        confidence: float,
        stability_bars: int = 0,
        flicker_rate: float = 0.0,
    ) -> None:
        """
        Log a regime transition.
        Backward compat: stability_bars and flicker_rate are optional.
        """
        try:
            extra = self._extra(
                old_regime=old_regime,
                new_regime=new_regime,
                confidence=confidence,
                stability_bars=stability_bars,
                flicker_rate=flicker_rate,
            )
            message = (
                f"regime_change: {old_regime} → {new_regime} "
                f"({confidence:.0%})"
            )
            self._log("regime", logging.INFO, message, extra=extra)
            self._console.print(
                f"[regime]REGIME:[/regime] {old_regime} → {new_regime} "
                f"({confidence:.0%})"
            )
        except Exception:
            pass

    def log_regime_prediction(
        self,
        regime: str,
        probabilities: dict | list,
        is_stable: bool,
        is_flickering: bool,
    ) -> None:
        try:
            extra = self._extra(
                predicted_regime=regime,
                probabilities=probabilities,
                is_stable=is_stable,
                is_flickering=is_flickering,
            )
            message = f"regime_prediction: {regime} stable={is_stable} flicker={is_flickering}"
            self._log("regime", logging.DEBUG, message, extra=extra)
            # No console output for DEBUG-level predictions
        except Exception:
            pass

    def log_flicker_exceeded(
        self,
        changes_in_window: int,
        window_size: int,
        threshold: int,
    ) -> None:
        try:
            extra = self._extra(
                changes_in_window=changes_in_window,
                window_size=window_size,
                threshold=threshold,
            )
            message = (
                f"flicker_exceeded: {changes_in_window} changes in "
                f"last {window_size} bars (threshold={threshold})"
            )
            self._log("regime", logging.WARNING, message, extra=extra)
            self._console.print(f"[warning]FLICKER:[/warning] {message}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Alert method → alerts logger
    # ------------------------------------------------------------------

    def log_alert(
        self,
        event_type: str,
        severity: str,
        message: str,
        context: dict | None = None,
    ) -> None:
        try:
            ctx = context or {}
            extra = self._extra(
                event_type=event_type,
                severity=severity,
                **ctx,
            )
            _warn_severities = {"warning", "error", "critical"}
            level = (
                logging.WARNING
                if severity.lower() in _warn_severities
                else logging.INFO
            )
            full_message = f"alert [{severity}] {event_type}: {message}"
            self._log("alerts", level, full_message, extra=extra)

            severity_lower = severity.lower()
            if severity_lower == "critical":
                self._console.print(f"[critical]ALERT ({severity.upper()}):[/critical] {message}")
            elif severity_lower == "error":
                self._console.print(f"[error]ALERT ({severity.upper()}):[/error] {message}")
            elif severity_lower == "warning":
                self._console.print(f"[warning]ALERT ({severity.upper()}):[/warning] {message}")
            else:
                self._console.print(f"ALERT ({severity.upper()}): {message}")
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Daily summary → main logger
    # ------------------------------------------------------------------

    def log_daily_summary(self, summary: dict) -> None:
        try:
            extra = self._extra(**summary)
            self._log("main", logging.INFO, "daily_summary", extra=extra)

            # Rich table
            table = Table(title="Daily Summary", show_header=True)
            table.add_column("Field", style="bold")
            table.add_column("Value")

            daily_pnl = summary.get("daily_pnl", summary.get("daily_pnl_usd", 0.0))
            pnl_color = "green" if float(daily_pnl) >= 0 else "red"

            for key, val in summary.items():
                if key in ("daily_pnl", "daily_pnl_usd", "realized_pnl"):
                    table.add_row(key, f"[{pnl_color}]{val}[/{pnl_color}]")
                else:
                    table.add_row(str(key), str(val))

            self._console.print(table)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # stdlib-compatible interface (used by broker subsystems)
    # ------------------------------------------------------------------

    def debug(self, msg: str, *args: Any, **kw: Any) -> None:
        self._log("main", logging.DEBUG, msg % args if args else msg, exc_info=kw.get("exc_info", False))

    def info(self, msg: str, *args: Any, **kw: Any) -> None:
        self._log("main", logging.INFO, msg % args if args else msg, exc_info=kw.get("exc_info", False))

    def warning(self, msg: str, *args: Any, **kw: Any) -> None:
        self._log("main", logging.WARNING, msg % args if args else msg, exc_info=kw.get("exc_info", False))

    def error(self, msg: str, *args: Any, **kw: Any) -> None:
        self._log("main", logging.ERROR, msg % args if args else msg, exc_info=kw.get("exc_info", False))

    def critical(self, msg: str, *args: Any, **kw: Any) -> None:
        self._log("main", logging.CRITICAL, msg % args if args else msg, exc_info=kw.get("exc_info", False))

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def _read_last_n_lines(self, filename: str, n: int) -> list[str]:
        """Read the last n non-empty lines from a log file."""
        path = Path(self._log_dir) / filename
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return lines[-n:] if len(lines) >= n else lines

    def _parse_lines(self, lines: list[str]) -> list[dict]:
        """Parse JSON lines, skipping malformed ones."""
        results: list[dict] = []
        for line in lines:
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    results.append(obj)
            except (json.JSONDecodeError, ValueError):
                continue
        return results

    def get_recent_trades(self, n: int = 50) -> list[dict]:
        """Return the last n trade log entries as a list of dicts."""
        try:
            lines = self._read_last_n_lines(LOG_FILES["trades"], n)
            return self._parse_lines(lines)
        except Exception:
            return []

    def get_recent_alerts(self, n: int = 20) -> list[dict]:
        """Return the last n alert log entries as a list of dicts."""
        try:
            lines = self._read_last_n_lines(LOG_FILES["alerts"], n)
            return self._parse_lines(lines)
        except Exception:
            return []

    def get_recent_regime_changes(self, n: int = 10) -> list[dict]:
        """
        Return the last n regime log entries whose message contains
        'regime_change'.
        """
        try:
            # Read more lines than needed to find n matches
            lines = self._read_last_n_lines(LOG_FILES["regime"], max(n * 10, 200))
            regime_change_lines = [
                ln for ln in lines if "regime_change" in ln
            ]
            last_n = regime_change_lines[-n:] if len(regime_change_lines) >= n else regime_change_lines
            return self._parse_lines(last_n)
        except Exception:
            return []
