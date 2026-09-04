"""
core/alerts.py
Alert system for regime-trader.
Delivers critical events via console, log file,
optional email (SMTP), and optional webhook (Slack/Discord).
Rate limiting: 1 alert per event_type per N minutes.
CRITICAL alerts bypass rate limiting entirely.
"""
from __future__ import annotations

import json
import logging
import smtplib
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from enum import Enum
from pathlib import Path
from typing import Optional

import requests
import yaml
from rich.console import Console

_stdlib_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AlertSeverity(Enum):
    INFO     = "info"
    WARNING  = "warning"
    ERROR    = "error"
    CRITICAL = "critical"


class AlertEventType(Enum):
    REGIME_CHANGE        = "regime_change"
    CIRCUIT_BREAKER      = "circuit_breaker"
    TRADING_HALTED_LOCK  = "trading_halted_lock"
    LARGE_PNL_LOSS       = "large_pnl_loss"
    LARGE_PNL_GAIN       = "large_pnl_gain"
    DATA_FEED_DOWN       = "data_feed_down"
    DATA_FEED_RESTORED   = "data_feed_restored"
    API_LOST             = "api_lost"
    HMM_RETRAINED        = "hmm_retrained"
    FLICKER_EXCEEDED     = "flicker_exceeded"
    ORDER_REJECTED       = "order_rejected"
    SYSTEM_ERROR         = "system_error"
    MARKET_OPEN          = "market_open"
    MARKET_CLOSE         = "market_close"
    DAILY_SUMMARY        = "daily_summary"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AlertEvent:
    event_type: AlertEventType
    severity: AlertSeverity
    message: str
    context: dict
    timestamp: datetime = field(default_factory=datetime.now)
    session_id: str = ""
    regime: str = ""
    equity: float = 0.0
    bypasses_rate_limit: bool = False


@dataclass
class WebhookPayload:
    text: str
    severity: str
    timestamp: str
    regime: str
    equity: float
    event_type: str
    session_id: str
    context: dict

    def to_slack(self) -> dict:
        color_map = {
            "info": "good",
            "warning": "#FFA500",
            "error": "danger",
            "critical": "danger",
        }
        return {
            "text": f"*[{self.severity.upper()}]* {self.text}",
            "attachments": [
                {
                    "color": color_map.get(self.severity, "good"),
                    "fields": [
                        {"title": "Event",   "value": self.event_type,              "short": True},
                        {"title": "Time",    "value": self.timestamp,               "short": True},
                        {"title": "Regime",  "value": self.regime or "unknown",     "short": True},
                        {"title": "Equity",  "value": f"${self.equity:,.2f}",       "short": True},
                        {"title": "Session", "value": self.session_id[:8] or "—",  "short": True},
                    ],
                }
            ],
        }

    def to_discord(self) -> dict:
        color_map = {
            "info": 0x00FF00,
            "warning": 0xFFA500,
            "error": 0xFF0000,
            "critical": 0xFF0000,
        }
        return {
            "embeds": [
                {
                    "title": f"[{self.severity.upper()}] {self.event_type}",
                    "description": self.text,
                    "color": color_map.get(self.severity, 0xFFFFFF),
                    "timestamp": self.timestamp,
                    "fields": [
                        {"name": "Regime", "value": self.regime or "unknown", "inline": True},
                        {"name": "Equity", "value": f"${self.equity:,.2f}",   "inline": True},
                    ],
                }
            ]
        }


# ---------------------------------------------------------------------------
# AlertManager
# ---------------------------------------------------------------------------

class AlertManager:
    """
    Dispatches alerts via console, log file, optional SMTP email, and optional
    Slack/Discord webhook.

    Rate limiting: 1 alert per event_type per N minutes (configurable).
    CRITICAL-severity events and events with bypasses_rate_limit=True skip the
    rate limit gate for email and webhook (but never skip console + log).
    """

    _ICONS = {
        AlertSeverity.INFO:     "ℹ",
        AlertSeverity.WARNING:  "⚠",
        AlertSeverity.ERROR:    "✗",
        AlertSeverity.CRITICAL: "🚨",
    }

    _COLORS = {
        AlertSeverity.INFO:     "white",
        AlertSeverity.WARNING:  "bold yellow",
        AlertSeverity.ERROR:    "bold red",
        AlertSeverity.CRITICAL: "bold white on red",
    }

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, config: dict, logger=None, session_id: str = "") -> None:
        """
        Args:
            config:     Full settings dict; uses the 'monitoring' sub-section.
            logger:     Optional TradeLogger instance; stdlib logging used if None.
            session_id: Optional session identifier (embedded in alerts).
        """
        self._config = config
        self._logger = logger
        self._session_id = session_id

        mc = config.get("monitoring", {})
        self._rate_limit_minutes: int  = mc.get("alert_rate_limit_minutes", 15)
        self._console_enabled: bool    = mc.get("alert_console", True)
        self._email_enabled: bool      = mc.get("alert_email_enabled", False)
        self._webhook_enabled: bool    = mc.get("alert_webhook_enabled", False)

        self._lock: threading.Lock           = threading.Lock()
        self._rate_limit: dict[str, datetime] = {}
        self._history: list[AlertEvent]      = []

        self._credentials: dict = self._load_credentials()
        self._console: Console  = Console()

    # ------------------------------------------------------------------
    # Credential loading
    # ------------------------------------------------------------------

    def _load_credentials(self) -> dict:
        creds_path = Path("config/credentials.yaml")
        if not creds_path.exists():
            return {}
        try:
            with creds_path.open() as f:
                result = yaml.safe_load(f) or {}
        except Exception:
            return {}

        if self._email_enabled:
            smtp_creds = result.get("email_alerts", result)
            required = {"smtp_host", "sender", "password", "recipient"}
            missing = required - set(smtp_creds.keys())
            if missing:
                _stdlib_log.warning(
                    "alert_email_enabled=True but SMTP credentials missing fields: %s",
                    sorted(missing),
                )
        return result

    # ------------------------------------------------------------------
    # Core dispatch
    # ------------------------------------------------------------------

    def send(self, event: AlertEvent) -> None:
        """
        Dispatch an AlertEvent to all configured channels.

        Console and log are always written.  Email and webhook are skipped when
        the event is rate-limited, unless bypasses_rate_limit is True.
        """
        try:
            with self._lock:
                rate_limited = self._is_rate_limited(event.event_type)
                skip_remote  = rate_limited and not event.bypasses_rate_limit

                # Console + log: always
                self._send_console(event)
                self._send_log(event)

                # Remote channels: skip if rate-limited (and not bypass)
                if not skip_remote:
                    if self._email_enabled:
                        self._send_email(event)
                    if self._webhook_enabled:
                        self._send_webhook(event)

                # Update rate limit timestamp regardless of skip
                self._rate_limit[event.event_type.value] = datetime.now()

                # Maintain history (cap at 500)
                self._history.append(event)
                if len(self._history) > 500:
                    self._history = self._history[-500:]

        except Exception as exc:
            # Never let alert dispatch raise into the caller
            _stdlib_log.error("AlertManager.send failed unexpectedly: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Rate limit helper
    # ------------------------------------------------------------------

    def _is_rate_limited(self, event_type: AlertEventType) -> bool:
        key = event_type.value
        if key not in self._rate_limit:
            return False
        last = self._rate_limit[key]
        return (datetime.now() - last).total_seconds() < self._rate_limit_minutes * 60

    # ------------------------------------------------------------------
    # Console channel
    # ------------------------------------------------------------------

    def _send_console(self, event: AlertEvent) -> None:
        if not self._console_enabled:
            return
        icon  = self._ICONS.get(event.severity, "ℹ")
        color = self._COLORS.get(event.severity, "white")
        ts    = event.timestamp.strftime("%H:%M:%S")
        text  = f"{icon} {ts} | {event.event_type.value} | {event.message}"
        try:
            self._console.print(text, style=color)
        except Exception as exc:
            _stdlib_log.debug("Console print failed: %s", exc)

    # ------------------------------------------------------------------
    # Log channel
    # ------------------------------------------------------------------

    def _send_log(self, event: AlertEvent) -> None:
        if self._logger is not None:
            try:
                self._logger.log_alert(
                    event.event_type.value,
                    event.severity.value,
                    event.message,
                    event.context,
                )
                return
            except Exception as exc:
                _stdlib_log.debug("TradeLogger.log_alert failed: %s", exc)

        # Fallback: stdlib logging at appropriate level
        level_map = {
            AlertSeverity.INFO:     logging.INFO,
            AlertSeverity.WARNING:  logging.WARNING,
            AlertSeverity.ERROR:    logging.ERROR,
            AlertSeverity.CRITICAL: logging.CRITICAL,
        }
        level = level_map.get(event.severity, logging.INFO)
        _stdlib_log.log(level, "[%s] %s | ctx=%s", event.event_type.value, event.message, event.context)

    # ------------------------------------------------------------------
    # Email channel
    # ------------------------------------------------------------------

    def _send_email(self, event: AlertEvent) -> None:
        # Resolve SMTP credentials — accept top-level or nested under email_alerts
        creds = self._credentials.get("email_alerts", self._credentials)

        smtp_host  = creds.get("smtp_host", "")
        smtp_port  = int(creds.get("smtp_port", 587))
        sender     = creds.get("sender", "")
        password   = creds.get("password", "")
        recipient  = creds.get("recipient", "")

        if not all([smtp_host, sender, password, recipient]):
            return  # missing config — skip silently

        subject = (
            f"[regime-trader] {event.severity.value.upper()}: {event.event_type.value}"
        )

        # Build body
        try:
            ctx_str = json.dumps(event.context, indent=2, default=str)
        except Exception:
            ctx_str = str(event.context)

        tb_str = event.context.get("traceback", "")
        if tb_str and len(tb_str) > 500:
            tb_str = tb_str[:500] + "\n… (truncated)"

        body_parts = [
            f"Event:     {event.event_type.value}",
            f"Severity:  {event.severity.value}",
            f"Time:      {event.timestamp.isoformat()}",
            f"Session:   {event.session_id or '—'}",
            f"Regime:    {event.regime or '—'}",
            f"Equity:    ${event.equity:,.2f}",
            "",
            f"Message: {event.message}",
            "",
            "Context:",
            ctx_str,
        ]
        if tb_str:
            body_parts += ["", "Traceback (truncated):", tb_str]

        body = "\n".join(body_parts)

        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"]    = sender
        msg["To"]      = recipient
        msg.set_content(body)

        try:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as smtp:
                smtp.starttls()
                smtp.login(sender, password)
                smtp.send_message(msg)
        except Exception as exc:
            # Log the error but NEVER log credentials
            _stdlib_log.error(
                "Email alert failed for event=%s: %s",
                event.event_type.value, exc,
            )

    # ------------------------------------------------------------------
    # Webhook channel
    # ------------------------------------------------------------------

    def _send_webhook(self, event: AlertEvent) -> None:
        payload = WebhookPayload(
            text=event.message,
            severity=event.severity.value,
            timestamp=event.timestamp.isoformat(),
            regime=event.regime,
            equity=event.equity,
            event_type=event.event_type.value,
            session_id=event.session_id,
            context=event.context,
        )

        webhook_cfg = self._credentials.get("webhook_alerts", {})
        slack_url   = webhook_cfg.get("slack_url", "")
        discord_url = webhook_cfg.get("discord_url", "")

        for url, to_payload in [
            (slack_url,   payload.to_slack()),
            (discord_url, payload.to_discord()),
        ]:
            if not url:
                continue
            self._post_webhook(url, to_payload, event.event_type.value)

    def _post_webhook(self, url: str, body: dict, event_label: str) -> None:
        headers = {"Content-Type": "application/json"}
        try:
            resp = requests.post(url, json=body, headers=headers, timeout=5)
            if resp.status_code == 429:
                time.sleep(5)
                try:
                    requests.post(url, json=body, headers=headers, timeout=5)
                except Exception as retry_exc:
                    _stdlib_log.error(
                        "Webhook retry failed for event=%s: %s", event_label, retry_exc
                    )
        except Exception as exc:
            _stdlib_log.error(
                "Webhook post failed for event=%s: %s", event_label, exc
            )

    # ------------------------------------------------------------------
    # Typed alert methods
    # ------------------------------------------------------------------

    def regime_changed(
        self,
        old_regime,
        new_regime,
        confidence,
        equity: float = 0.0,
    ) -> None:
        """Fire a REGIME_CHANGE INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.REGIME_CHANGE,
            severity=AlertSeverity.INFO,
            message=(
                f"Regime changed: {old_regime} → {new_regime} "
                f"({confidence:.0%} confidence)"
            ),
            context={
                "old_regime": old_regime,
                "new_regime": new_regime,
                "confidence": confidence,
                "equity": equity,
            },
            session_id=self._session_id,
            regime=str(new_regime),
            equity=equity,
        )
        self.send(event)

    def circuit_breaker_triggered(
        self,
        breaker_type: str = "",
        drawdown_pct: float = 0.0,
        equity: float = 0.0,
        positions_closed: int = 0,
        *,
        reason: str = "",
        drawdown: float = 0.0,
    ) -> None:
        """
        Fire a CIRCUIT_BREAKER CRITICAL alert.

        Supports both calling conventions:
          - Old positional form: circuit_breaker_triggered(breaker_type, drawdown_pct)
          - Orchestrator kwargs form: circuit_breaker_triggered(reason=..., drawdown=...)
        """
        actual_type = reason or breaker_type
        actual_dd   = drawdown if drawdown != 0.0 else drawdown_pct

        event = AlertEvent(
            event_type=AlertEventType.CIRCUIT_BREAKER,
            severity=AlertSeverity.CRITICAL,
            message=f"Circuit breaker triggered: {actual_type} | DD: {actual_dd:.2%}",
            context={
                "breaker_type":      actual_type,
                "drawdown_pct":      actual_dd,
                "equity":            equity,
                "positions_closed":  positions_closed,
            },
            session_id=self._session_id,
            equity=equity,
            bypasses_rate_limit=True,
        )
        self.send(event)

    def trading_halted_lock_written(
        self,
        drawdown_pct: float = 0.0,
        equity: float = 0.0,
    ) -> None:
        """Fire a TRADING_HALTED_LOCK CRITICAL alert (bypasses rate limit)."""
        event = AlertEvent(
            event_type=AlertEventType.TRADING_HALTED_LOCK,
            severity=AlertSeverity.CRITICAL,
            message="trading_halted.lock written. Manual intervention required.",
            context={"drawdown_pct": drawdown_pct, "equity": equity},
            session_id=self._session_id,
            equity=equity,
            bypasses_rate_limit=True,
        )
        self.send(event)

    def large_pnl_loss(
        self,
        daily_pnl_pct: float,
        equity: float,
        threshold_pct: float,
    ) -> None:
        """Fire a LARGE_PNL_LOSS WARNING alert."""
        event = AlertEvent(
            event_type=AlertEventType.LARGE_PNL_LOSS,
            severity=AlertSeverity.WARNING,
            message=(
                f"Large daily loss: {daily_pnl_pct:.2%} "
                f"(threshold: {threshold_pct:.2%})"
            ),
            context={
                "daily_pnl_pct":  daily_pnl_pct,
                "threshold_pct":  threshold_pct,
                "equity":         equity,
            },
            session_id=self._session_id,
            equity=equity,
        )
        self.send(event)

    def large_pnl_gain(self, daily_pnl_pct: float, equity: float) -> None:
        """Fire a LARGE_PNL_GAIN INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.LARGE_PNL_GAIN,
            severity=AlertSeverity.INFO,
            message=f"Large daily gain: {daily_pnl_pct:.2%}",
            context={"daily_pnl_pct": daily_pnl_pct, "equity": equity},
            session_id=self._session_id,
            equity=equity,
        )
        self.send(event)

    def data_feed_down(self, missed_bars: int, last_bar_time) -> None:
        """Fire a DATA_FEED_DOWN WARNING alert."""
        event = AlertEvent(
            event_type=AlertEventType.DATA_FEED_DOWN,
            severity=AlertSeverity.WARNING,
            message=f"Data feed down. {missed_bars} bars missed since {last_bar_time}.",
            context={"missed_bars": missed_bars, "last_bar_time": str(last_bar_time)},
            session_id=self._session_id,
        )
        self.send(event)

    def data_feed_restored(self, downtime_minutes: float) -> None:
        """Fire a DATA_FEED_RESTORED INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.DATA_FEED_RESTORED,
            severity=AlertSeverity.INFO,
            message=f"Data feed restored after {downtime_minutes:.1f} minutes.",
            context={"downtime_minutes": downtime_minutes},
            session_id=self._session_id,
        )
        self.send(event)

    def api_lost(self, error, retry_count: int) -> None:
        """Fire an API_LOST ERROR alert."""
        event = AlertEvent(
            event_type=AlertEventType.API_LOST,
            severity=AlertSeverity.ERROR,
            message=f"Alpaca API connection lost. Retry {retry_count}.",
            context={"error": str(error), "retry_count": retry_count},
            session_id=self._session_id,
        )
        self.send(event)

    def hmm_retrained(
        self,
        n_regimes: int,
        bic_score: float,
        training_bars: int,
    ) -> None:
        """Fire an HMM_RETRAINED INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.HMM_RETRAINED,
            severity=AlertSeverity.INFO,
            message=f"HMM retrained: {n_regimes} regimes, BIC={bic_score:.1f}",
            context={
                "n_regimes":     n_regimes,
                "bic_score":     bic_score,
                "training_bars": training_bars,
            },
            session_id=self._session_id,
        )
        self.send(event)

    def flicker_exceeded(self, changes: int, window: int, threshold: int) -> None:
        """Fire a FLICKER_EXCEEDED WARNING alert."""
        event = AlertEvent(
            event_type=AlertEventType.FLICKER_EXCEEDED,
            severity=AlertSeverity.WARNING,
            message=f"Flicker threshold exceeded: {changes}/{window} changes.",
            context={"changes": changes, "window": window, "threshold": threshold},
            session_id=self._session_id,
        )
        self.send(event)

    def order_rejected(
        self,
        symbol: str,
        rejection_reason: str,
        consecutive_rejections: int,
    ) -> None:
        """
        Fire an ORDER_REJECTED WARNING alert.

        Only fires when consecutive_rejections >= 3.
        """
        if consecutive_rejections < 3:
            return
        event = AlertEvent(
            event_type=AlertEventType.ORDER_REJECTED,
            severity=AlertSeverity.WARNING,
            message=(
                f"Repeated order rejections: {symbol} — "
                f"{rejection_reason} ({consecutive_rejections}x)"
            ),
            context={
                "symbol":                 symbol,
                "rejection_reason":       rejection_reason,
                "consecutive_rejections": consecutive_rejections,
            },
            session_id=self._session_id,
        )
        self.send(event)

    def system_error(
        self,
        error,
        context: str = "",
        traceback_str: str = "",
    ) -> None:
        """Fire a SYSTEM_ERROR CRITICAL alert (bypasses rate limit)."""
        ctx_dict: dict = {
            "error":   str(error),
            "context": context,
        }
        if traceback_str:
            ctx_dict["traceback"] = traceback_str[:500]

        event = AlertEvent(
            event_type=AlertEventType.SYSTEM_ERROR,
            severity=AlertSeverity.CRITICAL,
            message=f"System error in {context}: {error}",
            context=ctx_dict,
            session_id=self._session_id,
            bypasses_rate_limit=True,
        )
        self.send(event)

    def market_open(self, equity: float = 0.0) -> None:
        """Fire a MARKET_OPEN INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.MARKET_OPEN,
            severity=AlertSeverity.INFO,
            message=f"Market open. Equity: ${equity:,.2f}",
            context={"equity": equity},
            session_id=self._session_id,
            equity=equity,
        )
        self.send(event)

    def market_close(
        self,
        daily_pnl: float = 0.0,
        daily_pnl_pct: float = 0.0,
        trades_today: int = 0,
    ) -> None:
        """Fire a MARKET_CLOSE INFO alert."""
        event = AlertEvent(
            event_type=AlertEventType.MARKET_CLOSE,
            severity=AlertSeverity.INFO,
            message=(
                f"Market closed. Daily P&L: {daily_pnl_pct:+.2%} "
                f"| Trades: {trades_today}"
            ),
            context={
                "daily_pnl":     daily_pnl,
                "daily_pnl_pct": daily_pnl_pct,
                "trades_today":  trades_today,
            },
            session_id=self._session_id,
        )
        self.send(event)

    def daily_summary(self, summary: dict) -> None:
        """Fire a DAILY_SUMMARY INFO alert with the provided summary dict as context."""
        event = AlertEvent(
            event_type=AlertEventType.DAILY_SUMMARY,
            severity=AlertSeverity.INFO,
            message="Daily summary — see context for details.",
            context=summary,
            session_id=self._session_id,
        )
        self.send(event)

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    def get_alert_history(self, n: int = 50) -> list:
        """Return the last *n* AlertEvent objects dispatched."""
        return self._history[-n:]

    def get_rate_limit_status(self) -> dict:
        """
        Return a dict of {event_type.value: last_sent_datetime_or_None}
        for every AlertEventType member.
        """
        return {
            et.value: self._rate_limit.get(et.value)
            for et in AlertEventType
        }
