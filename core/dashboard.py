"""
core/dashboard.py
Terminal-based live dashboard using Rich library.
Refreshes every N seconds (config monitoring.dashboard_refresh_seconds).
Reads state directly from live component objects — NEVER re-fetches from Alpaca API.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from rich.columns import Columns
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


# ---------------------------------------------------------------------------
# DashboardData dataclass
# ---------------------------------------------------------------------------

@dataclass
class DashboardData:
    # Regime
    regime_name: str = "unknown"
    regime_probability: float = 0.0
    stability_bars: int = 0
    flicker_count: int = 0
    flicker_window: int = 20
    is_flickering: bool = False

    # Portfolio
    equity: float = 0.0
    session_start_equity: float = 0.0
    daily_pnl: float = 0.0
    daily_pnl_pct: float = 0.0
    allocation_pct: float = 0.0
    leverage: float = 1.0
    peak_equity: float = 0.0
    current_drawdown: float = 0.0
    max_drawdown_limit: float = 0.10

    # Positions: list of dicts with keys:
    #   symbol, side, qty, entry_price, current_price,
    #   unrealized_pnl_pct, stop_loss, holding_hours,
    #   regime_at_entry, weight
    positions: list = field(default_factory=list)

    # Recent signals: list of dicts with keys:
    #   timestamp (datetime), symbol, action, old_weight, new_weight,
    #   regime, outcome, trade_id
    recent_signals: list = field(default_factory=list)

    # Risk metrics
    daily_dd_pct: float = 0.0
    daily_dd_limit: float = 0.03
    weekly_dd_pct: float = 0.0
    weekly_dd_limit: float = 0.07
    peak_dd_pct: float = 0.0
    peak_dd_limit: float = 0.10
    exposure_pct: float = 0.0
    exposure_limit: float = 0.80
    position_count: int = 0
    position_limit: int = 5
    circuit_breaker_status: str = "clear"

    # System
    data_feed_ok: bool = True
    api_latency_ms: float = 0.0
    hmm_model_age_days: int = 0
    paper_mode: bool = True
    websocket_connected: bool = True
    last_bar_time: Optional[datetime] = None
    session_start_time: datetime = field(default_factory=datetime.now)
    session_id: str = ""
    dry_run: bool = False


# ---------------------------------------------------------------------------
# TerminalDashboard
# ---------------------------------------------------------------------------

class TerminalDashboard:
    """
    Live terminal dashboard. Renders portfolio state, current regime,
    open positions, P&L, risk metrics, and recent signals.

    Uses Rich's Live context manager for flicker-free updates.
    """

    def __init__(self, config: dict) -> None:
        self._refresh_seconds: float = (
            config.get("monitoring", {}).get("dashboard_refresh_seconds", 5)
        )
        self._console = Console()
        self._data: Optional[DashboardData] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._live: Optional[Live] = None

    # ------------------------------------------------------------------
    # Public control
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Set running flag and start the background render daemon."""
        self._running = True
        self._thread = threading.Thread(
            target=self._render_loop,
            name="dashboard-render",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the render loop to exit and wait for clean shutdown."""
        self._running = False
        if self._live is not None:
            self._live.stop()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def update(self, data: DashboardData) -> None:
        """Thread-safe replacement of dashboard state."""
        with self._lock:
            self._data = data

    # ------------------------------------------------------------------
    # Background render loop
    # ------------------------------------------------------------------

    def _render_loop(self) -> None:
        """Background thread: maintains a Rich Live display."""
        try:
            with Live(
                console=self._console,
                refresh_per_second=1,
                screen=False,
            ) as live:
                self._live = live
                while self._running:
                    with self._lock:
                        data = self._data
                    if data is not None:
                        try:
                            layout = self._build_layout(data)
                            live.update(layout)
                        except Exception:  # noqa: BLE001
                            pass  # silently skip bad frames
                    time.sleep(self._refresh_seconds)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # Layout assembly
    # ------------------------------------------------------------------

    def _build_layout(self, data: DashboardData) -> Group:
        """
        Assemble all panels into a vertically-stacked Group.
        Side-by-side pairs are wrapped in Columns.
        """
        regime_panel = self._build_regime_panel(data)
        system_panel = self._build_system_panel(data)
        portfolio_panel = self._build_portfolio_panel(data)
        positions_panel = self._build_positions_panel(data)
        signals_panel = self._build_signals_panel(data)
        risk_panel = self._build_risk_panel(data)

        return Group(
            Columns([regime_panel, system_panel], equal=True),
            portfolio_panel,
            Columns([positions_panel, signals_panel]),
            risk_panel,
        )

    # ------------------------------------------------------------------
    # Individual panels
    # ------------------------------------------------------------------

    def _build_regime_panel(self, data: DashboardData) -> Panel:
        """Regime name, probability, stability, and flicker indicator."""
        name_lower = data.regime_name.lower()
        if "low" in name_lower:
            color = "green"
        elif any(k in name_lower for k in ("high", "crash", "bear")):
            color = "red"
        elif "mid" in name_lower:
            color = "yellow"
        else:
            color = "bright_white dim"

        line1 = Text()
        line1.append(
            f"{data.regime_name.upper()} ({data.regime_probability:.0%})",
            style=color,
        )
        if data.is_flickering:
            line1.append("  ⚠ FLICKERING", style="yellow")

        line2 = Text(
            f"Stable: {data.stability_bars} bars | "
            f"Flicker: {data.flicker_count}/{data.flicker_window}"
        )

        content = Group(line1, line2)
        return Panel(content, title="REGIME", border_style=color)

    def _build_system_panel(self, data: DashboardData) -> Panel:
        """System health: data feed, API latency, HMM age, mode, WS, bar time, uptime."""
        lines: list[Text] = []

        # Data feed
        feed = Text()
        if data.data_feed_ok:
            feed.append("● LIVE", style="green")
        else:
            feed.append("○ DOWN", style="bold red")
        lines.append(feed)

        # API latency
        lat = data.api_latency_ms
        if lat < 100:
            lat_style = "green"
        elif lat < 500:
            lat_style = "yellow"
        else:
            lat_style = "red"
        api_line = Text()
        api_line.append(f"API: {lat:.0f}ms", style=lat_style)
        lines.append(api_line)

        # HMM model age
        age = data.hmm_model_age_days
        if age < 7:
            hmm_style = "green"
        elif age < 14:
            hmm_style = "yellow"
        else:
            hmm_style = "red"
        hmm_line = Text()
        hmm_line.append(f"HMM: {age}d ago", style=hmm_style)
        lines.append(hmm_line)

        # Paper / Live mode
        mode_line = Text()
        if data.paper_mode:
            mode_line.append("PAPER", style="green")
        else:
            mode_line.append("LIVE", style="bold red")
        lines.append(mode_line)

        # WebSocket
        ws_line = Text()
        if data.websocket_connected:
            ws_line.append("WS: ● connected", style="green")
        else:
            ws_line.append("WS: ○ disconnected", style="red")
        lines.append(ws_line)

        # Last bar time
        bar_line = Text()
        if data.last_bar_time is not None:
            bar_line.append(f"Bar: {data.last_bar_time.strftime('%H:%M:%S')}")
        else:
            bar_line.append("Bar: --")
        lines.append(bar_line)

        # Uptime
        uptime_line = Text()
        uptime_line.append(f"Up: {self._format_uptime(data.session_start_time)}")
        lines.append(uptime_line)

        # Dry-run indicator (only shown when active)
        if data.dry_run:
            dr_line = Text("[DRY RUN]", style="yellow")
            lines.append(dr_line)

        content = Group(*lines)
        return Panel(content, title="SYSTEM")

    def _build_portfolio_panel(self, data: DashboardData) -> Panel:
        """Equity, daily P&L, allocation, leverage, and drawdown bar."""
        line1 = Text()
        line1.append(f"Equity: ${data.equity:,.2f} | Daily: ")
        line1.append_text(self._format_pnl(data.daily_pnl, data.daily_pnl_pct))

        line2 = Text(
            f"Allocation: {data.allocation_pct:.0f}% | "
            f"Leverage: {data.leverage:.2f}x"
        )

        line3 = Text()
        line3.append("From Peak: ")
        line3.append(
            f"{data.current_drawdown * 100:.1f}% / {data.max_drawdown_limit * 100:.1f}%  "
        )
        line3.append_text(
            self._color_risk_bar(
                data.current_drawdown * 100,
                data.max_drawdown_limit * 100,
            )
        )

        content = Group(line1, line2, line3)
        return Panel(content, title="PORTFOLIO")

    def _build_positions_panel(self, data: DashboardData) -> Panel:
        """Open positions table — max 5 rows."""
        title = f"POSITIONS ({data.position_count}/{data.position_limit})"

        if not data.positions:
            return Panel(
                Text("No open positions", style="dim white"),
                title=title,
            )

        tbl = Table(
            show_header=True,
            header_style="bold",
            box=None,
            padding=(0, 1),
        )
        tbl.add_column("Symbol", style="bright_white")
        tbl.add_column("Side")
        tbl.add_column("Price", justify="right")
        tbl.add_column("P&L%", justify="right")
        tbl.add_column("Stop", justify="right")
        tbl.add_column("Time", justify="right")

        for pos in data.positions[:5]:
            side_str = str(pos.get("side", "")).upper()
            side_style = "green" if side_str == "LONG" else "red"

            pnl_pct = pos.get("unrealized_pnl_pct", 0.0)
            pnl_style = "green" if pnl_pct >= 0 else "red"
            pnl_str = f"{pnl_pct:+.2%}"

            current_price = pos.get("current_price", 0.0)
            stop_loss = pos.get("stop_loss", 0.0)
            holding_hours = pos.get("holding_hours", 0.0)

            tbl.add_row(
                str(pos.get("symbol", "")),
                Text(side_str, style=side_style),
                f"${current_price:,.2f}",
                Text(pnl_str, style=pnl_style),
                f"${stop_loss:,.2f}",
                f"{holding_hours:.0f}h",
            )

        return Panel(tbl, title=title)

    def _build_signals_panel(self, data: DashboardData) -> Panel:
        """Recent signals — newest-first, max 10 entries."""
        if not data.recent_signals:
            return Panel(
                Text("No signals this session", style="dim white"),
                title="RECENT SIGNALS",
            )

        outcome_styles: dict[str, str] = {
            "filled": "green",
            "rejected": "red",
            "modified": "yellow",
        }

        today = datetime.now().date()
        lines: list[Text] = []

        for sig in reversed(data.recent_signals[-10:]):
            ts: Optional[datetime] = sig.get("timestamp")
            if isinstance(ts, datetime):
                if ts.date() == today:
                    time_str = ts.strftime("%H:%M")
                else:
                    time_str = ts.strftime("%m-%d")
            else:
                time_str = "--:--"

            symbol = str(sig.get("symbol", ""))
            action = str(sig.get("action", ""))
            outcome = str(sig.get("outcome", "")).lower()
            outcome_display = sig.get("outcome", "")
            outcome_style = outcome_styles.get(outcome, "white")

            line = Text()
            line.append(f"{time_str} {symbol} {action} → ")
            line.append(str(outcome_display), style=outcome_style)
            lines.append(line)

        return Panel(Group(*lines), title="RECENT SIGNALS")

    def _build_risk_panel(self, data: DashboardData) -> Panel:
        """Circuit breaker status and six drawdown / exposure risk bars."""
        cb = data.circuit_breaker_status.lower()
        if cb == "clear":
            cb_line = Text("● CLEAR", style="green")
        elif cb in ("reduced_daily", "reduced_weekly"):
            cb_line = Text("⚠ REDUCED (50% sizes)", style="yellow")
        elif cb == "halted_daily":
            cb_line = Text("✗ HALTED — DAILY LIMIT", style="bold red")
        elif cb == "halted_weekly":
            cb_line = Text("✗ HALTED — WEEKLY LIMIT", style="bold red")
        elif cb == "halted_peak":
            cb_line = Text(
                "✗ HALTED — PEAK DD (manual reset required)", style="bold red"
            )
        else:
            cb_line = Text(data.circuit_breaker_status.upper(), style="white")

        def _risk_row(
            label: str,
            current: float,
            limit: float,
            fmt: str = ".1%",
        ) -> Text:
            current_str = format(current, fmt)
            limit_str = format(limit, fmt)
            bar = self._color_risk_bar(current * 100, limit * 100)

            ratio = current / limit if limit > 0 else 0.0
            if ratio < 0.5:
                status_label = Text("OK", style="green")
            elif ratio < 0.8:
                status_label = Text("WARN", style="yellow")
            elif ratio < 1.0:
                status_label = Text("HIGH", style="red")
            else:
                status_label = Text("LIMIT", style="bold red")

            row = Text()
            row.append(f"{label:<12} {current_str:>8} / {limit_str:<8}  ")
            row.append_text(bar)
            row.append("  ")
            row.append_text(status_label)
            return row

        def _count_row(
            label: str,
            current: int,
            limit: int,
        ) -> Text:
            bar = self._color_risk_bar(current, limit)
            ratio = current / limit if limit > 0 else 0.0
            if ratio < 0.5:
                status_label = Text("OK", style="green")
            elif ratio < 0.8:
                status_label = Text("WARN", style="yellow")
            elif ratio < 1.0:
                status_label = Text("HIGH", style="red")
            else:
                status_label = Text("LIMIT", style="bold red")

            row = Text()
            row.append(f"{label:<12} {str(current):>8} / {str(limit):<8}  ")
            row.append_text(bar)
            row.append("  ")
            row.append_text(status_label)
            return row

        rows = [
            cb_line,
            _risk_row("Daily DD", data.daily_dd_pct, data.daily_dd_limit),
            _risk_row("Weekly DD", data.weekly_dd_pct, data.weekly_dd_limit),
            _risk_row("Peak DD", data.peak_dd_pct, data.peak_dd_limit),
            _risk_row("Exposure", data.exposure_pct, data.exposure_limit),
            _count_row("Positions", data.position_count, data.position_limit),
        ]

        return Panel(Group(*rows), title="RISK STATUS")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _color_risk_bar(
        self, current: float, limit: float, width: int = 20
    ) -> Text:
        """Return a styled block-character progress bar."""
        ratio = current / limit if limit > 0 else 0.0
        filled = int(min(ratio, 1.0) * width)
        bar_str = "[" + "█" * filled + "░" * (width - filled) + "]"

        if ratio < 0.5:
            color = "green"
        elif ratio < 0.8:
            color = "yellow"
        elif ratio < 1.0:
            color = "red"
        else:
            color = "bold red"

        return Text(bar_str, style=color)

    def _format_pnl(self, pnl: float, pnl_pct: float) -> Text:
        """Return a coloured P&L string."""
        if pnl > 0:
            return Text(f"+${pnl:,.2f} (+{pnl_pct:.2%})", style="green")
        if pnl < 0:
            return Text(f"-${abs(pnl):,.2f} ({pnl_pct:.2%})", style="red")
        return Text("$0.00 (0.00%)", style="white")

    def _format_uptime(self, start_time: datetime) -> str:
        """Return 'Xh Ym' uptime string from a start timestamp."""
        delta = datetime.now() - start_time
        total_seconds = int(delta.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        return f"{hours}h {minutes}m"

    def _abbreviate_regime(self, regime: str) -> str:
        """Short two-character regime abbreviation."""
        lower = regime.lower()
        if "low" in lower:
            return "lv"
        if "mid" in lower:
            return "mv"
        if "high" in lower:
            return "hv"
        if "bear" in lower or "crash" in lower:
            return "cr"
        return "??"
