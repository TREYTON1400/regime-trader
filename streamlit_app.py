"""
streamlit_app.py
Streamlit web dashboard for regime-trader.
Reads only from local files — never connects to the Alpaca API.

Data sources:
  state_snapshot.json  — current bot state
  config/settings.yaml — risk limits (so gauges reflect live config)
  logs/main.log        — equity timeseries
  logs/trades.log      — JSON-lines trade events
  logs/alerts.log      — JSON-lines alert events
  logs/regime.log      — JSON-lines regime-change events
"""
from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Optional dependencies — gauges/charts degrade gracefully if missing
# ---------------------------------------------------------------------------
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="regime-trader",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .negative { color: #FF4444; font-weight: 600; }
  .positive { color: #00CC44; font-weight: 600; }
  .stDataFrame table { font-size: 0.82rem; }
  .stDataFrame td, .stDataFrame th { padding: 3px 8px !important; }
  .metric-label { font-size: 0.75rem; color: #aaa; text-transform: uppercase; }
</style>
""", unsafe_allow_html=True)

# Shared dark layout for all Plotly figures
_DARK = dict(
    paper_bgcolor="#0d0d0d",
    plot_bgcolor="#111118",
    font=dict(color="#d0d0d0", family="Courier New, monospace"),
    margin=dict(l=12, r=12, t=44, b=12),
)

# ---------------------------------------------------------------------------
# Absolute base path — so sidebar defaults work wherever streamlit is launched
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent

# ---------------------------------------------------------------------------
# Config / snapshot / log helpers
# ---------------------------------------------------------------------------

def load_config(path: str = "") -> dict:
    if not HAS_YAML:
        return {}
    try:
        p = Path(path) if path else _HERE / "config" / "settings.yaml"
        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}


def load_snapshot(path: str) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def read_log_tail(path: str, n: int = 200) -> list[dict]:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        out: list[dict] = []
        for ln in lines[-n:]:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                pass
        return out
    except Exception:
        return []


def parse_equity_series(log_dir: str, max_lines: int = 4000) -> pd.Series:
    """
    Extract (timestamp, equity) pairs from main.log (equity field) and
    trades.log (equity_after field). Returns a pd.Series indexed by datetime.
    """
    records: list[tuple[datetime, float]] = []

    def _collect(entries: list[dict], field: str) -> None:
        for e in entries:
            eq = e.get(field)
            ts = e.get("timestamp")
            if not eq or not ts:
                continue
            try:
                eq_f = float(eq)
                if eq_f <= 0:
                    continue
                dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                records.append((dt, eq_f))
            except Exception:
                continue

    _collect(read_log_tail(str(Path(log_dir) / "main.log"),   n=max_lines), "equity")
    _collect(read_log_tail(str(Path(log_dir) / "trades.log"), n=500),       "equity_after")

    if not records:
        return pd.Series(dtype=float)
    records.sort(key=lambda x: x[0])
    # Deduplicate by timestamp (keep last value for each ts)
    seen: dict[datetime, float] = {}
    for dt, eq in records:
        seen[dt] = eq
    idx_list = sorted(seen)
    vals_list = [seen[d] for d in idx_list]
    return pd.Series(vals_list, index=pd.DatetimeIndex(idx_list), name="equity")


def get_today_pnl_pct(snap: dict, log_dir: str) -> float:
    """Today's P&L % — tries equity series first, falls back to snapshot delta."""
    series = parse_equity_series(log_dir)
    if not series.empty:
        try:
            today = datetime.now().date()
            today_s = series[[t.date() == today for t in series.index]]
            if len(today_s) >= 2:
                start = float(today_s.iloc[0])
                end   = float(today_s.iloc[-1])
                return (end - start) / start if start > 0 else 0.0
        except Exception:
            pass
    # Fallback: snapshot current_equity vs session_start_equity
    try:
        current  = float(snap.get("current_equity", 0) or 0)
        start    = float(snap.get("session_start_equity", 0) or 0)
        if current > 0 and start > 0:
            return (current - start) / start
    except Exception:
        pass
    return 0.0


def _parse_trade_message(msg: str) -> dict:
    """Extract symbol/side/qty/price from legacy string-format trade messages."""
    import re
    m = re.match(
        r"(?:order filled|trade):\s+(\S+)\s+(buy|sell|long|short)"
        r"(?:\s+qty=([\d.]+))?(?:\s+avg=([\d.]+))?",
        str(msg), re.IGNORECASE,
    )
    if not m:
        return {}
    return {
        "symbol": m.group(1),
        "side":   m.group(2).lower(),
        "qty":    float(m.group(3)) if m.group(3) else None,
        "price":  float(m.group(4)) if m.group(4) else None,
    }


def get_entry_prices(log_dir: str, symbols: list[str], snap: dict | None = None) -> dict[str, float]:
    """Last BUY price per symbol from trades.log; falls back to snapshot entry_price."""
    entries = read_log_tail(str(Path(log_dir) / "trades.log"), n=500)
    result: dict[str, float] = {}
    for e in reversed(entries):
        sym  = str(e.get("symbol", ""))
        side = str(e.get("side", "")).lower()
        px   = (e.get("entry_price") or e.get("fill_price")
                or e.get("filled_avg_price") or e.get("price"))
        if not sym or not side:
            parsed = _parse_trade_message(e.get("message", ""))
            sym  = sym  or parsed.get("symbol", "")
            side = side or parsed.get("side", "")
            px   = px   or parsed.get("price")
        if sym in symbols and side in ("buy", "long") and px and sym not in result:
            try:
                result[sym] = float(px)
            except Exception:
                pass
    # Fallback: snapshot positions_at_close entry_price
    if snap:
        positions = snap.get("positions_at_close", {})
        for sym in symbols:
            if sym not in result and isinstance(positions.get(sym), dict):
                ep = positions[sym].get("entry_price")
                if ep:
                    try:
                        result[sym] = float(ep)
                    except Exception:
                        pass
    return result


def compute_exposure(snap: dict) -> float:
    """Fraction of capital deployed, computed from positions_at_close qty × entry_price."""
    positions = snap.get("positions_at_close", {})
    if not isinstance(positions, dict) or not positions:
        return 0.0
    total = float(snap.get("current_equity", 0) or snap.get("peak_equity", 0)
                  or snap.get("session_start_equity", 0) or 1.0)
    if total <= 0:
        return 0.0
    deployed = sum(
        abs(float(v.get("qty", 0) or 0) * float(v.get("entry_price", 0) or 0))
        for v in positions.values()
        if isinstance(v, dict)
    )
    return deployed / total


def _is_entry(t: dict) -> bool:
    side = str(t.get("side", "")).lower()
    if side in ("buy", "long"):
        return True
    msg = str(t.get("message", "")).lower()
    return any(k in msg for k in ("buy", " long", "entry", "open"))


def _is_exit(t: dict) -> bool:
    side = str(t.get("side", "")).lower()
    if side in ("sell", "short"):
        return True
    msg = str(t.get("message", "")).lower()
    return any(k in msg for k in ("sell", "short", "exit", "close", "stop"))


def format_pnl(val: float) -> str:
    return f"+${val:,.2f}" if val >= 0 else f"-${abs(val):,.2f}"


def cb_color(status: str) -> str:
    s = status.lower()
    if s == "clear":
        return "🟢 CLEAR"
    if s.startswith("reduced"):
        return "🟡 REDUCED"
    if s.startswith("halted"):
        return "🔴 HALTED"
    return status.upper()


def regime_color(regime: str) -> str:
    lo = regime.lower()
    if "low" in lo:
        return "🟢"
    if "mid" in lo:
        return "🟡"
    if any(k in lo for k in ("high", "bear", "crash")):
        return "🔴"
    return "⚪"


def _dd_indicator(ratio: float) -> str:
    if ratio < 0.5:
        return "🟢"
    if ratio < 0.8:
        return "🟡"
    return "🔴"


def _parse_time(ts: Any) -> str:
    if not ts:
        return "—"
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).strftime("%H:%M:%S")
    except Exception:
        return str(ts)[:19]


# ---------------------------------------------------------------------------
# yfinance fetchers (cached)
# ---------------------------------------------------------------------------

def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance MultiIndex columns to simple lowercase strings."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    return df


@st.cache_data(ttl=60)
def fetch_spy_daily(start: str, end: str) -> pd.Series:
    if not HAS_YFINANCE:
        return pd.Series(dtype=float)
    try:
        df = yf.download("SPY", start=start, end=end, progress=False,
                         auto_adjust=True, group_by="ticker")
        df = _flatten_yf_columns(df)
        close = df["close"] if "close" in df.columns else df.iloc[:, 0]
        return close.dropna().squeeze()
    except Exception:
        return pd.Series(dtype=float)


@st.cache_data(ttl=60)
def fetch_ohlcv(symbol: str, period: str = "5d", interval: str = "5m") -> pd.DataFrame:
    if not HAS_YFINANCE:
        return pd.DataFrame()
    try:
        df = yf.download(symbol, period=period, interval=interval,
                         progress=False, auto_adjust=True, group_by="ticker")
        df = _flatten_yf_columns(df)
        return df.dropna()
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Plotly gauge / chart builders
# ---------------------------------------------------------------------------

def build_pnl_gauge(daily_pnl_pct: float, daily_limit: float) -> "go.Figure":
    """
    Speedometer: range = [-daily_limit, +2×daily_limit].
    Zones: dark-red → orange → dark-green → bright-green.
    """
    lo = -daily_limit * 100
    hi = daily_limit * 200
    val = max(lo, min(hi, daily_pnl_pct * 100))

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=val,
        number={"suffix": "%", "valueformat": ".2f", "font": {"size": 30}},
        delta={"reference": 0, "valueformat": ".2f", "relative": False},
        title={"text": "Daily P&L", "font": {"size": 13}},
        gauge={
            "axis": {
                "range": [lo, hi],
                "tickformat": ".1f",
                "ticksuffix": "%",
                "tickcolor": "#555",
                "nticks": 7,
            },
            "bar": {"color": "rgba(255,255,255,0.85)", "thickness": 0.22},
            "bgcolor": "#1a1a1a",
            "borderwidth": 0,
            "steps": [
                {"range": [lo, lo * 0.5],  "color": "#6B0000"},
                {"range": [lo * 0.5, 0],   "color": "#8B4500"},
                {"range": [0, hi * 0.4],   "color": "#004400"},
                {"range": [hi * 0.4, hi],  "color": "#006600"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.78,
                "value": val,
            },
        },
    ))
    fig.update_layout(**_DARK, height=230)
    return fig


def build_risk_meter(
    daily_dd: float, daily_limit: float,
    weekly_dd: float, weekly_limit: float,
    peak_dd: float, peak_limit: float,
    exposure: float, exposure_limit: float,
) -> "go.Figure":
    """
    Composite risk score 0–100 from 4 inputs.
    Weights: daily 30%, weekly 25%, peak 25%, exposure 20%.
    Zones: LOW / MODERATE / HIGH / DANGER.
    """
    def r(x, lim): return min(x / lim, 1.0) if lim > 0 else 0.0

    score = (
        r(daily_dd,  daily_limit)  * 30 +
        r(weekly_dd, weekly_limit) * 25 +
        r(peak_dd,   peak_limit)   * 25 +
        r(exposure,  exposure_limit) * 20
    )

    label = (
        "LOW" if score < 25 else
        "MODERATE" if score < 50 else
        "HIGH" if score < 75 else
        "DANGER"
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": ".0f", "font": {"size": 30}},
        title={"text": f"Risk Meter — {label}", "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555", "nticks": 5},
            "bar": {"color": "rgba(255,255,255,0.85)", "thickness": 0.22},
            "bgcolor": "#1a1a1a",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  25], "color": "#004400"},
                {"range": [25, 50], "color": "#445500"},
                {"range": [50, 75], "color": "#8B4500"},
                {"range": [75, 100], "color": "#6B0000"},
            ],
        },
    ))
    fig.update_layout(**_DARK, height=230)
    return fig


def build_confidence_dial(
    confidence: float, regime: str = "", last_bar_time: str = ""
) -> "go.Figure":
    """Radial dial 0–100% for HMM signal confidence. Min-confidence threshold marked."""
    val = confidence * 100
    bar_color = (
        "#00AA44" if val >= 70 else
        "#FFA500" if val >= 55 else
        "#FF4444"
    )
    stale = False
    if last_bar_time:
        try:
            dt = datetime.fromisoformat(str(last_bar_time).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            stale = (datetime.now(tz=timezone.utc) - dt).total_seconds() > 600
        except Exception:
            pass
    subtitle = f"<br><sub>{regime.upper()}{'  ⚠ STALE' if stale else ''}</sub>" if regime else (
        "<br><sub>⚠ STALE</sub>" if stale else ""
    )

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 30}},
        title={"text": f"Bot Confidence{subtitle}", "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555", "nticks": 6},
            "bar": {"color": bar_color, "thickness": 0.32},
            "bgcolor": "#1a1a1a",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  55], "color": "#2a0808"},
                {"range": [55, 70], "color": "#2a1a00"},
                {"range": [70, 100], "color": "#082a08"},
            ],
            "threshold": {
                "line": {"color": "#aaa", "width": 2},
                "thickness": 0.72,
                "value": 55,  # min_confidence line
            },
        },
    ))
    fig.update_layout(**_DARK, height=230)
    return fig


def build_exposure_dial(exposure_pct: float, limit: float = 0.80) -> "go.Figure":
    """Dial: % capital deployed. Yellow threshold line at exposure limit."""
    val = min(exposure_pct * 100, 100.0)
    lim_pct = limit * 100

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=val,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 30}},
        title={"text": "Exposure", "font": {"size": 13}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555", "nticks": 6},
            "bar": {"color": "rgba(255,255,255,0.85)", "thickness": 0.22},
            "bgcolor": "#1a1a1a",
            "borderwidth": 0,
            "steps": [
                {"range": [0,          lim_pct * 0.75], "color": "#004400"},
                {"range": [lim_pct * 0.75, lim_pct],   "color": "#8B4500"},
                {"range": [lim_pct,    100],             "color": "#6B0000"},
            ],
            "threshold": {
                "line": {"color": "#FFD700", "width": 2},
                "thickness": 0.78,
                "value": lim_pct,
            },
        },
    ))
    fig.update_layout(**_DARK, height=230)
    return fig


def build_equity_curve(
    equity: pd.Series,
    spy: Optional[pd.Series] = None,
) -> "go.Figure":
    """
    Smooth equity line chart with:
    - Running-peak dashed line
    - Red-shaded drawdown fill between peak and equity
    - Optional SPY benchmark normalized to starting equity (dotted blue)
    """
    fig = go.Figure()

    if equity.empty:
        fig.update_layout(**_DARK, title="Equity Curve — no data yet", height=360)
        return fig

    peak = equity.cummax()
    xs = [str(t) for t in equity.index]
    xs_r = xs[::-1]

    # Drawdown fill
    fig.add_trace(go.Scatter(
        x=xs + xs_r,
        y=list(equity.values) + list(peak.values[::-1]),
        fill="toself",
        fillcolor="rgba(200,30,30,0.18)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Drawdown",
        hoverinfo="skip",
    ))

    # Running peak (dashed dim)
    fig.add_trace(go.Scatter(
        x=xs, y=list(peak.values),
        mode="lines",
        line=dict(color="rgba(255,255,255,0.22)", width=1, dash="dash"),
        name="Peak",
        hovertemplate="Peak: $%{y:,.2f}<extra></extra>",
    ))

    # SPY benchmark normalized to first equity value
    if spy is not None and not spy.empty:
        s0 = float(spy.iloc[0])
        e0 = float(equity.iloc[0])
        spy_norm = spy * (e0 / s0) if s0 > 0 else spy
        fig.add_trace(go.Scatter(
            x=[str(t) for t in spy_norm.index],
            y=list(spy_norm.values),
            mode="lines",
            line=dict(color="rgba(100,160,255,0.60)", width=1, dash="dot"),
            name="SPY (normalized)",
            hovertemplate="SPY: $%{y:,.2f}<extra></extra>",
        ))

    # Portfolio equity line (on top)
    fig.add_trace(go.Scatter(
        x=xs, y=list(equity.values),
        mode="lines",
        line=dict(color="#00CC66", width=2),
        name="Portfolio",
        hovertemplate="Equity: $%{y:,.2f}<extra></extra>",
    ))

    fig.update_layout(
        **_DARK,
        title="Equity Curve",
        height=360,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(tickprefix="$", tickformat=",.0f", gridcolor="#1e1e1e"),
        xaxis=dict(gridcolor="#1e1e1e"),
    )
    return fig


def build_positions_heatmap(
    positions: dict[str, float],
    entry_prices: dict[str, float],
    current_prices: dict[str, float],
) -> "go.Figure":
    """
    Treemap: cell size = position value, color = unrealized P&L %.
    Green = up, red = down.
    """
    labels, parents, values, colors = [], [], [], []

    for sym, qty in positions.items():
        try:
            qty_f = float(qty)
        except Exception:
            continue
        if qty_f == 0:
            continue
        cpx = current_prices.get(sym, 0.0)
        epx = entry_prices.get(sym, cpx)
        pos_val = abs(qty_f * cpx) if cpx > 0 else 1.0
        pnl_pct = (cpx - epx) / epx * 100 if epx > 0 else 0.0

        labels.append(f"{sym}<br>{pnl_pct:+.2f}%")
        parents.append("")
        values.append(max(pos_val, 1.0))
        colors.append(pnl_pct)

    if not labels:
        fig = go.Figure()
        fig.update_layout(**_DARK, title="Positions Heatmap — none open", height=280)
        return fig

    fig = go.Figure(go.Treemap(
        labels=labels,
        parents=parents,
        values=values,
        marker=dict(
            colors=colors,
            colorscale=[
                [0.0,  "#7B0000"],
                [0.35, "#CC2200"],
                [0.5,  "#1a1a28"],
                [0.65, "#006622"],
                [1.0,  "#00AA44"],
            ],
            cmid=0,
            showscale=True,
            colorbar=dict(
                title="P&L %",
                thickness=12,
                tickformat=".1f",
                ticksuffix="%",
                len=0.85,
            ),
        ),
        textinfo="label",
        textfont=dict(size=13, family="Courier New, monospace"),
    ))
    layout = {**_DARK, "title": "Positions Heatmap", "height": 280,
              "margin": dict(l=5, r=5, t=44, b=5)}
    fig.update_layout(**layout)
    return fig


def build_trade_chart(
    ohlcv: pd.DataFrame,
    entries: list[dict],
    exits: list[dict],
    stop_price: Optional[float],
    tp_price: Optional[float],
    symbol: str,
) -> "go.Figure":
    """
    Candlestick + volume sub-chart with:
    - Entry markers    : green ▲
    - Exit markers     : red ▼
    - AI signal rings  : orange ◎ (outer ring on every trade)
    - Stop loss line   : dashed red
    - Take profit line : dashed green
    """
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.80, 0.20],
        shared_xaxes=True,
        vertical_spacing=0.02,
    )

    if ohlcv.empty:
        fig.update_layout(**_DARK, title=f"{symbol} — no OHLCV data (install yfinance)", height=460)
        return fig

    xs = [str(t) for t in ohlcv.index]

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=xs,
        open=ohlcv.get("open", ohlcv.iloc[:, 0]),
        high=ohlcv.get("high", ohlcv.iloc[:, 1]),
        low=ohlcv.get("low", ohlcv.iloc[:, 2]),
        close=ohlcv.get("close", ohlcv.iloc[:, 3]),
        name=symbol,
        increasing_line_color="#00AA44",
        decreasing_line_color="#FF4444",
        whiskerwidth=0.4,
    ), row=1, col=1)

    # Volume bars
    if "volume" in ohlcv.columns:
        vol_colors = [
            "#00AA44" if float(c) >= float(o) else "#FF4444"
            for c, o in zip(ohlcv["close"], ohlcv["open"])
        ]
        fig.add_trace(go.Bar(
            x=xs,
            y=ohlcv["volume"],
            name="Volume",
            marker_color=vol_colors,
            marker_opacity=0.45,
            showlegend=False,
        ), row=2, col=1)

    # AI signal outer rings (all trades — orange circle-open)
    all_trades = entries + exits
    if all_trades:
        fig.add_trace(go.Scatter(
            x=[str(t.get("timestamp", ""))[:19] for t in all_trades],
            y=[float(t.get("price", 0)) for t in all_trades],
            mode="markers",
            marker=dict(symbol="circle-open", size=24, color="orange",
                        line=dict(width=1.5, color="orange")),
            name="AI Signal",
            hoverinfo="skip",
        ), row=1, col=1)

    # Entry markers
    if entries:
        fig.add_trace(go.Scatter(
            x=[str(e.get("timestamp", ""))[:19] for e in entries],
            y=[float(e.get("price", 0)) for e in entries],
            mode="markers",
            marker=dict(symbol="triangle-up", size=14, color="lime",
                        line=dict(width=1.5, color="white")),
            name="Entry",
            text=[
                f"BUY {e.get('qty','?')} @ ${float(e.get('price',0)):,.2f}"
                f"<br>Regime: {e.get('regime','—')}"
                for e in entries
            ],
            hoverinfo="text",
        ), row=1, col=1)

    # Exit markers
    if exits:
        fig.add_trace(go.Scatter(
            x=[str(e.get("timestamp", ""))[:19] for e in exits],
            y=[float(e.get("price", 0)) for e in exits],
            mode="markers",
            marker=dict(symbol="triangle-down", size=14, color="#FF4444",
                        line=dict(width=1.5, color="white")),
            name="Exit",
            text=[
                f"SELL {e.get('qty','?')} @ ${float(e.get('price',0)):,.2f}"
                f"<br>Regime: {e.get('regime','—')}"
                for e in exits
            ],
            hoverinfo="text",
        ), row=1, col=1)

    # Stop loss line
    if stop_price and stop_price > 0:
        fig.add_hline(
            y=stop_price,
            line_dash="dash",
            line_color="rgba(255,80,80,0.75)",
            line_width=1.5,
            annotation_text=f"Stop ${stop_price:,.2f}",
            annotation_font_color="rgba(255,120,120,0.9)",
            annotation_position="bottom right",
            row=1, col=1,
        )

    # Take profit line
    if tp_price and tp_price > 0:
        fig.add_hline(
            y=tp_price,
            line_dash="dash",
            line_color="rgba(80,255,80,0.75)",
            line_width=1.5,
            annotation_text=f"TP ${tp_price:,.2f}",
            annotation_font_color="rgba(120,255,120,0.9)",
            annotation_position="top right",
            row=1, col=1,
        )

    fig.update_layout(
        **_DARK,
        title=f"{symbol} — Entry / Exit",
        height=460,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        yaxis=dict(tickprefix="$", gridcolor="#1e1e1e"),
        yaxis2=dict(gridcolor="#1e1e1e"),
        xaxis2=dict(gridcolor="#1e1e1e"),
        hovermode="x unified",
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def build_sidebar() -> tuple[str, str, int]:
    st.sidebar.title("📈 regime-trader")
    st.sidebar.markdown("---")

    snapshot_path = st.sidebar.text_input(
        "Snapshot file", value=str(_HERE / "state_snapshot.json")
    )
    log_dir = st.sidebar.text_input(
        "Log directory", value=str(_HERE / "logs")
    )
    refresh_interval = st.sidebar.slider(
        "Refresh interval (s)", min_value=2, max_value=30, value=5, step=1,
    )
    if st.sidebar.button("🔄 Refresh Now"):
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.caption("Dependencies")
    st.sidebar.caption(f"{'✅' if HAS_PLOTLY  else '❌'} plotly")
    st.sidebar.caption(f"{'✅' if HAS_YFINANCE else '❌'} yfinance  (charts + benchmark)")
    if not (HAS_PLOTLY and HAS_YFINANCE):
        st.sidebar.caption("`pip install plotly yfinance`")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Auto-refresh every {refresh_interval}s")

    return snapshot_path, log_dir, refresh_interval


# ---------------------------------------------------------------------------
# Section renderers
# ---------------------------------------------------------------------------

def render_status_bar(snap: dict) -> None:
    regime     = snap.get("current_regime", "unknown")
    confidence = float(snap.get("regime_confidence", 0.0))
    cb_status  = snap.get("circuit_breaker_status", "unknown")
    last_bar   = snap.get("last_bar_time", "—")
    session_id = snap.get("session_id", "—")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Current Regime", f"{regime_color(regime)} {regime.upper()}",
                  delta=f"{confidence:.1%} confidence")
    with c2:
        st.metric("Circuit Breaker", cb_color(cb_status))
    with c3:
        st.metric("Last Bar", _parse_time(last_bar),
                  delta=f"Session: {str(session_id)[:16]}")


def render_gauges_row(snap: dict, cfg: dict, log_dir: str) -> None:
    """Four visual dials in one row: P&L · Risk Meter · Confidence · Exposure."""
    if not HAS_PLOTLY:
        st.info("Install plotly for live gauges: `pip install plotly`")
        return

    risk_cfg       = cfg.get("risk", {})
    daily_limit    = float(risk_cfg.get("daily_dd_halt",    0.025))
    weekly_limit   = float(risk_cfg.get("weekly_dd_halt",   0.06))
    peak_limit     = float(risk_cfg.get("max_dd_from_peak", 0.08))
    exposure_limit = float(risk_cfg.get("max_exposure",     0.80))

    session_start   = float(snap.get("session_start_equity", 1.0)) or 1.0
    peak_equity     = float(snap.get("peak_equity", session_start))
    current_equity  = float(snap.get("current_equity", 0) or peak_equity)
    weekly_pnl_pct  = float(snap.get("weekly_pnl_pct", 0.0))
    confidence      = float(snap.get("regime_confidence", 0.0))
    regime          = snap.get("current_regime", "")
    last_bar_time   = snap.get("last_bar_time", "")

    daily_pnl_pct = get_today_pnl_pct(snap, log_dir)
    daily_dd       = max(0.0, -daily_pnl_pct)
    weekly_dd      = max(0.0, -weekly_pnl_pct)
    peak_dd        = max(0.0, (peak_equity - current_equity) / peak_equity) \
                     if peak_equity > 0 else 0.0

    exposure = compute_exposure(snap)

    _cfg = dict(use_container_width=True, config={"displayModeBar": False})
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.plotly_chart(build_pnl_gauge(daily_pnl_pct, daily_limit), **_cfg)
    with c2:
        st.plotly_chart(build_risk_meter(
            daily_dd, daily_limit, weekly_dd, weekly_limit,
            peak_dd, peak_limit, exposure, exposure_limit,
        ), **_cfg)
    with c3:
        st.plotly_chart(build_confidence_dial(confidence, regime, last_bar_time), **_cfg)
    with c4:
        st.plotly_chart(build_exposure_dial(exposure, exposure_limit), **_cfg)


def render_equity_curve_section(log_dir: str) -> None:
    """Equity curve with drawdown shading + SPY benchmark overlay."""
    if not HAS_PLOTLY:
        return

    equity = parse_equity_series(log_dir)
    spy: Optional[pd.Series] = None

    if not equity.empty and HAS_YFINANCE:
        try:
            start = equity.index[0].strftime("%Y-%m-%d")
            end   = (equity.index[-1] + timedelta(days=1)).strftime("%Y-%m-%d")
            spy = fetch_spy_daily(start, end)
            if spy.empty:
                spy = None
        except Exception:
            spy = None

    st.plotly_chart(
        build_equity_curve(equity, spy),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def render_portfolio_metrics(snap: dict) -> None:
    session_start  = float(snap.get("session_start_equity", 0.0))
    peak_equity    = float(snap.get("peak_equity", 0.0))
    weekly_pnl     = float(snap.get("weekly_pnl", 0.0))
    weekly_pnl_pct = float(snap.get("weekly_pnl_pct", 0.0))
    trades_today   = int(snap.get("trades_today", 0))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Peak Equity", f"${peak_equity:,.2f}",
                  delta=format_pnl(peak_equity - session_start) + " from start")
    with c2:
        st.metric("Weekly P&L", format_pnl(weekly_pnl),
                  delta=f"{weekly_pnl_pct:+.2%}",
                  delta_color="normal" if weekly_pnl >= 0 else "inverse")
    with c3:
        st.metric("Session Start", f"${session_start:,.2f}")
    with c4:
        st.metric("Trades Today", str(trades_today))


def render_drawdown_gauges(snap: dict, cfg: dict) -> None:
    """Progress-bar drawdown gauges using live config limits."""
    risk_cfg     = cfg.get("risk", {})
    daily_limit  = float(risk_cfg.get("daily_dd_halt",    0.025))
    weekly_limit = float(risk_cfg.get("weekly_dd_halt",   0.06))
    peak_limit   = float(risk_cfg.get("max_dd_from_peak", 0.08))

    weekly_pnl_pct = float(snap.get("weekly_pnl_pct", 0.0))
    session_start  = float(snap.get("session_start_equity", 1.0)) or 1.0
    peak_equity    = float(snap.get("peak_equity", session_start))
    current_equity = float(snap.get("current_equity", 0) or peak_equity)

    daily_dd  = max(0.0, -weekly_pnl_pct / 5)
    weekly_dd = max(0.0, -weekly_pnl_pct)
    peak_dd   = max(0.0, (peak_equity - current_equity) / peak_equity) \
                if peak_equity > 0 else 0.0

    st.markdown("**Drawdown Gauges**")
    c1, c2, c3 = st.columns(3)
    with c1:
        r = min(daily_dd / daily_limit, 1.0) if daily_limit else 0.0
        st.markdown(f"{_dd_indicator(r)} **Daily**: {daily_dd:.2%} / {daily_limit:.2%}")
        st.progress(r)
    with c2:
        r = min(weekly_dd / weekly_limit, 1.0) if weekly_limit else 0.0
        st.markdown(f"{_dd_indicator(r)} **Weekly**: {weekly_dd:.2%} / {weekly_limit:.2%}")
        st.progress(r)
    with c3:
        r = min(peak_dd / peak_limit, 1.0) if peak_limit else 0.0
        st.markdown(f"{_dd_indicator(r)} **Peak**: {peak_dd:.2%} / {peak_limit:.2%}")
        st.progress(r)


def render_positions_heatmap_section(snap: dict, log_dir: str) -> None:
    """Positions treemap + fallback table."""
    st.subheader("Positions")
    raw = snap.get("positions_at_close", {})
    if not isinstance(raw, dict):
        raw = {}

    # Flatten to {sym: float_qty}
    flat: dict[str, float] = {}
    for sym, val in raw.items():
        qty = val.get("qty", val.get("quantity", val)) if isinstance(val, dict) else val
        try:
            q = float(qty)
            if q != 0:
                flat[sym] = q
        except Exception:
            pass

    if not flat:
        st.info("No open positions")
        return

    if not HAS_PLOTLY:
        st.dataframe(pd.DataFrame(
            [{"Symbol": s, "Qty": q} for s, q in flat.items()]
        ), use_container_width=True, hide_index=True)
        return

    syms = list(flat.keys())
    entry_px   = get_entry_prices(log_dir, syms, snap)
    current_px: dict[str, float] = {}

    if HAS_YFINANCE:
        for sym in syms:
            df = fetch_ohlcv(sym, period="1d", interval="5m")
            if not df.empty and "close" in df.columns:
                try:
                    current_px[sym] = float(df["close"].iloc[-1])
                except Exception:
                    pass

    st.plotly_chart(
        build_positions_heatmap(flat, entry_px, current_px),
        use_container_width=True,
        config={"displayModeBar": False},
    )


def _enrich_trade(t: dict) -> dict:
    """Add symbol/side/price/qty from message string if missing as keys."""
    if t.get("symbol") and t.get("side"):
        return t
    parsed = _parse_trade_message(t.get("message", ""))
    return {**t, **{k: v for k, v in parsed.items() if v is not None and k not in t}}


def render_trade_chart_section(snap: dict, log_dir: str) -> None:
    """Candlestick with entry/exit markers, stop/TP lines, AI signal rings."""
    if not HAS_PLOTLY:
        return

    raw_trades = read_log_tail(str(Path(log_dir) / "trades.log"), n=200)
    if not raw_trades:
        st.info("No trades logged yet — chart will appear after first trade.")
        return

    all_trades = [_enrich_trade(t) for t in raw_trades]

    traded = list(dict.fromkeys(
        str(t.get("symbol", "")) for t in all_trades if t.get("symbol")
    ))
    if not traded:
        st.info("No trades logged yet — chart will appear after first trade.")
        return

    trailing_stops = snap.get("trailing_stops", {})

    c_sel, _ = st.columns([1, 3])
    with c_sel:
        symbol = st.selectbox("Chart symbol", traded, key="trade_chart_sym")

    ohlcv = fetch_ohlcv(symbol, period="5d", interval="5m") if HAS_YFINANCE else pd.DataFrame()

    sym_trades = [t for t in all_trades if str(t.get("symbol", "")) == symbol]
    entries    = [t for t in sym_trades if _is_entry(t)]
    exits      = [t for t in sym_trades if _is_exit(t)]

    stop_price = trailing_stops.get(symbol)
    if not stop_price:
        pos_data = snap.get("positions_at_close", {}).get(symbol, {})
        if isinstance(pos_data, dict):
            stop_price = pos_data.get("stop_loss")
    try:
        stop_price = float(stop_price) if stop_price else None
    except Exception:
        stop_price = None

    tp_price = None
    if entries and stop_price:
        try:
            ep  = float(entries[-1].get("price", 0))
            tp_price = ep + 2.0 * abs(ep - stop_price)
        except Exception:
            pass

    st.plotly_chart(
        build_trade_chart(ohlcv, entries, exits, stop_price, tp_price, symbol),
        use_container_width=True,
        config={"displayModeBar": True},
    )


def render_recent_trades(log_dir: str) -> None:
    st.subheader("Recent Trades")
    raw = read_log_tail(str(Path(log_dir) / "trades.log"), n=20)
    if not raw:
        st.info("No trade log entries found.")
        return
    entries = [_enrich_trade(e) for e in raw]
    rows = [{
        "Time":   _parse_time(e.get("timestamp", "")),
        "Symbol": e.get("symbol", "—"),
        "Side":   str(e.get("side", "—")).upper(),
        "Qty":    e.get("qty", "—"),
        "Price":  e.get("price", e.get("filled_avg_price", "—")),
        "Regime": e.get("regime", "—"),
    } for e in reversed(entries)]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_recent_alerts(log_dir: str) -> None:
    st.subheader("Recent Alerts")
    entries = read_log_tail(str(Path(log_dir) / "alerts.log"), n=10)
    if not entries:
        st.info("No alert log entries found.")
        return
    rows = [{
        "Time":       _parse_time(e.get("timestamp", "")),
        "Severity":   str(e.get("severity", e.get("level", "INFO"))).upper(),
        "Event Type": e.get("event_type", "—"),
        "Message":    e.get("message", "—"),
    } for e in reversed(entries)]
    df = pd.DataFrame(rows)

    def _sev_style(val: str) -> str:
        v = val.upper()
        if v in ("ERROR", "CRITICAL"):
            return "color: #FF4444; font-weight: bold"
        if v == "WARNING":
            return "color: #FFA500; font-weight: bold"
        return ""

    try:
        styled = df.style.map(_sev_style, subset=["Severity"])
    except AttributeError:
        styled = df.style.applymap(_sev_style, subset=["Severity"])
    st.dataframe(styled, use_container_width=True, hide_index=True)


def render_regime_history(log_dir: str) -> None:
    st.subheader("Regime History")
    entries = read_log_tail(str(Path(log_dir) / "regime.log"), n=50)
    changes = [e for e in entries if "regime_change" in e.get("message", "")]
    if len(changes) < 2:
        st.info("Not enough regime change data yet (need ≥ 2 transitions).")
        return
    counts: Counter = Counter()
    for e in changes:
        r = e.get("new_regime", e.get("regime", "unknown"))
        if r:
            counts[str(r)] += 1
    if counts:
        st.bar_chart(
            pd.DataFrame({"Regime": list(counts.keys()), "Count": list(counts.values())})
            .set_index("Regime")
        )


def _market_is_open() -> bool:
    """True during NYSE regular hours Mon–Fri 09:30–16:00 ET (no holiday check)."""
    try:
        et = timezone(timedelta(hours=-4))  # EDT; close enough (EST=-5, EDT=-4)
        now_et = datetime.now(tz=et)
        if now_et.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        t = now_et.time()
        from datetime import time as dtime
        return dtime(9, 30) <= t < dtime(16, 0)
    except Exception:
        return True  # show warning if we can't determine


def check_staleness(snap: dict) -> None:
    ts_str = snap.get("snapshot_time", "")
    if not ts_str:
        return
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = int((datetime.now(tz=timezone.utc) - dt).total_seconds())
        if _market_is_open():
            # During market hours warn after 60s — bot should be ticking every bar
            if age > 60:
                st.warning(f"⚠ Snapshot is stale ({age}s old) — is the bot running?")
        else:
            # After hours: only warn if snapshot is older than 4h (likely crashed)
            if age > 14400:
                hrs = age // 3600
                st.info(f"ℹ Market is closed — last snapshot {hrs}h ago (bot idle, normal)")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main dashboard renderer
# ---------------------------------------------------------------------------

def render_dashboard(snapshot_path: str, log_dir: str, cfg: dict) -> None:
    snap = load_snapshot(snapshot_path)

    if snap:
        check_staleness(snap)
    else:
        st.warning(f"⚠ Could not load snapshot from `{snapshot_path}` — waiting for bot.")

    st.markdown("---")
    render_status_bar(snap)

    st.markdown("---")
    render_gauges_row(snap, cfg, log_dir)

    st.markdown("---")
    render_equity_curve_section(log_dir)

    st.markdown("---")
    render_portfolio_metrics(snap)

    st.markdown("---")
    render_drawdown_gauges(snap, cfg)

    st.markdown("---")
    render_positions_heatmap_section(snap, log_dir)

    st.markdown("---")
    st.subheader("Trade Entry / Exit")
    render_trade_chart_section(snap, log_dir)

    st.markdown("---")
    render_recent_trades(log_dir)

    st.markdown("---")
    render_recent_alerts(log_dir)

    st.markdown("---")
    render_regime_history(log_dir)

    st.caption(f"Last rendered: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    snapshot_path, log_dir, refresh_interval = build_sidebar()
    cfg = load_config()
    render_dashboard(snapshot_path, log_dir, cfg)
    time.sleep(refresh_interval)
    st.rerun()


if __name__ == "__main__":
    main()
