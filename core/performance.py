"""
performance.py
Full performance analytics suite for the regime-trader backtester.
Metrics: Sharpe, Sortino, Calmar, CAGR, max drawdown, win rate,
regime breakdown, alpha/beta, information ratio, HTML report.
"""
import logging
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS = 252  # trading days per year


@dataclass
class PerformanceReport:
    """Complete performance analytics for a backtest or live run."""
    total_return: float
    cagr: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    win_rate: float
    profit_factor: float
    beta: float
    alpha: float
    information_ratio: float
    regime_breakdown: dict     # {regime_name: {return, vol, sharpe, pct_time}}
    benchmark_return: float


class PerformanceAnalyzer:
    """
    Computes full performance report from equity curve and trade log.

    All return metrics are annualized assuming 252 trading days per year.
    The risk_free_rate is used in Sharpe and Sortino calculations.
    """

    def __init__(self, risk_free_rate: float = 0.045) -> None:
        self.risk_free_rate = risk_free_rate
        self._daily_rf = (1.0 + risk_free_rate) ** (1.0 / TRADING_DAYS) - 1.0

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def compute(
        self,
        equity: pd.Series,
        benchmark: pd.Series,
        trades: pd.DataFrame,
        regimes: pd.Series,
    ) -> PerformanceReport:
        """
        Compute and return a full PerformanceReport.

        Args:
            equity: Portfolio equity curve (daily values, DatetimeIndex).
            benchmark: Benchmark equity curve (same index as equity).
            trades: DataFrame with columns: date, symbol, side, qty, price, pnl.
            regimes: Series of regime labels aligned to equity index.

        Returns:
            Populated PerformanceReport dataclass.
        """
        equity = equity.dropna()
        if len(equity) < 2:
            raise ValueError("Equity curve too short (< 2 bars) for performance analysis.")

        rets = equity.pct_change().dropna()

        # Align benchmark to equity (inner join avoids index.intersection type issues)
        bench_aligned = benchmark.reindex(equity.index).ffill().dropna()
        bench_rets = bench_aligned.pct_change().dropna()
        rets_common, bench_common = rets.align(bench_rets, join="inner")
        rets_common = rets_common.dropna()
        bench_common = bench_common.reindex(rets_common.index).dropna()
        rets_common = rets_common.reindex(bench_common.index).dropna()

        max_dd, max_dd_days = self.max_drawdown(equity)
        beta, alpha = self.beta_alpha(rets_common, bench_common)

        # Win rate and profit factor: prefer trade-level PnL, fall back to daily returns
        win_rate, profit_factor = self._trade_stats(trades, rets)

        # Information ratio: annualized excess return / tracking error
        if len(rets_common) > 1:
            excess = rets_common - bench_common
            ir = float(
                (excess.mean() * TRADING_DAYS)
                / (excess.std() * np.sqrt(TRADING_DAYS) + 1e-10)
            )
        else:
            ir = 0.0

        bench_total = (
            float(bench_aligned.iloc[-1] / bench_aligned.iloc[0] - 1)
            if len(bench_aligned) > 1
            else 0.0
        )

        return PerformanceReport(
            total_return=float(equity.iloc[-1] / equity.iloc[0] - 1),
            cagr=self.cagr(equity),
            sharpe_ratio=self.sharpe(rets),
            sortino_ratio=self.sortino(rets),
            calmar_ratio=self.calmar(equity),
            max_drawdown=max_dd,
            max_drawdown_duration_days=max_dd_days,
            win_rate=win_rate,
            profit_factor=profit_factor,
            beta=beta,
            alpha=alpha,
            information_ratio=ir,
            regime_breakdown=self.regime_breakdown(rets, regimes.reindex(rets.index)),
            benchmark_return=bench_total,
        )

    # ------------------------------------------------------------------
    # Individual metrics
    # ------------------------------------------------------------------

    def sharpe(self, returns: pd.Series) -> float:
        """Annualized Sharpe ratio: excess return / volatility * sqrt(252)."""
        excess = returns - self._daily_rf
        vol = excess.std()
        if vol < 1e-10:
            return 0.0
        return float(excess.mean() / vol * np.sqrt(TRADING_DAYS))

    def sortino(self, returns: pd.Series) -> float:
        """
        Annualized Sortino ratio using downside deviation below the daily risk-free rate.

        Downside deviation = sqrt(mean(min(excess, 0)^2)) * sqrt(252).
        """
        excess = returns - self._daily_rf
        downside = np.minimum(excess.values, 0.0)
        downside_var = float(np.mean(downside ** 2))
        ann_downside = np.sqrt(downside_var * TRADING_DAYS)
        if ann_downside < 1e-10:
            return 0.0
        ann_excess = float(excess.mean() * TRADING_DAYS)
        return ann_excess / ann_downside

    def max_drawdown(self, equity: pd.Series) -> tuple[float, int]:
        """
        Compute maximum drawdown and its duration in calendar days.

        Args:
            equity: Portfolio equity curve.

        Returns:
            Tuple of (max_drawdown_fraction, duration_in_days).
            max_drawdown_fraction is negative (e.g., -0.25 = 25% drawdown).
        """
        equity = equity.dropna()
        if len(equity) < 2:
            return 0.0, 0

        peak = equity.cummax()
        dd = (equity - peak) / (peak + 1e-10)
        max_dd = float(dd.min())

        if abs(max_dd) < 1e-10:
            return 0.0, 0

        # Use positional indexing — avoids get_loc's int|slice|ndarray union type
        dd_vals = dd.to_numpy(dtype=float)
        trough_pos = int(np.argmin(dd_vals))
        peak_val = float(peak.iloc[trough_pos])

        # Last bar at or before trough where the running peak equals peak_val
        peak_vals = peak.to_numpy(dtype=float)
        candidates = np.where(peak_vals[: trough_pos + 1] >= peak_val)[0]
        peak_pos = int(candidates[-1]) if len(candidates) > 0 else 0

        if isinstance(equity.index, pd.DatetimeIndex):
            trough_date = equity.index[trough_pos]
            peak_date = equity.index[peak_pos]
            duration = int((trough_date - peak_date).days)
        else:
            duration = trough_pos - peak_pos

        return max_dd, max(duration, 0)

    def calmar(self, equity: pd.Series) -> float:
        """Calmar ratio: CAGR / |max_drawdown|."""
        cagr_val = self.cagr(equity)
        max_dd, _ = self.max_drawdown(equity)
        if abs(max_dd) < 1e-10:
            return 0.0
        return float(cagr_val / abs(max_dd))

    def cagr(self, equity: pd.Series) -> float:
        """Compound Annual Growth Rate."""
        equity = equity.dropna()
        if len(equity) < 2 or float(equity.iloc[0]) <= 0:
            return 0.0
        n_years = len(equity) / TRADING_DAYS
        if n_years <= 0:
            return 0.0
        return float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / n_years) - 1.0)

    def beta_alpha(
        self,
        returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> tuple[float, float]:
        """
        Compute beta and annualized alpha vs a benchmark via OLS.

        Args:
            returns: Strategy daily return series.
            benchmark_returns: Benchmark daily return series.

        Returns:
            Tuple of (beta, annualized_alpha).
        """
        r_s, b_s = returns.align(benchmark_returns, join="inner")
        r_s = r_s.dropna()
        b_s = b_s.reindex(r_s.index).dropna()
        r_s = r_s.reindex(b_s.index).dropna()
        if len(r_s) < 10:
            return 0.0, 0.0
        r = r_s.to_numpy(dtype=float)
        b = b_s.to_numpy(dtype=float)
        cov_matrix = np.cov(r, b)
        bench_var = float(cov_matrix[1, 1])
        if bench_var < 1e-10:
            return 0.0, 0.0
        beta = float(cov_matrix[0, 1] / bench_var)
        # Jensen's alpha: daily alpha * 252 to annualize
        daily_alpha = float(r.mean()) - beta * float(b.mean())
        return beta, float(daily_alpha * TRADING_DAYS)

    def regime_breakdown(
        self,
        returns: pd.Series,
        regimes: pd.Series,
    ) -> dict:
        """
        Compute per-regime return, volatility, Sharpe, and time allocation.

        Args:
            returns: Daily return series.
            regimes: Series of regime labels aligned to returns.

        Returns:
            Dict {regime_name: {annualized_return, annualized_vol, sharpe, pct_time, n_bars}}.
        """
        regimes = regimes.reindex(returns.index).fillna("UNKNOWN")
        total_bars = max(len(returns), 1)
        result: dict = {}

        for regime_name in sorted(regimes.unique()):
            mask = regimes == regime_name
            r = returns[mask]
            if len(r) < 2:
                continue
            ann_ret = float(r.mean() * TRADING_DAYS)
            ann_vol = float(r.std() * np.sqrt(TRADING_DAYS))
            sharpe = ann_ret / max(ann_vol, 1e-10)
            result[regime_name] = {
                "annualized_return": ann_ret,
                "annualized_vol": ann_vol,
                "sharpe": round(sharpe, 4),
                "pct_time": round(float(mask.sum() / total_bars), 4),
                "n_bars": int(mask.sum()),
            }

        return result

    # ------------------------------------------------------------------
    # Report output
    # ------------------------------------------------------------------

    def generate_html_report(
        self,
        report: PerformanceReport,
        output_path: str,
    ) -> None:
        """
        Render a self-contained HTML performance report.

        Args:
            report: Completed PerformanceReport dataclass.
            output_path: File path for the HTML output.
        """
        data = asdict(report)

        def _pct(v: float) -> str:
            return f"{v * 100:.2f}%"

        def _ratio(v: float) -> str:
            return f"{v:.3f}"

        summary_rows = [
            ("Total Return",            _pct(data["total_return"])),
            ("CAGR",                    _pct(data["cagr"])),
            ("Benchmark Return",        _pct(data["benchmark_return"])),
            ("Sharpe Ratio",            _ratio(data["sharpe_ratio"])),
            ("Sortino Ratio",           _ratio(data["sortino_ratio"])),
            ("Calmar Ratio",            _ratio(data["calmar_ratio"])),
            ("Max Drawdown",            _pct(data["max_drawdown"])),
            ("Max DD Duration (days)",  str(data["max_drawdown_duration_days"])),
            ("Win Rate",                _pct(data["win_rate"])),
            ("Profit Factor",           _ratio(data["profit_factor"])),
            ("Beta",                    _ratio(data["beta"])),
            ("Alpha (annualized)",      _pct(data["alpha"])),
            ("Information Ratio",       _ratio(data["information_ratio"])),
        ]

        summary_html = "\n".join(
            f"<tr><td>{k}</td><td class='val'>{v}</td></tr>"
            for k, v in summary_rows
        )

        regime_html = ""
        for rname, rd in data["regime_breakdown"].items():
            regime_html += (
                f"<tr>"
                f"<td>{rname}</td>"
                f"<td class='val'>{_pct(rd['annualized_return'])}</td>"
                f"<td class='val'>{_pct(rd['annualized_vol'])}</td>"
                f"<td class='val'>{_ratio(rd['sharpe'])}</td>"
                f"<td class='val'>{_pct(rd['pct_time'])}</td>"
                f"<td class='val'>{rd['n_bars']}</td>"
                f"</tr>"
            )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Regime Trader — Backtest Report</title>
<style>
  body {{ font-family: 'Courier New', monospace; background: #0d0d0d; color: #d0d0d0; padding: 2.5em; }}
  h1 {{ color: #5af; border-bottom: 1px solid #333; padding-bottom: 0.4em; }}
  h2 {{ color: #adf; margin-top: 2em; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 800px; margin-bottom: 2em; }}
  th, td {{ border: 1px solid #2a2a2a; padding: 7px 14px; text-align: left; }}
  th {{ background: #141428; color: #5af; font-weight: normal; letter-spacing: 0.05em; }}
  tr:nth-child(even) {{ background: #111; }}
  td.val {{ color: #9f9; text-align: right; font-weight: bold; }}
  .footer {{ color: #555; font-size: 0.8em; margin-top: 3em; }}
</style>
</head>
<body>
<h1>Regime Trader — Backtest Performance Report</h1>

<h2>Summary Metrics</h2>
<table>
  <tr><th>Metric</th><th>Value</th></tr>
  {summary_html}
</table>

<h2>Regime Breakdown</h2>
<table>
  <tr>
    <th>Regime</th>
    <th>Ann. Return</th>
    <th>Ann. Volatility</th>
    <th>Sharpe</th>
    <th>% Time</th>
    <th>Bars</th>
  </tr>
  {regime_html}
</table>

<p class="footer">Generated by regime-trader &mdash; for educational purposes only.</p>
</body>
</html>"""

        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(html)
        logger.info("HTML performance report written to %s.", output_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _trade_stats(
        self, trades: pd.DataFrame, daily_returns: pd.Series
    ) -> tuple[float, float]:
        """
        Return (win_rate, profit_factor).
        Uses trade-level PnL if available, otherwise daily return days.
        """
        if (
            len(trades) > 0
            and "pnl" in trades.columns
            and trades["pnl"].notna().any()
            and (trades["pnl"] != 0).any()
        ):
            pnl = trades["pnl"].dropna()
            wins = pnl[pnl > 0]
            losses = pnl[pnl <= 0]
            win_rate = float(len(wins) / max(len(pnl), 1))
            profit_factor = float(wins.sum() / max(abs(losses.sum()), 1e-10))
            return win_rate, profit_factor

        # Fallback: daily return days
        pos = daily_returns[daily_returns > 0]
        neg = daily_returns[daily_returns <= 0]
        win_rate = float(len(pos) / max(len(daily_returns), 1))
        profit_factor = float(pos.sum() / max(abs(neg.sum()), 1e-10))
        return win_rate, profit_factor
