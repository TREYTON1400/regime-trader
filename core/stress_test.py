"""
stress_test.py
Monte Carlo stress tests for regime-trader backtest results.

Three stress scenarios:
  1. Crash injection  — random gap-down shocks applied to the equity curve.
  2. Gap risk         — overnight gaps scaled to realized ATR.
  3. Regime misclassification — random regime-label errors, impact on allocation.
"""
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.performance import PerformanceAnalyzer

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


@dataclass
class StressResult:
    """Summary statistics from a Monte Carlo stress scenario."""
    scenario: str
    n_scenarios: int
    worst_total_return: float
    median_total_return: float
    worst_max_drawdown: float       # most negative
    median_max_drawdown: float
    worst_sharpe: float
    median_sharpe: float
    pct_scenarios_below_zero: float
    percentile_5_return: float      # 5th-percentile total return


@dataclass
class AllStressResults:
    """Container for all three stress scenarios."""
    crash_injection: StressResult
    gap_risk: StressResult
    regime_misclass: StressResult
    base_total_return: float
    base_max_drawdown: float
    base_sharpe: float


class StressTester:
    """
    Applies synthetic shocks to a backtested equity curve and reports
    worst-case / median / percentile outcomes across Monte Carlo scenarios.

    All three stress tests work on the already-computed equity curve — they do
    not re-run the full backtester, which would be prohibitively slow.

    Usage:
        tester = StressTester(risk_free_rate=0.045)
        results = tester.run_all(equity_curve, regime_series, benchmark_curve)
    """

    def __init__(self, risk_free_rate: float = 0.045) -> None:
        self.rfr = risk_free_rate
        self._analyzer = PerformanceAnalyzer(risk_free_rate)

    # ------------------------------------------------------------------
    # Unified entry point
    # ------------------------------------------------------------------

    def run_all(
        self,
        equity: pd.Series,
        regime_series: pd.Series,
        benchmark: pd.Series,
        n_scenarios: int = 100,
        seed: int = 42,
    ) -> AllStressResults:
        """
        Run all three stress tests and return a combined results object.

        Args:
            equity: OOS equity curve from the backtester.
            regime_series: Regime label series aligned to equity.
            benchmark: Buy-and-hold benchmark curve (same index).
            n_scenarios: Monte Carlo sample count per test (default 100).
            seed: Base random seed for reproducibility.

        Returns:
            AllStressResults with three StressResult entries.
        """
        base_rets = equity.pct_change().dropna()
        base_return = float(equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else 0.0
        base_dd, _ = self._analyzer.max_drawdown(equity)
        base_sharpe = self._analyzer.sharpe(base_rets)

        crash = self.crash_injection_mc(equity, n_scenarios=n_scenarios, seed=seed)
        gap = self.gap_risk_mc(equity, n_scenarios=n_scenarios, seed=seed + 1000)
        misclass = self.regime_misclassification_mc(
            equity, regime_series, benchmark,
            n_scenarios=n_scenarios, seed=seed + 2000,
        )

        return AllStressResults(
            crash_injection=crash,
            gap_risk=gap,
            regime_misclass=misclass,
            base_total_return=base_return,
            base_max_drawdown=base_dd,
            base_sharpe=base_sharpe,
        )

    # ------------------------------------------------------------------
    # Scenario 1 — Crash injection
    # ------------------------------------------------------------------

    def crash_injection_mc(
        self,
        equity: pd.Series,
        n_scenarios: int = 100,
        min_crash: float = -0.05,
        max_crash: float = -0.15,
        n_crashes: int = 3,
        seed: int = 42,
    ) -> StressResult:
        """
        Randomly inject gap-down crashes into the equity curve.

        For each scenario: pick `n_crashes` random bars and apply a multiplicative
        shock in [min_crash, max_crash]. The shock propagates to all subsequent bars
        (i.e., equity permanently steps down at each crash bar).

        Args:
            equity: OOS equity curve.
            n_scenarios: Number of Monte Carlo draws.
            min_crash: Mildest single crash (e.g., -0.05 = -5%).
            max_crash: Severest single crash (e.g., -0.15 = -15%).
            n_crashes: Number of crash events per scenario.
            seed: Random seed.

        Returns:
            StressResult with aggregate statistics across all scenarios.
        """
        rng = np.random.default_rng(seed)
        n = len(equity)
        eq_vals = equity.to_numpy(dtype=float)

        returns: list[float] = []
        drawdowns: list[float] = []
        sharpes: list[float] = []

        for _ in range(n_scenarios):
            shocked = eq_vals.copy()
            crash_bars = sorted(rng.integers(1, n, size=n_crashes).tolist())
            for bar in crash_bars:
                factor = 1.0 + float(rng.uniform(min_crash, max_crash))
                shocked[bar:] *= factor

            eq_s = pd.Series(shocked, index=equity.index)
            ret_s = eq_s.pct_change().dropna()

            total_ret = float(eq_s.iloc[-1] / eq_s.iloc[0] - 1)
            dd, _ = self._analyzer.max_drawdown(eq_s)
            sh = self._analyzer.sharpe(ret_s)

            returns.append(total_ret)
            drawdowns.append(dd)
            sharpes.append(sh)

        return self._summarize("crash_injection", n_scenarios, returns, drawdowns, sharpes)

    # ------------------------------------------------------------------
    # Scenario 2 — Overnight gap risk
    # ------------------------------------------------------------------

    def gap_risk_mc(
        self,
        equity: pd.Series,
        n_scenarios: int = 100,
        min_gap_mult: float = 2.0,
        max_gap_mult: float = 5.0,
        n_gaps: int = 5,
        seed: int = 42,
    ) -> StressResult:
        """
        Inject overnight gaps scaled to the realized daily return volatility (ATR proxy).

        Each gap = direction * gap_mult * realized_vol_daily, applied as a
        multiplicative shock at a random bar. Direction is random (up or down).

        Args:
            equity: OOS equity curve.
            n_scenarios: Number of Monte Carlo draws.
            min_gap_mult: Minimum ATR multiple per gap (e.g., 2x).
            max_gap_mult: Maximum ATR multiple per gap (e.g., 5x).
            n_gaps: Number of gap events per scenario.
            seed: Random seed.

        Returns:
            StressResult with aggregate statistics.
        """
        rng = np.random.default_rng(seed)
        n = len(equity)
        eq_vals = equity.to_numpy(dtype=float)
        daily_rets = np.diff(eq_vals) / (eq_vals[:-1] + 1e-10)
        realized_vol = float(np.std(daily_rets))

        returns: list[float] = []
        drawdowns: list[float] = []
        sharpes: list[float] = []

        for _ in range(n_scenarios):
            shocked = eq_vals.copy()
            gap_bars = sorted(rng.integers(1, n, size=n_gaps).tolist())
            for bar in gap_bars:
                mult = float(rng.uniform(min_gap_mult, max_gap_mult))
                # Gaps are always adverse (downward) for conservative stress
                factor = 1.0 - mult * realized_vol
                factor = max(factor, 0.5)   # cap at -50% per event
                shocked[bar:] *= factor

            eq_s = pd.Series(shocked, index=equity.index)
            ret_s = eq_s.pct_change().dropna()

            returns.append(float(eq_s.iloc[-1] / eq_s.iloc[0] - 1))
            dd, _ = self._analyzer.max_drawdown(eq_s)
            drawdowns.append(dd)
            sharpes.append(self._analyzer.sharpe(ret_s))

        return self._summarize("gap_risk", n_scenarios, returns, drawdowns, sharpes)

    # ------------------------------------------------------------------
    # Scenario 3 — Regime misclassification
    # ------------------------------------------------------------------

    def regime_misclassification_mc(
        self,
        equity: pd.Series,
        regime_series: pd.Series,
        benchmark: pd.Series,
        n_scenarios: int = 100,
        error_rate: float = 0.15,
        seed: int = 42,
    ) -> StressResult:
        """
        Randomly corrupt regime labels and estimate the equity impact.

        Misclassified bars have their allocation replaced by the complement:
        the portfolio return on those bars is swapped with the benchmark return.
        This approximates what happens when the HMM consistently emits wrong labels.

        Args:
            equity: OOS equity curve (strategy).
            regime_series: Regime label series aligned to equity.
            benchmark: Buy-and-hold benchmark curve (same index).
            n_scenarios: Number of Monte Carlo draws.
            error_rate: Fraction of bars where regime label is wrong.
            seed: Random seed.

        Returns:
            StressResult with aggregate statistics.
        """
        rng = np.random.default_rng(seed)

        # Daily returns
        strategy_rets = equity.pct_change().dropna()
        bench_rets = benchmark.reindex(strategy_rets.index).ffill().pct_change().dropna()

        # Align
        s_rets, b_rets = strategy_rets.align(bench_rets, join="inner")
        s_arr = s_rets.to_numpy(dtype=float)
        b_arr = b_rets.to_numpy(dtype=float)
        n = len(s_arr)

        if n < 5:
            logger.warning("Regime misclassification test: too few bars (%d), skipping.", n)
            return self._summarize("regime_misclassification", 0, [0.0], [0.0], [0.0])

        returns: list[float] = []
        drawdowns: list[float] = []
        sharpes: list[float] = []
        init_eq = float(equity.iloc[0])

        for _ in range(n_scenarios):
            # Randomly select error_rate fraction of bars to corrupt
            n_errors = max(1, int(error_rate * n))
            error_bars = rng.integers(0, n, size=n_errors)

            # Shocked returns: on error bars, replace strategy return with benchmark
            shocked_rets = s_arr.copy()
            shocked_rets[error_bars] = b_arr[error_bars]

            # Reconstruct equity curve from shocked returns
            eq_vals = init_eq * np.cumprod(1.0 + shocked_rets)
            eq_s = pd.Series(
                np.concatenate([[init_eq], eq_vals]),
                index=[equity.index[0]] + list(s_rets.index),
            )
            ret_s = pd.Series(shocked_rets, index=s_rets.index)

            returns.append(float(eq_s.iloc[-1] / eq_s.iloc[0] - 1))
            dd, _ = self._analyzer.max_drawdown(eq_s)
            drawdowns.append(dd)
            sharpes.append(self._analyzer.sharpe(ret_s))

        return self._summarize(
            "regime_misclassification", n_scenarios, returns, drawdowns, sharpes
        )

    # ------------------------------------------------------------------
    # Report formatting
    # ------------------------------------------------------------------

    def print_report(self, results: AllStressResults) -> None:
        """Print a compact stress test report to stdout."""
        line = "-" * 60

        def _row(label: str, base: float, worst: float, median: float, pct: bool = False) -> str:
            fmt = "{:.1%}" if pct else "{:.3f}"
            return (
                f"  {label:<28}"
                f"  base={fmt.format(base):<10}"
                f"  worst={fmt.format(worst):<10}"
                f"  median={fmt.format(median)}"
            )

        for scenario_name, scenario in [
            ("CRASH INJECTION",       results.crash_injection),
            ("GAP RISK",              results.gap_risk),
            ("REGIME MISCLASS",       results.regime_misclass),
        ]:
            print(f"\n{scenario_name} ({scenario.n_scenarios} scenarios)")
            print(line)
            print(_row(
                "Total Return",
                results.base_total_return,
                scenario.worst_total_return,
                scenario.median_total_return,
                pct=True,
            ))
            print(_row(
                "Max Drawdown",
                results.base_max_drawdown,
                scenario.worst_max_drawdown,
                scenario.median_max_drawdown,
                pct=True,
            ))
            print(_row(
                "Sharpe Ratio",
                results.base_sharpe,
                scenario.worst_sharpe,
                scenario.median_sharpe,
            ))
            print(f"  {'% Scenarios Below 0%':<28}  {scenario.pct_scenarios_below_zero:.1%}")
            print(f"  {'5th-Percentile Return':<28}  {scenario.percentile_5_return:.1%}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _summarize(
        scenario: str,
        n_scenarios: int,
        returns: list[float],
        drawdowns: list[float],
        sharpes: list[float],
    ) -> StressResult:
        """Aggregate MC results into a StressResult."""
        r = np.array(returns, dtype=float)
        d = np.array(drawdowns, dtype=float)
        s = np.array(sharpes, dtype=float)
        return StressResult(
            scenario=scenario,
            n_scenarios=n_scenarios,
            worst_total_return=float(np.min(r)),
            median_total_return=float(np.median(r)),
            worst_max_drawdown=float(np.min(d)),
            median_max_drawdown=float(np.median(d)),
            worst_sharpe=float(np.min(s)),
            median_sharpe=float(np.median(s)),
            pct_scenarios_below_zero=float(np.mean(r < 0.0)),
            percentile_5_return=float(np.percentile(r, 5)),
        )
