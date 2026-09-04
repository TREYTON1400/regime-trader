"""
backtester.py
Walk-forward backtester for regime-based portfolio allocation.
Trains HMM on rolling in-sample windows, evaluates on strict out-of-sample.
No look-ahead bias by design: forward algorithm only, 1-bar fill delay.
"""
import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from core.feature_engineering import FeatureEngineer
from core.hmm_engine import HMMEngine, RegimeInfo, RegimeState

logger = logging.getLogger(__name__)


@dataclass
class BacktestFold:
    """Results for a single walk-forward fold."""
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    equity_curve: pd.Series = field(default_factory=pd.Series)
    trades: pd.DataFrame = field(default_factory=pd.DataFrame)
    regime_series: pd.Series = field(default_factory=pd.Series)
    n_regimes: int = 0
    bic: float = float("inf")


@dataclass
class BacktestResult:
    """Aggregated results across all walk-forward folds."""
    folds: list[BacktestFold]
    equity_curve: pd.Series        # Full concatenated OOS curve
    benchmark_curve: pd.Series     # Buy-and-hold primary symbol
    metrics: dict                  # All performance metrics from PerformanceAnalyzer
    regime_series: pd.Series       # Full OOS regime sequence


class WalkForwardBacktester:
    """
    Runs walk-forward validation with configurable train/test/step windows.
    Enforces strict temporal separation between training and test data.

    Walk-forward process:
      1. Compute features for the primary symbol over the full history.
      2. generate_folds() slices the valid-feature index into (train, test) pairs.
      3. For each fold, _run_fold() trains HMM on the IS feature slice,
         runs batch_predict (forward algorithm) on IS+OOS combined, then
         simulates daily portfolio allocation on the OOS slice.
      4. Fold equity curves are concatenated into the full out-of-sample curve.
      5. PerformanceAnalyzer computes final metrics.

    Look-ahead controls:
      - Features: rolling z-score is backward-looking — computing on the full
        dataset gives identical values to computing bar-by-bar (no leak).
      - Regimes: batch_predict uses the causal forward algorithm (not Viterbi).
      - Execution: signal at bar N → fill at bar N+1 open (1-bar delay).
      - Scaler: no separate StandardScaler fitted on OOS data.
    """

    def __init__(self, config: dict) -> None:
        """
        Accept either the full settings dict or just the 'backtest' sub-section.

        Args:
            config: Full settings dict (preferred) or 'backtest' sub-section.
        """
        bt = config.get("backtest", config)
        self.train_window: int = int(bt.get("train_window", 252))
        self.test_window: int  = int(bt.get("test_window", 126))
        self.step_size: int    = int(bt.get("step_size", 126))
        self.slippage_pct: float  = float(bt.get("slippage_pct", 0.0005))
        self.initial_capital: float = float(bt.get("initial_capital", 100_000))
        self.risk_free_rate: float  = float(bt.get("risk_free_rate", 0.045))

        self._hmm_cfg: dict      = config.get("hmm", {})
        self._strategy_cfg: dict = config.get("strategy", {})
        self._full_cfg: dict     = config

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(
        self,
        data: dict[str, pd.DataFrame],
        symbols: list[str],
    ) -> BacktestResult:
        """
        Execute the full walk-forward backtest.

        Args:
            data: Dict {symbol: OHLCV DataFrame} covering the full history.
                  Each DataFrame must have columns: open, high, low, close, volume.
                  The first symbol is the primary market proxy for regime detection.
            symbols: Trading universe to include.

        Returns:
            BacktestResult with all fold details and aggregate metrics.
        """
        primary = symbols[0]
        if primary not in data:
            raise ValueError(f"Primary symbol '{primary}' not in data.")

        # Align all symbols to common date index
        aligned = self._align_data(data, symbols)

        # Compute features once for the primary symbol (forward-only, no look-ahead)
        fe = FeatureEngineer(self._full_cfg)
        primary_features = fe.compute_features(aligned[primary])
        if len(primary_features) < self.train_window + self.test_window:
            raise ValueError(
                f"Not enough valid feature bars ({len(primary_features)}) for even one fold. "
                f"Need at least {self.train_window + self.test_window}. "
                "Provide more raw data (feature warmup requires ~450 bars)."
            )

        folds_def = self.generate_folds(primary_features.index)
        if not folds_def:
            raise ValueError("generate_folds returned no folds.")

        logger.info(
            "Walk-forward: %d folds | IS=%d OOS=%d step=%d | primary=%s | symbols=%s",
            len(folds_def), self.train_window, self.test_window,
            self.step_size, primary, symbols,
        )

        completed: list[BacktestFold] = []
        equity_parts: list[pd.Series] = []
        regime_parts: list[pd.Series] = []
        carry = self.initial_capital

        for idx, bounds in enumerate(folds_def):
            fold = BacktestFold(*bounds)
            try:
                fold = self._run_fold(fold, aligned, symbols, primary_features, carry)
                if len(fold.equity_curve) > 0:
                    carry = float(fold.equity_curve.iloc[-1])
                    equity_parts.append(fold.equity_curve)
                    regime_parts.append(fold.regime_series)
                completed.append(fold)
                logger.info(
                    "Fold %d/%d | n_regimes=%d BIC=%.1f | OOS bars=%d | end equity=%.0f",
                    idx + 1, len(folds_def), fold.n_regimes,
                    fold.bic, len(fold.equity_curve), carry,
                )
            except Exception as exc:
                logger.error("Fold %d failed: %s", idx + 1, exc, exc_info=True)

        if not equity_parts:
            raise RuntimeError("All walk-forward folds failed — no equity curve produced.")

        full_equity = pd.concat(equity_parts).sort_index()
        full_equity.name = "equity"
        full_regime = pd.concat(regime_parts).sort_index() if regime_parts else pd.Series(dtype=str)
        full_regime.name = "regime"

        # Benchmark: buy-and-hold primary symbol from first OOS bar
        first_date = full_equity.index[0]
        bh_price = float(aligned[primary].loc[first_date, "close"])
        bh_shares = self.initial_capital / bh_price
        bh_curve = aligned[primary].loc[full_equity.index, "close"] * bh_shares
        bh_curve = bh_curve.rename("benchmark")

        # Aggregate all trades
        trade_frames = [f.trades for f in completed if len(f.trades) > 0]
        all_trades = pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame(
            columns=["date", "symbol", "side", "qty", "price", "pnl"]
        )

        # Performance metrics
        from core.performance import PerformanceAnalyzer
        from dataclasses import asdict
        analyzer = PerformanceAnalyzer(self.risk_free_rate)
        report = analyzer.compute(full_equity, bh_curve, all_trades, full_regime)

        return BacktestResult(
            folds=completed,
            equity_curve=full_equity,
            benchmark_curve=bh_curve,
            metrics=asdict(report),
            regime_series=full_regime,
        )

    def generate_folds(self, index: pd.DatetimeIndex) -> list[tuple]:
        """
        Slice the valid-feature index into (train_start, train_end, test_start, test_end).

        Folds do not overlap in the test period. Train windows overlap when
        step_size < train_window (rolling window approach).

        Args:
            index: DatetimeIndex of valid feature bars (after rolling-window warmup).

        Returns:
            List of (train_start, train_end, test_start, test_end) Timestamp tuples.
        """
        n = len(index)
        folds: list[tuple] = []
        start = 0
        while start + self.train_window + self.test_window <= n:
            tr_start = index[start]
            tr_end   = index[start + self.train_window - 1]
            te_start = index[start + self.train_window]
            te_end   = index[min(start + self.train_window + self.test_window - 1, n - 1)]
            folds.append((tr_start, tr_end, te_start, te_end))
            start += self.step_size
        return folds

    def run_fold(
        self,
        fold: BacktestFold,
        data: dict[str, pd.DataFrame],
    ) -> BacktestFold:
        """
        Public wrapper for _run_fold. Computes features internally.

        Args:
            fold: BacktestFold with train/test date boundaries set.
            data: Full OHLCV data for all symbols.

        Returns:
            Completed BacktestFold.
        """
        symbols = list(data.keys())
        aligned = self._align_data(data, symbols)
        fe = FeatureEngineer(self._full_cfg)
        primary_features = fe.compute_features(aligned[symbols[0]])
        return self._run_fold(fold, aligned, symbols, primary_features, self.initial_capital)

    def apply_slippage(self, price: float, side: str) -> float:
        """
        Apply one-way slippage to an execution price.

        Args:
            price: Mid-market price.
            side: 'buy' (price increases) or 'sell' (price decreases).

        Returns:
            Adjusted execution price.
        """
        if side == "buy":
            return price * (1.0 + self.slippage_pct)
        return price * (1.0 - self.slippage_pct)

    def simulate_day(
        self,
        date: str,
        model: object,
        allocator: object,
        portfolio: dict,
    ) -> dict:
        """Legacy single-day hook — not used in walk-forward simulation."""
        del date, model, allocator, portfolio
        raise NotImplementedError("Use run() for walk-forward backtesting.")

    # ------------------------------------------------------------------
    # Core fold simulation
    # ------------------------------------------------------------------

    def _run_fold(
        self,
        fold: BacktestFold,
        data: dict[str, pd.DataFrame],
        symbols: list[str],
        primary_features: pd.DataFrame,
        start_equity: float,
    ) -> BacktestFold:
        """
        Train HMM on IS feature slice, simulate portfolio allocation on OOS bars.

        IS features: last `train_window` valid rows up to fold.train_end.
        OOS features: rows from fold.test_start to fold.test_end.
        Regime detection: batch_predict on IS+OOS combined (causal forward algorithm).
        """
        min_bars = self._hmm_cfg.get("min_train_bars", 252)

        # IS features — last train_window valid rows ending at train_end
        is_all = primary_features.loc[:fold.train_end].dropna()
        is_features = (
            is_all.iloc[-self.train_window:]
            if len(is_all) >= self.train_window
            else is_all
        )
        if len(is_features) < min_bars:
            raise ValueError(
                f"IS too short after warmup: {len(is_features)} < {min_bars} bars."
            )

        # OOS features
        oos_features = primary_features.loc[fold.test_start:fold.test_end].dropna()
        if len(oos_features) == 0:
            raise ValueError("OOS feature slice is empty.")

        # Train HMM on IS data only
        engine = HMMEngine(self._hmm_cfg)
        engine.fit(is_features)
        fold.n_regimes = engine.n_regimes
        fold.bic = engine.bic

        # Regime states for IS + OOS (forward algorithm — causal, no look-ahead)
        combined = pd.concat([is_features, oos_features])
        all_states = engine.batch_predict(combined)
        oos_states = all_states[len(is_features):]   # OOS portion only

        # OOS bar-by-bar portfolio simulation
        oos_dates = oos_features.index
        active_syms = [s for s in symbols if s in data]

        # Typed as dict[str, float] so portfolio.get() always returns float
        portfolio: dict[str, float] = {sym: 0.0 for sym in active_syms}
        portfolio["cash"] = start_equity
        pending_weights: Optional[dict[str, float]] = None

        equity_rec: dict[pd.Timestamp, float] = {}
        regime_rec: dict[pd.Timestamp, str] = {}
        trade_log: list[dict] = []

        min_conf = self._hmm_cfg.get("min_confidence", 0.55)
        unc_mult = self._strategy_cfg.get("uncertainty_size_mult", 0.50)
        regime_infos = list(engine.regime_info.values())

        for date, state in zip(oos_dates, oos_states):
            # Fill delay: execute yesterday's signal at today's open
            if pending_weights is not None:
                self._execute_rebalance(
                    portfolio, pending_weights, data, date, trade_log, "open"
                )
                pending_weights = None

            # Mark-to-market at today's close
            equity = self._equity(portfolio, data, date, "close")
            equity_rec[date] = equity
            regime_rec[date] = state.label

            # Target allocation from regime volatility rank
            target_alloc = self._regime_to_alloc(state, regime_infos)

            # Uncertainty discount (low confidence, flickering, or unconfirmed)
            uncertain = (
                state.probability < min_conf
                or state.is_flickering
                or not state.is_confirmed
            )
            if uncertain:
                target_alloc *= unc_mult

            # Equal-weight across active symbols
            per_sym = target_alloc / max(len(active_syms), 1)
            target_weights = {sym: per_sym for sym in active_syms}

            # Queue rebalance if any symbol's weight drifts beyond threshold
            if self._needs_rebalance(portfolio, target_weights, data, date, equity):
                pending_weights = target_weights

        fold.equity_curve  = pd.Series(equity_rec, name="equity")
        fold.regime_series = pd.Series(regime_rec, name="regime")
        fold.trades = (
            pd.DataFrame(trade_log)
            if trade_log
            else pd.DataFrame(columns=["date", "symbol", "side", "qty", "price", "pnl"])
        )
        return fold

    # ------------------------------------------------------------------
    # Portfolio helpers
    # ------------------------------------------------------------------

    def _execute_rebalance(
        self,
        portfolio: dict[str, float],
        target_weights: dict[str, float],
        data: dict[str, pd.DataFrame],
        date: pd.Timestamp,
        trade_log: list[dict],
        price_col: str,
    ) -> None:
        """
        Rebalance portfolio to target weights at date's open (or close) price.

        Allocation math per symbol:
            equity      = cash + Σ shares_i * price_i
            target_val  = equity * target_weight
            target_shr  = int(target_val / price)
            delta       = target_shr - current_shr
            cash       -= delta * fill_price
            shares_i    = target_shr
        """
        # Compute current equity at fill price to size orders correctly
        prices: dict[str, float] = {}
        eq = float(portfolio.get("cash", 0.0))
        for sym in target_weights:
            px = self._price(sym, data, date, price_col)
            if px is not None and px > 0:
                prices[sym] = px
                eq += portfolio.get(sym, 0) * px

        if eq <= 0:
            return

        for sym, target_w in target_weights.items():
            px = prices.get(sym)
            if px is None or px <= 0:
                continue

            target_val = eq * target_w
            target_shr = float(int(target_val / px))   # whole shares, stored as float
            current_shr = portfolio.get(sym, 0.0)
            delta = target_shr - current_shr

            if abs(delta) < 0.5:
                continue

            side = "buy" if delta > 0 else "sell"
            fill = self.apply_slippage(px, side)
            cost = delta * fill  # negative when selling (cash inflow)

            # Cash guard: can't spend more than available for buys
            cash_avail = portfolio.get("cash", 0.0)
            if delta > 0 and cash_avail < cost:
                affordable = float(int(cash_avail / fill))
                if affordable < 1.0:
                    continue
                delta = affordable
                cost = delta * fill

            portfolio["cash"] = portfolio.get("cash", 0.0) - cost
            portfolio[sym] = current_shr + delta

            trade_log.append({
                "date":   date,
                "symbol": sym,
                "side":   side,
                "qty":    abs(delta),
                "price":  fill,
                "pnl":    0.0,   # cost-basis PnL not tracked; metrics use equity curve
            })

    def _equity(
        self,
        portfolio: dict[str, float],
        data: dict[str, pd.DataFrame],
        date: pd.Timestamp,
        price_col: str,
    ) -> float:
        """Cash + Σ shares_i * price_i."""
        total = float(portfolio.get("cash", 0.0))
        for sym, shares in portfolio.items():
            if sym == "cash" or shares == 0:
                continue
            px = self._price(sym, data, date, price_col)
            if px is not None and px > 0:
                total += shares * px
        return total

    def _needs_rebalance(
        self,
        portfolio: dict[str, float],
        target_weights: dict[str, float],
        data: dict[str, pd.DataFrame],
        date: pd.Timestamp,
        equity: float,
    ) -> bool:
        """True if any symbol's actual weight drifts beyond rebalance_threshold."""
        if equity <= 0:
            return True
        threshold = float(self._strategy_cfg.get("rebalance_threshold", 0.10))
        for sym, target_w in target_weights.items():
            px = self._price(sym, data, date, "close")
            if px is None or px <= 0:
                continue
            current_shr = portfolio.get(sym, 0.0)
            # Always enter a new position when target > 0 and no shares held
            if target_w > 0 and current_shr == 0.0:
                return True
            actual_w = (current_shr * px) / equity
            if abs(actual_w - target_w) > threshold:
                return True
        return False

    def _regime_to_alloc(
        self,
        state: RegimeState,
        regime_infos: list[RegimeInfo],
    ) -> float:
        """
        Map the current regime's volatility rank to a target equity allocation.

        Rank 0.0 (lowest vol) → low_vol_allocation (0.95)
        Rank 1.0 (highest vol) → high_vol_allocation (0.60)
        """
        if not regime_infos:
            return 0.60

        sc = self._strategy_cfg
        sorted_by_vol = sorted(regime_infos, key=lambda r: r.expected_volatility)
        n = len(sorted_by_vol)

        current = next(
            (r for r in sorted_by_vol if r.regime_name == state.label), None
        )
        if current is None:
            return sc.get("high_vol_allocation", 0.60)

        rank = sorted_by_vol.index(current)
        pos = rank / max(n - 1, 1)          # 0.0 = calmest, 1.0 = most volatile

        if pos <= 0.33:
            return float(sc.get("low_vol_allocation", 0.95))
        if pos >= 0.67:
            return float(sc.get("high_vol_allocation", 0.60))
        # Mid-vol: average of trend / no-trend allocations
        mid_high = float(sc.get("mid_vol_allocation_trend", 0.95))
        mid_low  = float(sc.get("mid_vol_allocation_no_trend", 0.60))
        return (mid_high + mid_low) / 2.0

    def _price(
        self,
        sym: str,
        data: dict[str, pd.DataFrame],
        date: pd.Timestamp,
        col: str,
    ) -> Optional[float]:
        """Return price for sym at date; falls back to most recent prior bar."""
        df = data.get(sym)
        if df is None:
            return None
        if date in df.index:
            return float(df.at[date, col])
        prior = df.index[df.index < date]
        if len(prior) == 0:
            return None
        return float(df.at[prior[-1], col])

    @staticmethod
    def _align_data(
        data: dict[str, pd.DataFrame],
        symbols: list[str],
    ) -> dict[str, pd.DataFrame]:
        """Reindex all symbol DataFrames to the intersection of their date indices."""
        common: Optional[pd.DatetimeIndex] = None
        for sym in symbols:
            if sym in data:
                idx = data[sym].index
                if isinstance(idx, pd.DatetimeIndex):
                    common = idx if common is None else common.intersection(idx)  # type: ignore[arg-type]
        if common is None or len(common) == 0:
            raise ValueError("No common dates found across symbols.")
        return {
            sym: data[sym].reindex(common).ffill()
            for sym in symbols
            if sym in data
        }
