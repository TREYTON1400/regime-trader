"""
backtester.py
Walk-forward backtester for regime-based portfolio allocation.
Trains HMM on rolling in-sample windows, evaluates on strict out-of-sample.
No look-ahead bias by design: forward algorithm only, 1-bar fill delay.

F12 S2: portfolio decisions (targets, BUY sizing, reductions, hysteresis,
caps, minimums, pending commitments, reconciliation) come from the pure S1
core `core.portfolio_decision`. Results are a PROPOSED-CONTRACT BACKTEST,
NOT PRODUCTION PARITY: production is not yet wired to S1 (slice S6), live
gates are not simulated, crypto is excluded and fees are not modelled.
"""
import logging
from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal
from typing import Optional

import pandas as pd

from core import portfolio_decision as pdc
from core.feature_engineering import FeatureEngineer
from core.hmm_engine import HMMEngine, RegimeInfo, RegimeState
from core.regime_strategies import _compute_atr

logger = logging.getLogger(__name__)

_TRADE_COLUMNS = ["date", "symbol", "side", "qty", "price", "pnl",
                  "limit_price", "decision_date", "fill_above_reservation"]
_DECISION_COLUMNS = ["date", "symbol", "tier", "uncertain", "target_weight", "mark",
                     "equity", "reduction_reason", "action", "quantity", "reason",
                     "binding", "full_close_order"]

EVALUATION_LABEL = "proposed-contract backtest — not production parity"
ASSET_SCOPE = "equity-only"

# Circuit breaker is not simulated: always CLEAR (W_cap multiplier 1).
_CB_CLEAR = Decimal(1)
_CENT = Decimal("0.01")

# Explicit simulator assumptions, attached to every BacktestResult.
SIMULATOR_ASSUMPTIONS = {
    "decision_time": "close of OOS bar N, using bar N's forward-filtered regime",
    "decision_mark": "close(N); ATR(14) from bars <= N (live _compute_atr)",
    "reservation_limit": "L0 = close(N) x (1 + backtest.slippage_pct)",
    "fill": "full quantity at open(N+1) x (1 +/- slippage_pct); "
            "a BUY may fill above its reservation on a gap up (flagged per trade)",
    "pending": "only between decision and the next open, including across an "
               "adjacent fold boundary; orders decided on the final evaluated bar are "
               "reported as final_unfilled_orders; no partial/uncertain/absent states",
    "fold_continuity": "one continuous ledger (holdings, cash, S1 cash baseline, "
                       "pending orders) across adjacent OOS folds; non-adjacent "
                       "schedules and failed folds stop the run",
    "reconciliation": "filled orders become RESOLVED S1 orders; every traded "
                      "symbol must reconcile; cash baseline rebased via S1",
    "synthetic_evidence": "simulator-owned ledger only (complete by construction, "
                          "no restart, no external actor); not account evidence",
    "circuit_breaker": "not simulated (cb_mult = 1)",
    "not_simulated": "lock file, breaker, quote gate, duplicate window, daily "
                     "trade cap, correlation, sector, retries/budgets, crypto, fees",
}


BREACH_DEFINITIONS = {
    "reservation_overrun": "a BUY whose fill price (next open x (1 + slippage)) exceeds "
                           "its decision reservation L0 = decision close x (1 + slippage)",
    "position_limit_breach": "after a fill batch, a symbol that received a BUY fill is "
                             "valued (fill-bar open x shares) above W_cap x equity at "
                             "fill-bar open marks; counts excesses caused solely by "
                             "slippage reducing equity (admission is sized on decision-time "
                             "equity with costs excluded); market drift between fills is "
                             "not counted",
    "exposure_limit_breach": "after a fill batch containing a BUY, gross holdings at "
                             "fill-bar open marks exceed max_exposure x equity at those marks",
    "cash_breach": "cash below zero after a fill batch",
    "final_horizon_unfilled": "orders decided on the last evaluated bar of the final fold; "
                              "no next open exists, so they are reported, not filled",
}


def _new_diagnostics() -> dict:
    return {
        "reservation_overruns": 0,
        "reservation_overrun_dollars": Decimal(0),
        "position_limit_breaches": 0,
        "max_position_excess_weight": Decimal(0),
        "exposure_limit_breaches": 0,
        "max_exposure_excess_weight": Decimal(0),
        "cash_breaches": 0,
        "min_cash_after_fill": None,
    }


def _merge_diagnostics(total: dict, part: dict) -> None:
    for key in ("reservation_overruns", "position_limit_breaches",
                "exposure_limit_breaches", "cash_breaches"):
        total[key] += part[key]
    total["reservation_overrun_dollars"] += part["reservation_overrun_dollars"]
    for key in ("max_position_excess_weight", "max_exposure_excess_weight"):
        total[key] = max(total[key], part[key])
    if part["min_cash_after_fill"] is not None:
        cur = total["min_cash_after_fill"]
        total["min_cash_after_fill"] = (part["min_cash_after_fill"] if cur is None
                                        else min(cur, part["min_cash_after_fill"]))


def _public_diagnostics(diag: dict) -> dict:
    """JSON-friendly copy (floats/ints/None) for result metadata."""
    out = {}
    for key, value in diag.items():
        out[key] = float(value) if isinstance(value, Decimal) else value
    return out


def _reduction_mode_label(enabled: bool) -> str:
    return ("enabled (simulator-only; the live O11 reduction gate is unchanged)"
            if enabled else "disabled (O11-literal: no reductions are approved)")


@dataclass
class SimulationState:
    """Continuous simulator ledger carried across walk-forward folds.

    holdings/cash are the simulator's exact ledger; cash_baseline is the S1
    rebased baseline C0; pending holds orders decided at a bar's close that
    fill at the next bar's open (they may cross a fold boundary); last_date
    is the last evaluated bar; diagnostics accumulate breach observations."""
    holdings: dict
    cash: Decimal
    cash_baseline: Decimal
    pending: list = field(default_factory=list)
    last_date: Optional[pd.Timestamp] = None
    diagnostics: dict = field(default_factory=_new_diagnostics)


def result_disclosures(result: "BacktestResult") -> list[str]:
    """Human-readable label, assumptions and breach status for every public
    output (console tables and HTML)."""
    d = result.diagnostics or {}
    breaches = (d.get("position_limit_breaches", 0) + d.get("exposure_limit_breaches", 0)
                + d.get("cash_breaches", 0))
    min_cash = d.get("min_cash_after_fill")
    lines = [
        f"{result.evaluation_label.upper()}",
        f"Universe: {result.asset_scope} (crypto excluded)",
        f"Reduction mode: {result.reduction_mode}",
        "Fills: every approved order fills in full at the next bar's open "
        "+/- slippage (no LIMIT-fill model); a fill can exceed the decision "
        "reservation and breach modeled limits",
        "Fees: excluded (not modelled); results are not after-cost",
        "Live gates not simulated: quote gate, breaker, lock file, duplicate "
        "window, daily trade cap, correlation, sector, retries",
        f"Reservation overruns: {d.get('reservation_overruns', 0)} "
        f"(total ${d.get('reservation_overrun_dollars', 0.0):,.2f}) "
        "-- fill price above the decision reservation; not itself a limit breach",
        f"Limit-breach status: {'BREACHES OBSERVED' if breaches else 'NONE OBSERVED'}",
        f"  Position-limit breaches: {d.get('position_limit_breaches', 0)} "
        f"(max excess {d.get('max_position_excess_weight', 0.0):.4%} of equity)",
        f"  Aggregate-exposure breaches: {d.get('exposure_limit_breaches', 0)} "
        f"(max excess {d.get('max_exposure_excess_weight', 0.0):.4%} of equity)",
        f"  Cash breaches (cash < 0 after fills): {d.get('cash_breaches', 0)}"
        + (f" (min cash ${min_cash:,.2f})" if min_cash is not None else ""),
        f"Final-horizon unfilled orders (no next open): {len(result.final_unfilled_orders)}",
        "Not established by this simulation: risk-constrained, production, "
        "after-cost or profitable performance",
    ]
    return lines


def _simulator_evidence(reductions_enabled: bool) -> pdc.ActivationEvidence:
    """Activation evidence that is true ONLY of the simulator's own ledger.

    inventory_complete: the simulator's ledger is the whole inventory.
    restart_inclusion_proven: a backtest never restarts.
    external_activity_controlled: no external actor exists in the simulator.
    None of these is evidence about any broker account (D2, G-RESTART and
    external-activity control remain unsatisfied for real trading)."""
    return pdc.ActivationEvidence(
        inventory_complete=True,
        restart_inclusion_proven=True,
        external_activity_controlled=True,
        reductions_enabled=reductions_enabled,
    )


def _dec(value, name: str) -> Decimal:
    return pdc.to_decimal(value, name)


def _public_orders(pending: list) -> list[dict]:
    return [
        {"decision_date": o["decision_date"], "symbol": o["symbol"],
         "side": o["side"].value, "qty": float(o["qty"]),
         "limit_price": float(o["limit_price"]) if o["limit_price"] is not None else None}
        for o in pending
    ]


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
    decisions: pd.DataFrame = field(default_factory=pd.DataFrame)
    end_pending: list = field(default_factory=list)       # orders carried out of this fold
    diagnostics: dict = field(default_factory=dict)        # breaches observed in this fold


@dataclass
class BacktestResult:
    """Aggregated results across all walk-forward folds."""
    folds: list[BacktestFold]
    equity_curve: pd.Series        # Full concatenated OOS curve
    benchmark_curve: pd.Series     # Buy-and-hold primary symbol
    metrics: dict                  # All performance metrics from PerformanceAnalyzer
    regime_series: pd.Series       # Full OOS regime sequence
    evaluation_label: str = EVALUATION_LABEL
    asset_scope: str = ASSET_SCOPE
    assumptions: dict = field(default_factory=lambda: dict(SIMULATOR_ASSUMPTIONS))
    reduction_mode: str = "unspecified"
    diagnostics: dict = field(default_factory=dict)
    breach_definitions: dict = field(default_factory=lambda: dict(BREACH_DEFINITIONS))
    final_unfilled_orders: list = field(default_factory=list)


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

    def __init__(self, config: dict, *, f12_reductions_enabled: bool = True) -> None:
        """
        Accept either the full settings dict or just the 'backtest' sub-section.

        Running a backtest requires the full settings dict: the S1 policy is
        read from strategy/broker/risk and missing keys fail closed.

        Args:
            config: Full settings dict (preferred) or 'backtest' sub-section.
            f12_reductions_enabled: simulator reductions (S1 decide_reduction).
                True by default because O11's D4 venue-oversell gate cannot
                arise in the simulator; False gives an O11-literal run in
                which no reduction is ever approved.
        """
        if not isinstance(f12_reductions_enabled, bool):
            raise TypeError("f12_reductions_enabled must be a bool")
        self.f12_reductions_enabled: bool = f12_reductions_enabled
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
        policy = self._decision_policy()
        self._equity_universe(symbols)
        reduction_mode = _reduction_mode_label(self.f12_reductions_enabled)
        logger.warning(
            "F12 %s | %s | reductions %s | next-open full fills | fees not modelled "
            "| live gates not simulated",
            EVALUATION_LABEL, ASSET_SCOPE, reduction_mode,
        )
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
        self._require_adjacent_folds(folds_def, primary_features.index)

        logger.info(
            "Walk-forward: %d folds | IS=%d OOS=%d step=%d | primary=%s | symbols=%s",
            len(folds_def), self.train_window, self.test_window,
            self.step_size, primary, symbols,
        )

        completed: list[BacktestFold] = []
        equity_parts: list[pd.Series] = []
        regime_parts: list[pd.Series] = []
        state = self._new_simulation_state(self.initial_capital)

        for idx, bounds in enumerate(folds_def):
            fold = BacktestFold(*bounds)
            try:
                fold = self._run_fold(fold, aligned, symbols, primary_features, state,
                                      policy)
            except Exception as exc:
                # One continuous ledger: a fold cannot be skipped without
                # losing or inventing state, so a failed fold stops the run.
                raise RuntimeError(
                    f"Fold {idx + 1}/{len(folds_def)} failed; the continuous "
                    f"simulation cannot skip it: {exc}"
                ) from exc
            if len(fold.equity_curve) > 0:
                equity_parts.append(fold.equity_curve)
                regime_parts.append(fold.regime_series)
            completed.append(fold)
            logger.info(
                "Fold %d/%d | n_regimes=%d BIC=%.1f | OOS bars=%d | end equity=%.0f "
                "| carried orders=%d",
                idx + 1, len(folds_def), fold.n_regimes, fold.bic,
                len(fold.equity_curve),
                float(fold.equity_curve.iloc[-1]) if len(fold.equity_curve) else 0.0,
                len(state.pending),
            )

        if not equity_parts:
            raise RuntimeError("No walk-forward fold produced an equity curve.")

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
            columns=_TRADE_COLUMNS
        )

        # Performance metrics
        from core.performance import PerformanceAnalyzer
        from dataclasses import asdict
        analyzer = PerformanceAnalyzer(self.risk_free_rate)
        report = analyzer.compute(full_equity, bh_curve, all_trades, full_regime)

        assumptions = dict(SIMULATOR_ASSUMPTIONS)
        assumptions["reduction_mode"] = reduction_mode
        return BacktestResult(
            folds=completed,
            equity_curve=full_equity,
            benchmark_curve=bh_curve,
            metrics=asdict(report),
            regime_series=full_regime,
            assumptions=assumptions,
            reduction_mode=reduction_mode,
            diagnostics=_public_diagnostics(state.diagnostics),
            final_unfilled_orders=_public_orders(state.pending),
        )

    def generate_folds(self, index: pd.DatetimeIndex) -> list[tuple]:
        """
        Slice the valid-feature index into (train_start, train_end, test_start, test_end).

        Test windows are adjacent when step_size == test_window (the shipped
        schedule); they overlap when step_size < test_window and leave gaps when
        step_size > test_window -- run() refuses both because one continuous
        ledger is ambiguous there. Train windows overlap when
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

    @staticmethod
    def _require_adjacent_folds(folds_def: list[tuple], index: pd.DatetimeIndex) -> None:
        """Continuous carry is defined only when each fold's test window starts on
        the feature bar immediately after the previous fold's test window."""
        for k in range(1, len(folds_def)):
            prev_end = index.get_loc(folds_def[k - 1][3])
            start = index.get_loc(folds_def[k][2])
            if start != prev_end + 1:
                kind = "overlap" if start <= prev_end else "gap"
                raise ValueError(
                    f"walk-forward test windows {k} and {k + 1} are not adjacent "
                    f"({kind}: window {k} ends {folds_def[k - 1][3]}, window {k + 1} "
                    f"starts {folds_def[k][2]}); continuous portfolio carry is "
                    "ambiguous unless step_size == test_window"
                )

    def run_fold(
        self,
        fold: BacktestFold,
        data: dict[str, pd.DataFrame],
        symbols: Optional[list[str]] = None,
    ) -> BacktestFold:
        """
        Public wrapper for _run_fold: one fold from a fresh all-cash ledger.

        Args:
            fold: BacktestFold with train/test date boundaries set.
            data: Full OHLCV data for all symbols.
            symbols: universe in configured order (O1 decision order). When
                omitted, the mapping's insertion order is used.

        Returns:
            Completed BacktestFold; orders decided on its last bar are in
            fold.end_pending (not filled).
        """
        policy = self._decision_policy()
        symbols = list(data.keys()) if symbols is None else list(symbols)
        self._equity_universe(symbols)
        aligned = self._align_data(data, symbols)
        fe = FeatureEngineer(self._full_cfg)
        primary_features = fe.compute_features(aligned[symbols[0]])
        state = self._new_simulation_state(self.initial_capital)
        return self._run_fold(fold, aligned, symbols, primary_features, state, policy)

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
        state: "SimulationState",
        policy: pdc.AllocationPolicy,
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

        # OOS bar-by-bar portfolio simulation via the S1 decision core
        min_conf = self._hmm_cfg.get("min_confidence", 0.55)
        regime_infos = list(engine.regime_info.values())
        regime_inputs = [
            (
                state.label,
                self._regime_tier(state, regime_infos),
                bool(
                    state.probability < min_conf
                    or state.is_flickering
                    or not state.is_confirmed
                ),
            )
            for state in oos_states
        ]
        sim = self._simulate_oos(
            data, symbols, list(oos_features.index), regime_inputs, state, policy
        )
        fold.equity_curve = sim["equity_curve"]
        fold.regime_series = sim["regime_series"]
        fold.trades = sim["trades"]
        fold.decisions = sim["decisions"]
        fold.end_pending = sim["end_pending"]
        fold.diagnostics = sim["diagnostics"]
        return fold

    # ------------------------------------------------------------------
    # Portfolio helpers
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # F12 S2 adapter: S1 decisions on simulator-owned state
    # ------------------------------------------------------------------

    def _decision_policy(self) -> pdc.AllocationPolicy:
        """S1 policy from the full settings dict (missing keys and strategy
        leverage other than 1 are refused by S1, not defaulted here)."""
        return pdc.AllocationPolicy.from_config(self._full_cfg)

    @staticmethod
    def _equity_universe(symbols: list[str]) -> list[str]:
        """O7 equity-only scope: refuse crypto (repository rule: '/' in symbol,
        as MarketData._is_crypto) instead of silently dropping it."""
        crypto = [s for s in symbols if "/" in s]
        if crypto:
            raise ValueError(
                f"F12 {ASSET_SCOPE} backtest: crypto symbols are not supported: {crypto}"
            )
        if len(set(symbols)) != len(symbols):
            raise ValueError("duplicate symbol in backtest universe")
        return list(symbols)

    @staticmethod
    def _regime_tier(
        state: RegimeState,
        regime_infos: list[RegimeInfo],
    ) -> Optional[pdc.Tier]:
        """Volatility-rank tier, same thresholds as the live strategy map:
        rank position <= 0.33 LOW, >= 0.67 HIGH, otherwise MID.
        No regime metadata or an unknown label -> None (S1: unmapped -> high)."""
        if not regime_infos:
            return None
        sorted_by_vol = sorted(regime_infos, key=lambda r: r.expected_volatility)
        current = next(
            (r for r in sorted_by_vol if r.regime_name == state.label), None
        )
        if current is None:
            return None
        pos = sorted_by_vol.index(current) / max(len(sorted_by_vol) - 1, 1)
        if pos <= 0.33:
            return pdc.Tier.LOW
        if pos >= 0.67:
            return pdc.Tier.HIGH
        return pdc.Tier.MID

    def _slipped(self, price: Decimal, side: str) -> Decimal:
        """apply_slippage in Decimal: buy x (1 + slippage_pct), sell x (1 - ...)."""
        slip = _dec(self.slippage_pct, "backtest.slippage_pct")
        if side == "buy":
            return price * (1 + slip)
        return price * (1 - slip)

    @staticmethod
    def _atr(sym: str, data: dict[str, pd.DataFrame], date: pd.Timestamp) -> Decimal:
        """ATR(14) from bars up to and including the decision bar only."""
        bars = data[sym].loc[:date]
        return _dec(_compute_atr(bars), f"atr[{sym}]")

    @staticmethod
    def _snapshot(
        equity: Decimal,
        cash: Decimal,
        cash_baseline: Decimal,
        holdings: dict[str, Decimal],
        marks: dict[str, Decimal],
        pending: list[dict],
        evidence: pdc.ActivationEvidence,
    ) -> pdc.PortfolioSnapshot:
        """No lag in the simulator: baseline = current = held (Hhi = Hlo = Hc).
        Orders approved earlier in this bar are OPEN class-P commitments."""
        positions = []
        for sym, mark in marks.items():
            orders = tuple(
                pdc.TrackedOrder(
                    order_id=o["order_id"],
                    side=o["side"],
                    baseline_class=pdc.BaselineClass.P,
                    state=pdc.OrderState.OPEN,
                    filled_qty=Decimal(0),
                    remaining_qty=o["qty"],
                    limit_price=o["limit_price"],
                )
                for o in pending if o["symbol"] == sym
            )
            positions.append(
                pdc.SymbolPosition(sym, holdings[sym], holdings[sym], mark, orders)
            )
        return pdc.PortfolioSnapshot(
            equity=equity,
            cash=cash,
            cash_baseline=cash_baseline,
            positions=tuple(positions),
            evidence=evidence,
        )

    def _new_simulation_state(self, start_equity) -> SimulationState:
        cash = _dec(start_equity, "start_equity")
        return SimulationState(holdings={}, cash=cash, cash_baseline=cash)

    @staticmethod
    def _require_next_bar(
        data: dict[str, pd.DataFrame],
        primary: str,
        decided: pd.Timestamp,
        fill_date: pd.Timestamp,
    ) -> None:
        """Next-open fills only: the fill bar must be the price bar immediately
        after the decision bar. No skipped or invented bars."""
        index = data[primary].index
        if decided not in index or fill_date not in index:
            raise RuntimeError(
                f"pending orders decided {decided} cannot fill on {fill_date}: "
                "bar missing from the price index"
            )
        nxt = index.get_loc(decided) + 1
        if nxt >= len(index) or index[nxt] != fill_date:
            raise RuntimeError(
                f"pending orders decided {decided} cannot fill on {fill_date}: "
                "it is not the next price bar (gap in evaluated bars)"
            )

    def _fill_and_reconcile(
        self,
        state: SimulationState,
        data: dict[str, pd.DataFrame],
        date: pd.Timestamp,
        trade_log: list[dict],
        policy: pdc.AllocationPolicy,
        diag: dict,
    ) -> None:
        """Fill every pending order in full at today's open with slippage,
        reconcile through S1, then record breach diagnostics."""
        holdings = state.holdings
        before = dict(holdings)
        resolved: dict[str, list] = {}
        consumed = Decimal(0)
        credits = Decimal(0)
        bought: set = set()
        for o in state.pending:
            sym, q = o["symbol"], o["qty"]
            if date not in data[sym].index:
                raise RuntimeError(f"no {date} bar for {sym}: cannot fill {o['order_id']}")
            opx = float(data[sym].at[date, "open"])
            if not opx > 0:
                raise RuntimeError(f"no usable open price to fill {o['order_id']}")
            is_buy = o["side"] is pdc.OrderSide.BUY
            fill = self._slipped(_dec(opx, f"open[{sym}]"), "buy" if is_buy else "sell")
            notional = q * fill
            if is_buy:
                state.cash -= notional
                holdings[sym] = holdings.get(sym, Decimal(0)) + q
                bought.add(sym)
                if fill > o["limit_price"]:
                    diag["reservation_overruns"] += 1
                    diag["reservation_overrun_dollars"] += q * (fill - o["limit_price"])
            else:
                state.cash += notional
                holdings[sym] = holdings.get(sym, Decimal(0)) - q
            order = pdc.TrackedOrder(
                order_id=o["order_id"],
                side=o["side"],
                baseline_class=pdc.BaselineClass.P,
                state=pdc.OrderState.RESOLVED,
                filled_qty=q,
                remaining_qty=Decimal(0),
                limit_price=o["limit_price"],
                avg_fill_price=fill,
            )
            resolved.setdefault(sym, []).append((order, fill))
            if is_buy:
                consumed += pdc.buy_consumed_notional(order)
            else:
                credits += notional.quantize(_CENT, rounding=ROUND_FLOOR)
            trade_log.append({
                "date":   date,
                "symbol": sym,
                "side":   "buy" if is_buy else "sell",
                "qty":    float(q),
                "price":  float(fill),
                "pnl":    0.0,   # cost-basis PnL not tracked; metrics use equity curve
                "limit_price": float(o["limit_price"]) if is_buy else float("nan"),
                "decision_date": o["decision_date"],
                "fill_above_reservation": bool(is_buy and fill > o["limit_price"]),
            })
        for sym, items in resolved.items():
            position = pdc.SymbolPosition(
                sym, before.get(sym, Decimal(0)), holdings[sym], items[0][1],
                tuple(order for order, _ in items),
            )
            if not pdc.symbol_reconciles(position):
                raise RuntimeError(f"simulated fills for {sym} did not reconcile")
        state.cash_baseline = pdc.rebased_cash_baseline(
            state.cash, state.cash_baseline - consumed, credits, True, state.cash_baseline
        )
        state.pending = []

        # Post-fill breach observations at fill-bar open marks.
        opens: dict[str, Decimal] = {}
        for sym, qty in holdings.items():
            if qty != 0:
                if date not in data[sym].index:
                    raise RuntimeError(f"no {date} bar to value held {sym}")
                opens[sym] = _dec(float(data[sym].at[date, "open"]), f"open[{sym}]")
        gross = sum((holdings[sym] * opens[sym] for sym in opens), Decimal(0))
        equity = state.cash + gross
        if state.cash < 0:
            diag["cash_breaches"] += 1
        cur_min = diag["min_cash_after_fill"]
        diag["min_cash_after_fill"] = state.cash if cur_min is None else min(cur_min, state.cash)
        if bought and equity > 0:
            cap = policy.position_cap(_CB_CLEAR)
            for sym in sorted(bought):
                weight = holdings[sym] * opens[sym] / equity
                if weight > cap:
                    diag["position_limit_breaches"] += 1
                    diag["max_position_excess_weight"] = max(
                        diag["max_position_excess_weight"], weight - cap)
            gross_weight = gross / equity
            if gross_weight > policy.max_exposure:
                diag["exposure_limit_breaches"] += 1
                diag["max_exposure_excess_weight"] = max(
                    diag["max_exposure_excess_weight"], gross_weight - policy.max_exposure)

    def _simulate_oos(
        self,
        data: dict[str, pd.DataFrame],
        symbols: list[str],
        dates: list,
        regime_inputs: list[tuple],
        state: SimulationState,
        policy: pdc.AllocationPolicy,
    ) -> dict:
        """Bar-by-bar simulation with S1 decisions on the continuous `state`.

        regime_inputs: one (label, tier-or-None, uncertain) per date. Decisions
        at bar N's close fill at the next price bar's open, which may be the
        first bar of the next fold (see SIMULATOR_ASSUMPTIONS). Pending orders
        are never re-decided: a later fold's model only sees them as carried
        commitments that fill at the next open."""
        if len(dates) != len(regime_inputs):
            raise ValueError("dates and regime_inputs must have equal length")
        universe = [s for s in self._equity_universe(symbols) if s in data]
        if not universe:
            raise ValueError("no universe symbol has data")
        primary = universe[0]
        for sym in universe:
            state.holdings.setdefault(sym, Decimal(0))
        evidence = _simulator_evidence(self.f12_reductions_enabled)
        rule = pdc.QuantityRule()
        diag = _new_diagnostics()
        equity_rec: dict = {}
        regime_rec: dict = {}
        trade_log: list[dict] = []
        decision_log: list[dict] = []

        for date, (label, tier, uncertain) in zip(dates, regime_inputs):
            if state.last_date is not None and date <= state.last_date:
                raise ValueError(f"evaluated bars must increase: {date} after {state.last_date}")
            if state.pending:
                self._require_next_bar(data, primary, state.last_date, date)
                self._fill_and_reconcile(state, data, date, trade_log, policy, diag)
            state.last_date = date

            marks: dict[str, Decimal] = {}
            for sym in universe:
                px = self._price(sym, data, date, "close")
                if px is not None and px > 0:
                    marks[sym] = _dec(px, f"close[{sym}]")
            held_unmarked = [s for s, q in state.holdings.items() if q != 0 and s not in marks]
            if held_unmarked:
                raise RuntimeError(f"no close price on {date} for held {held_unmarked}")
            equity = state.cash + sum(
                (state.holdings[sym] * marks[sym] for sym in marks), Decimal(0)
            )
            equity_rec[date] = float(equity)
            regime_rec[date] = label
            if equity <= 0 or not marks:
                continue

            targets = pdc.target_weights(
                policy, tier, uncertain, list(marks), [], _CB_CLEAR
            )
            for sym in universe:
                if sym not in marks:
                    continue
                snap = self._snapshot(
                    equity, state.cash, state.cash_baseline, state.holdings, marks,
                    state.pending, evidence,
                )
                target = targets[sym]
                reduction = pdc.decide_reduction(policy, snap, sym, target, rule)
                limit = None
                chosen = reduction
                if reduction.action is not pdc.PortfolioAction.SELL:
                    limit = self._slipped(marks[sym], "buy")
                    chosen = pdc.decide_buy(
                        policy, snap, sym, target, self._atr(sym, data, date),
                        limit, _CB_CLEAR, rule,
                    )
                decision_log.append({
                    "date": date,
                    "symbol": sym,
                    "tier": tier.value if tier is not None else "unmapped",
                    "uncertain": uncertain,
                    "target_weight": float(target),
                    "mark": float(marks[sym]),
                    "equity": float(equity),
                    "reduction_reason": reduction.reason,
                    "action": chosen.action.value,
                    "quantity": float(chosen.quantity),
                    "reason": chosen.reason,
                    "binding": chosen.binding,
                    "full_close_order": chosen.full_close_order,
                })
                if chosen.action is pdc.PortfolioAction.SELL:
                    side = pdc.OrderSide.SELL
                elif chosen.action is pdc.PortfolioAction.BUY:
                    side = pdc.OrderSide.BUY
                else:
                    continue
                state.pending.append({
                    "order_id": f"{date}:{sym}:{side.value}:{len(state.pending)}",
                    "symbol": sym,
                    "side": side,
                    "qty": chosen.quantity,
                    "limit_price": limit if side is pdc.OrderSide.BUY else None,
                    "decision_date": date,
                })

        _merge_diagnostics(state.diagnostics, diag)
        return {
            "equity_curve": pd.Series(equity_rec, name="equity", dtype=float),
            "regime_series": pd.Series(regime_rec, name="regime", dtype=object),
            "trades": pd.DataFrame(trade_log, columns=_TRADE_COLUMNS),
            "decisions": pd.DataFrame(decision_log, columns=_DECISION_COLUMNS),
            "end_pending": _public_orders(state.pending),
            "diagnostics": _public_diagnostics(diag),
        }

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
