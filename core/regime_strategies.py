"""
regime_strategies.py
Allocation layer driven by HMM volatility-regime classification.

DESIGN PHILOSOPHY
  The HMM classifies VOLATILITY ENVIRONMENTS, not price direction.
  Empirically:
    • Low-volatility periods   → stocks trend upward ~70% of the time
    • High-volatility spikes   → worst drawdowns cluster here
  The edge is in AVOIDING BIG DRAWDOWNS.  Cutting the worst drawdown in half
  lets compounding work in your favour over multi-year horizons.

ALWAYS LONG.  NEVER SHORT.
  Shorting was tested extensively in walk-forward backtesting and consistently
  destroyed returns because:
    1. Markets have long-term upward drift
    2. V-shaped recoveries happen faster than the HMM can detect them (2-3 day lag)
    3. Short positions during rebounds wipe out crash gains
  The correct response to high volatility is REDUCING ALLOCATION, not reversing.

THREE STRATEGY TIERS  (mapped by volatility rank, not regime label)
  LowVolBull         vol_rank ≤ 0.33  →  95% invested, 1.25× leverage
  MidVolCautious     vol_rank 0.33–0.67 → 95% if price > EMA50, else 60%
  HighVolDefensive   vol_rank ≥ 0.67  →  60% invested, 1.0× leverage

VOLATILITY RANK MAPPING
  Sort regime_infos by expected_volatility (ascending).
  position = rank / (n_regimes − 1)     # 0.0 = calmest, 1.0 = most turbulent
  Labels (BULL, CRASH, …) are deliberately IGNORED — a "BULL" label (sorted by
  return) does not imply low volatility.

UNCERTAINTY MODE
  Triggers when: regime probability < min_confidence  OR  is_flickering  OR  not confirmed
  Effect: halve all position sizes, force leverage to 1.0×.
  All signal reasoning strings get "(UNCERTAINTY - size halved: …)" appended.

REBALANCING GUARD
  Only rebalance when any symbol's weight drifts > rebalance_threshold (default 10 pp)
  from its target. Prevents churn from minor probability fluctuations.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import RegimeInfo, RegimeState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class Direction(Enum):
    LONG = "LONG"
    FLAT = "FLAT"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Signal:
    """
    Trade instruction for a single symbol at a single point in time.

    position_size_pct is the per-symbol fraction of total portfolio value.
    The orchestrator computes this as total_allocation / n_active_symbols.
    """
    symbol: str
    direction: Direction
    confidence: float                   # regime posterior probability
    entry_price: float
    stop_loss: float
    take_profit: Optional[float]        # None — not used in base strategies
    position_size_pct: float            # per-symbol fraction, e.g. 0.095 for 9.5 %
    leverage: float                     # 1.0 or 1.25
    regime_id: int
    regime_name: str
    regime_probability: float
    timestamp: pd.Timestamp
    reasoning: str
    strategy_name: str
    metadata: dict = field(default_factory=dict)


@dataclass
class AllocationTarget:
    """
    Target portfolio state — used by OrderExecutor and PositionTracker.
    Backward-compatible with the Phase 1 scaffold interface.
    """
    symbol_weights: dict[str, float]    # {symbol: target_weight_as_fraction}
    leverage: float
    regime_name: str
    confidence: float
    requires_rebalance: bool


# ---------------------------------------------------------------------------
# Technical indicator helpers
# ---------------------------------------------------------------------------

def _compute_ema(close: pd.Series, span: int = 50) -> float:
    """Return the most recent EMA value. Returns last close if series is too short."""
    if len(close) < span // 2:
        return float(close.iloc[-1])
    return float(close.ewm(span=span, adjust=False).mean().iloc[-1])


def _compute_atr(bars: pd.DataFrame, window: int = 14) -> float:
    """
    Return the most recent ATR value.
    Falls back to 1 % of close price when bars are insufficient for the indicator.
    """
    from ta.volatility import AverageTrueRange  # lazy import keeps startup fast
    if len(bars) < window + 1:
        return float(bars["close"].iloc[-1]) * 0.01
    ind = AverageTrueRange(
        high=bars["high"], low=bars["low"], close=bars["close"],
        window=window, fillna=True,
    )
    val = float(ind.average_true_range().iloc[-1])
    if np.isnan(val) or val <= 0:
        val = float(bars["close"].iloc[-1]) * 0.01
    return val


# ---------------------------------------------------------------------------
# Abstract base strategy
# ---------------------------------------------------------------------------

class BaseStrategy(ABC):
    """
    Template for all vol-regime strategies.

    Subclasses implement three hooks:
      _compute_allocation_params(price, ema50, atr) → (total_alloc, leverage)
      _compute_stop(price, ema50, atr) → stop_price
      strategy_name → str

    The base class computes shared indicators (EMA50, ATR) exactly once and
    passes them into both hooks to avoid redundant computation.
    """

    EMA_SPAN: int = 50
    ATR_WINDOW: int = 14
    MIN_BARS: int = 60   # enough for EMA warmup + ATR

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Human-readable name used in Signal.strategy_name and logs."""
        ...

    @abstractmethod
    def _compute_allocation_params(
        self,
        price: float,
        ema50: float,
        atr: float,
    ) -> tuple[float, float]:
        """
        Return (total_portfolio_allocation, leverage).
        Called after indicators are pre-computed to avoid redundant EMA/ATR calls.
        """
        ...

    @abstractmethod
    def _compute_stop(self, price: float, ema50: float, atr: float) -> float:
        """
        Return raw stop-loss price.
        The base class clamps this to strictly below entry price before storing.
        """
        ...

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
        n_active_symbols: int = 1,
    ) -> Optional[Signal]:
        """
        Generate a LONG or FLAT signal for this symbol.

        Args:
            symbol: Ticker.
            bars: OHLCV DataFrame; bars.iloc[-1] is the current bar.
            regime_state: Current regime snapshot from HMMEngine.
            n_active_symbols: Total universe size; used to split total_alloc
                              into equal per-symbol weights.

        Returns:
            Signal, or None when bars are insufficient.
        """
        if len(bars) < self.MIN_BARS:
            logger.debug(
                "%s: only %d bars (need %d), skipping signal.", symbol, len(bars), self.MIN_BARS
            )
            return None

        price = float(bars["close"].iloc[-1])
        ema50 = _compute_ema(bars["close"], self.EMA_SPAN)
        atr = _compute_atr(bars, self.ATR_WINDOW)

        total_alloc, leverage = self._compute_allocation_params(price, ema50, atr)
        raw_stop = self._compute_stop(price, ema50, atr)
        # Guarantee stop is always strictly below entry (long-only invariant)
        stop = min(raw_stop, price - max(atr * 0.1, price * 0.001))

        n = max(n_active_symbols, 1)
        per_symbol_pct = total_alloc / n

        return Signal(
            symbol=symbol,
            direction=Direction.LONG,
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=stop,
            take_profit=None,
            position_size_pct=per_symbol_pct,
            leverage=leverage,
            regime_id=regime_state.state_id,
            regime_name=regime_state.label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=self._build_reasoning(price, ema50, atr, total_alloc, leverage),
            strategy_name=self.strategy_name,
            metadata={
                "ema50": round(ema50, 4),
                "atr": round(atr, 4),
                "total_allocation": total_alloc,
                "per_symbol_pct": per_symbol_pct,
                "price_vs_ema": "above" if price >= ema50 else "below",
            },
        )

    def _build_reasoning(
        self,
        price: float,
        ema50: float,
        atr: float,
        total_alloc: float,
        leverage: float,
    ) -> str:
        trend = "above" if price >= ema50 else "below"
        return (
            f"{self.strategy_name}: price {trend} EMA{self.EMA_SPAN} "
            f"({price:.2f} vs {ema50:.2f}), alloc={total_alloc:.0%}, "
            f"leverage={leverage:.2f}×, ATR={atr:.2f}"
        )


# ---------------------------------------------------------------------------
# Concrete strategy: Low-vol bull — full allocation with leverage
# ---------------------------------------------------------------------------

class LowVolBullStrategy(BaseStrategy):
    """
    Full portfolio allocation with modest leverage in calm, low-volatility markets.

    Rationale: calm markets have persistent upward drift; 1.25× leverage in this
    regime accelerates compounding without meaningful drawdown risk.

    Stop: max(price − 3×ATR, EMA50 − 0.5×ATR)
    The max gives the TIGHTER of the two stops, protecting both from a sudden 3-ATR
    drop AND from breaking below EMA50 support.
    """

    _TOTAL_ALLOC = 0.95
    _LEVERAGE = 1.25
    _STOP_ATR_MULT = 3.0
    _STOP_EMA_ATR_MULT = 0.5

    @property
    def strategy_name(self) -> str:
        return "LowVolBull"

    def _compute_allocation_params(
        self, price: float, ema50: float, atr: float
    ) -> tuple[float, float]:
        del price, ema50, atr
        return self._TOTAL_ALLOC, self._LEVERAGE

    def _compute_stop(self, price: float, ema50: float, atr: float) -> float:
        stop_atr_based = price - self._STOP_ATR_MULT * atr
        stop_ema_based = ema50 - self._STOP_EMA_ATR_MULT * atr
        return max(stop_atr_based, stop_ema_based)   # tighter of the two


# ---------------------------------------------------------------------------
# Concrete strategy: Mid-vol cautious — trend-conditional sizing
# ---------------------------------------------------------------------------

class MidVolCautiousStrategy(BaseStrategy):
    """
    Stay fully invested when trend is intact; reduce to 60 % if trend is broken.

    Rule: if price > EMA50 → trend intact → 95 % allocation
          if price < EMA50 → trend broken → 60 % allocation
    Leverage always 1.0× in this regime.

    Stop: EMA50 − 0.5×ATR  (just below EMA support)
    """

    _ALLOC_TREND_INTACT = 0.95
    _ALLOC_TREND_BROKEN = 0.60
    _LEVERAGE = 1.0
    _STOP_EMA_ATR_MULT = 0.5

    @property
    def strategy_name(self) -> str:
        return "MidVolCautious"

    def _compute_allocation_params(
        self, price: float, ema50: float, atr: float
    ) -> tuple[float, float]:
        del atr
        alloc = self._ALLOC_TREND_INTACT if price >= ema50 else self._ALLOC_TREND_BROKEN
        return alloc, self._LEVERAGE

    def _compute_stop(self, price: float, ema50: float, atr: float) -> float:
        del price
        return ema50 - self._STOP_EMA_ATR_MULT * atr


# ---------------------------------------------------------------------------
# Concrete strategy: High-vol defensive — reduced allocation, wider stop
# ---------------------------------------------------------------------------

class HighVolDefensiveStrategy(BaseStrategy):
    """
    Reduced allocation in turbulent, high-volatility environments. NEVER short.

    Staying 60 % invested ensures participation in sharp V-shaped rebounds that
    follow selloffs. Full exit → catching the rebound becomes timing-dependent.
    The HMM has a 2-3 bar lag, which is too slow to catch rapid recoveries.

    Stop: EMA50 − 1.0×ATR  (wider to avoid whipsaw in volatile conditions)
    """

    _TOTAL_ALLOC = 0.60
    _LEVERAGE = 1.0
    _STOP_EMA_ATR_MULT = 1.0

    @property
    def strategy_name(self) -> str:
        return "HighVolDefensive"

    def _compute_allocation_params(
        self, price: float, ema50: float, atr: float
    ) -> tuple[float, float]:
        del price, ema50, atr
        return self._TOTAL_ALLOC, self._LEVERAGE

    def _compute_stop(self, price: float, ema50: float, atr: float) -> float:
        del price
        return ema50 - self._STOP_EMA_ATR_MULT * atr


# ---------------------------------------------------------------------------
# Label → strategy mapping  (fallback when vol-rank mapping is unavailable)
# ---------------------------------------------------------------------------

LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = {
    "CRASH":        HighVolDefensiveStrategy,   # highest-vol state
    "STRONG_BEAR":  HighVolDefensiveStrategy,
    "BEAR":         MidVolCautiousStrategy,
    "WEAK_BEAR":    MidVolCautiousStrategy,
    "NEUTRAL":      MidVolCautiousStrategy,
    "WEAK_BULL":    LowVolBullStrategy,
    "BULL":         LowVolBullStrategy,
    "STRONG_BULL":  LowVolBullStrategy,
    "EUPHORIA":     LowVolBullStrategy,         # high return, historically low vol
}

# Backward-compatible aliases (keep old names working across the codebase)
CrashDefensiveStrategy  = HighVolDefensiveStrategy
MeanReversionStrategy   = MidVolCautiousStrategy
BullTrendStrategy       = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy


# ---------------------------------------------------------------------------
# Strategy Orchestrator
# ---------------------------------------------------------------------------

class StrategyOrchestrator:
    """
    Maps HMM regime IDs to strategy instances via volatility rank.

    Mapping is rebuilt whenever the HMM is retrained (update_regime_infos).
    The sort is on expected_volatility — INDEPENDENT of the label sort (which
    is by mean return). A "BULL" label does NOT imply low volatility.

    Uncertainty mode
      Triggers when ANY of:
        - regime_state.probability < min_confidence
        - is_flickering == True
        - regime_state.is_confirmed == False
      Effect: halve per-symbol sizes, force leverage to 1.0×.

    Rebalance guard
      Signals that would not move any position by more than rebalance_threshold
      are returned as Direction.FLAT to prevent noise-driven churn.
    """

    def __init__(self, config: dict, regime_infos: dict[int, RegimeInfo]) -> None:
        """
        Args:
            config: Full settings dict (or at minimum the 'hmm' and 'strategy' sub-dicts).
            regime_infos: {state_id: RegimeInfo} from HMMEngine after fitting.
        """
        self.config = config
        # Support both flat config and nested settings.yaml structure
        self.min_confidence: float = (
            config.get("hmm", {}).get("min_confidence")
            or config.get("min_confidence", 0.55)
        )
        self.rebalance_threshold: float = (
            config.get("strategy", {}).get("rebalance_threshold")
            or config.get("rebalance_threshold", 0.10)
        )
        self._strategy_map: dict[int, BaseStrategy] = {}
        self._regime_infos: dict[int, RegimeInfo] = {}
        self.update_regime_infos(regime_infos)

    def update_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """
        Rebuild the regime_id → strategy mapping.

        Must be called after every HMM retrain so the mapping reflects the
        current model's regime count and volatility ordering.

        Args:
            regime_infos: {state_id: RegimeInfo} from HMMEngine.label_regimes().
        """
        self._regime_infos = regime_infos
        n = len(regime_infos)
        if n == 0:
            logger.warning("update_regime_infos called with empty regime_infos.")
            return

        # Sort by expected_volatility ascending → assign rank position in [0, 1]
        sorted_ids = sorted(
            regime_infos.keys(),
            key=lambda k: regime_infos[k].expected_volatility,
        )

        self._strategy_map = {}
        for rank, state_id in enumerate(sorted_ids):
            vol_pos = 0.0 if n == 1 else rank / (n - 1)

            if vol_pos <= 0.33:
                strategy: BaseStrategy = LowVolBullStrategy()
            elif vol_pos >= 0.67:
                strategy = HighVolDefensiveStrategy()
            else:
                strategy = MidVolCautiousStrategy()

            self._strategy_map[state_id] = strategy
            logger.debug(
                "Regime %d (%s): vol_rank=%.2f → %s",
                state_id,
                regime_infos[state_id].regime_name,
                vol_pos,
                strategy.strategy_name,
            )

        summary = {
            sid: (self._regime_infos[sid].regime_name, strat.strategy_name)
            for sid, strat in self._strategy_map.items()
        }
        logger.info("Regime → strategy mapping: %s", summary)

    def generate_signals(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool = False,
        current_weights: Optional[dict[str, float]] = None,
    ) -> list[Signal]:
        """
        Generate buy/flat signals for every symbol in the universe.

        Applies uncertainty mode and rebalance guard before returning.

        Args:
            symbols: Trading universe tickers.
            bars: {symbol: OHLCV DataFrame} — one entry per symbol.
            regime_state: Current regime from HMMEngine.
            is_flickering: Pass HMMEngine.is_flickering() result.
            current_weights: {symbol: current_fraction} for rebalance check.
                             If None, the rebalance guard is skipped.

        Returns:
            List of Signal, one per symbol that had sufficient bars.
            Symbols with insufficient bars are omitted (logged at DEBUG).
        """
        strategy = self._strategy_map.get(regime_state.state_id)
        if strategy is None:
            logger.warning(
                "No strategy mapped for regime_id=%d ('%s'). "
                "Falling back to HighVolDefensive.",
                regime_state.state_id,
                regime_state.label,
            )
            strategy = HighVolDefensiveStrategy()

        # Determine uncertainty mode
        uncertainty = (
            regime_state.probability < self.min_confidence
            or is_flickering
            or not regime_state.is_confirmed
        )

        # Count symbols with valid data for equal-weight calculation
        valid_syms = [s for s in symbols if s in bars and not bars[s].empty]
        n_active = len(valid_syms)

        signals: list[Signal] = []
        for symbol in valid_syms:
            sig = strategy.generate_signal(
                symbol=symbol,
                bars=bars[symbol],
                regime_state=regime_state,
                n_active_symbols=n_active,
            )
            if sig is None:
                continue

            # Tag vol rank in metadata
            sig.metadata["vol_rank"] = self._vol_rank_label(regime_state.state_id)

            # Apply uncertainty mode
            if uncertainty:
                reasons: list[str] = []
                if regime_state.probability < self.min_confidence:
                    reasons.append(f"low_conf={regime_state.probability:.2f}")
                if is_flickering:
                    reasons.append("flickering")
                if not regime_state.is_confirmed:
                    reasons.append("unconfirmed")
                sig.position_size_pct /= 2.0
                sig.leverage = 1.0
                sig.reasoning += f" (UNCERTAINTY - size halved: {', '.join(reasons)})"
                sig.metadata["uncertainty_mode"] = True

            # Rebalance guard: if the position already close to target, mark FLAT
            if current_weights is not None:
                current_wt = current_weights.get(symbol, 0.0)
                drift = abs(sig.position_size_pct - current_wt)
                if drift <= self.rebalance_threshold:
                    sig.direction = Direction.FLAT
                    sig.reasoning += " (no rebalance — within threshold)"

            signals.append(sig)

        if not signals:
            logger.warning(
                "generate_signals produced 0 signals for regime '%s' "
                "(%d symbols, %d valid).",
                regime_state.label,
                len(symbols),
                n_active,
            )

        return signals

    def compute_allocation(
        self,
        regime_state: RegimeState,
        symbols: list[str],
        current_weights: dict[str, float],
        is_flickering: bool = False,
    ) -> AllocationTarget:
        """
        Return target per-symbol weights as an AllocationTarget.

        This is a simpler interface for callers (e.g. backtester) that do not
        need per-symbol Signal objects but only need target weights and leverage.

        Args:
            regime_state: Current regime.
            symbols: Universe of tickers to distribute allocation across.
            current_weights: Current portfolio weights.
            is_flickering: Pass from HMMEngine.is_flickering().

        Returns:
            AllocationTarget with equal per-symbol weights summing to total_alloc.
        """
        strategy = self._strategy_map.get(regime_state.state_id, HighVolDefensiveStrategy())

        uncertainty = (
            regime_state.probability < self.min_confidence
            or is_flickering
            or not regime_state.is_confirmed
        )

        # Derive the total allocation from strategy defaults.
        # For MidVolCautious, allocation depends on price vs EMA50 — use conservative
        # defaults (price below EMA50) so the allocation errs defensive rather than
        # assuming trend is intact when we have no live price data.
        price, ema50, atr = 99.0, 100.0, 1.0
        total_alloc, leverage = strategy._compute_allocation_params(price, ema50, atr)

        if uncertainty:
            total_alloc /= 2.0
            leverage = 1.0

        n = max(len(symbols), 1)
        per_symbol = total_alloc / n
        target = {sym: per_symbol for sym in symbols}
        requires_rebalance = self.should_rebalance(current_weights, target)

        return AllocationTarget(
            symbol_weights=target,
            leverage=leverage,
            regime_name=regime_state.label,
            confidence=regime_state.probability,
            requires_rebalance=requires_rebalance,
        )

    def should_rebalance(
        self,
        current: dict[str, float],
        target: dict[str, float],
    ) -> bool:
        """
        Return True if any symbol's weight drifts more than rebalance_threshold
        from its target (absolute percentage-point difference).

        New-position entry always triggers rebalance: if a symbol has no current
        weight but a positive target, the drift check would compare ~6% vs 10%
        threshold and incorrectly suppress the initial buy.

        Args:
            current: {symbol: current_weight}.
            target: {symbol: target_weight}.
        """
        all_syms = set(current) | set(target)
        for s in all_syms:
            t = target.get(s, 0.0)
            c = current.get(s, 0.0)
            # Always enter a new position regardless of threshold size
            if t > 0.0 and c == 0.0:
                return True
            if abs(t - c) > self.rebalance_threshold:
                return True
        return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _vol_rank_label(self, state_id: int) -> str:
        """Return 'low' / 'mid' / 'high' vol rank string for a state ID."""
        sorted_ids = sorted(
            self._regime_infos.keys(),
            key=lambda k: self._regime_infos[k].expected_volatility,
        )
        n = len(sorted_ids)
        if state_id not in sorted_ids or n == 0:
            return "unknown"
        rank = sorted_ids.index(state_id)
        vol_pos = 0.0 if n == 1 else rank / (n - 1)
        if vol_pos <= 0.33:
            return "low"
        if vol_pos >= 0.67:
            return "high"
        return "mid"


# ---------------------------------------------------------------------------
# RegimeStrategy — backward-compatible Phase 1 interface
# ---------------------------------------------------------------------------

class RegimeStrategy:
    """
    Backward-compatible wrapper matching the Phase 1 scaffold interface.

    Delegates to StrategyOrchestrator.  Call initialize(regime_infos) before
    any other method.  New code should use StrategyOrchestrator directly.
    """

    def __init__(self, config: dict, symbols: list[str]) -> None:
        """
        Args:
            config: Full settings dict.
            symbols: Trading universe.
        """
        self.config = config
        self.symbols = symbols
        self._orchestrator: Optional[StrategyOrchestrator] = None
        self._rebalance_threshold: float = (
            config.get("strategy", {}).get("rebalance_threshold")
            or config.get("rebalance_threshold", 0.10)
        )
        self._uncertainty_mult: float = (
            config.get("strategy", {}).get("uncertainty_size_mult")
            or config.get("uncertainty_size_mult", 0.50)
        )
        self._min_confidence: float = (
            config.get("hmm", {}).get("min_confidence")
            or config.get("min_confidence", 0.55)
        )

    def initialize(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """Build the internal orchestrator from HMM regime metadata."""
        self._orchestrator = StrategyOrchestrator(
            config=self.config, regime_infos=regime_infos
        )

    def compute_allocation(
        self,
        regime: RegimeState,
        current_weights: dict[str, float],
        realized_vol: float,   # noqa: ARG002 — part of the Phase 1 public interface
    ) -> AllocationTarget:
        """Return AllocationTarget for the current regime."""
        del realized_vol
        if self._orchestrator is None:
            raise RuntimeError("Call initialize(regime_infos) before compute_allocation().")
        return self._orchestrator.compute_allocation(
            regime_state=regime,
            symbols=self.symbols,
            current_weights=current_weights,
            is_flickering=regime.is_flickering,
        )

    def should_rebalance(
        self,
        current: dict[str, float],
        target: dict[str, float],
    ) -> bool:
        """Return True if any weight deviates from target by > rebalance_threshold."""
        all_syms = set(current) | set(target)
        return any(
            abs(target.get(s, 0.0) - current.get(s, 0.0)) > self._rebalance_threshold
            for s in all_syms
        )

    def apply_uncertainty_scaling(
        self,
        weights: dict[str, float],
        confidence: float,
    ) -> dict[str, float]:
        """Multiply all weights by uncertainty_size_mult when confidence is low."""
        if confidence < self._min_confidence:
            return {sym: w * self._uncertainty_mult for sym, w in weights.items()}
        return dict(weights)

    def apply_leverage(
        self,
        weights: dict[str, float],
        regime: RegimeState,
    ) -> dict[str, float]:
        """Apply per-regime leverage multiplier to weights (capped at max_leverage)."""
        max_lev = self.config.get("risk", {}).get("max_leverage", 1.25)
        if self._orchestrator:
            strat = self._orchestrator._strategy_map.get(regime.state_id)
            if isinstance(strat, LowVolBullStrategy):
                mult = min(LowVolBullStrategy._LEVERAGE, max_lev)
                return {sym: w * mult for sym, w in weights.items()}
        return dict(weights)

    def normalize_weights(self, weights: dict[str, float]) -> dict[str, float]:
        """Normalize weights so they sum to 1.0."""
        total = sum(weights.values())
        if total <= 0:
            return dict(weights)
        return {sym: w / total for sym, w in weights.items()}
