"""
risk_manager.py
15-step trade validation, circuit breaker, and position sizing for regime-trader.
All thresholds load from config['risk']. No hardcoded values.
"""
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class CircuitBreakerStatus(Enum):
    CLEAR            = "clear"
    REDUCED_DAILY    = "reduced_daily"
    HALTED_DAILY     = "halted_daily"
    REDUCED_WEEKLY   = "reduced_weekly"
    HALTED_WEEKLY    = "halted_weekly"
    HALTED_PEAK      = "halted_peak"


class RejectionReason(Enum):
    APPROVED                = "approved"
    LOCK_FILE_EXISTS        = "lock_file_exists"
    CIRCUIT_BREAKER_HALTED  = "circuit_breaker_halted"
    STOP_LOSS_TRIGGERED     = "stop_loss_triggered"
    INSUFFICIENT_BUYING_POWER = "insufficient_buying_power"
    SPREAD_TOO_WIDE         = "spread_too_wide"
    DUPLICATE_SIGNAL        = "duplicate_signal"
    MAX_DAILY_TRADES        = "max_daily_trades"
    MAX_CONCURRENT          = "max_concurrent"
    POSITION_SIZE_ZERO      = "position_size_zero"
    SINGLE_POSITION_CAP     = "single_position_cap"
    TOTAL_EXPOSURE          = "total_exposure"
    SECTOR_EXPOSURE         = "sector_exposure"
    LEVERAGE_EXCEEDED       = "leverage_exceeded"
    OVERNIGHT_GAP_RISK      = "overnight_gap_risk"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class TradeSignal:
    """Proposed trade to be validated by RiskManager."""
    symbol: str
    side: str                         # "buy" or "sell"
    entry_price: float
    stop_loss: float
    proposed_weight: float            # target weight as fraction of portfolio
    sector: str = "unknown"
    bid: float = 0.0
    ask: float = 0.0
    #: LOCAL signal-creation time, seconds since the epoch. Consumed only by
    #: is_duplicate() as a dedup window (`now - ts < duplicate_window_seconds`)
    #: and for observability. It is NOT provenance and must never be used to
    #: judge freshness -- it measures how long ago the signal was built, not
    #: how old the data behind it is. The two fields below are authoritative.
    timestamp: float = field(default_factory=time.time)

    #: Newest venue market observation behind this decision (R2-A3), tz-aware
    #: UTC, or None when unknown. Equity: the daily bar timestamp. Crypto: the
    #: crypto daily bar timestamp -- a different feed and a different clock.
    market_data_asof: Optional["pd.Timestamp"] = None

    #: Market observation behind the regime that authorised this decision
    #: (R2-A3), tz-aware UTC, or None when unknown. Always an EQUITY daily
    #: observation today, because the regime comes from the equity HMM even
    #: when the crypto path borrows it.
    #:
    #: None means UNKNOWN on both fields, and unknown fails closed at an
    #: exposure-increasing execution boundary. Neither is ever back-filled
    #: from `timestamp` or from the local clock.
    regime_asof: Optional["pd.Timestamp"] = None

    # Optional enrichment fields set by Phase 6 broker layer
    regime_name: str = ""
    confidence: float = 0.0
    leverage: float = 1.0


@dataclass
class RiskDecision:
    """Result of the 15-step validation chain."""
    approved: bool
    reason: RejectionReason
    adjusted_size: Optional[float] = None   # shares, if sized by position_size calc
    cb_status: CircuitBreakerStatus = CircuitBreakerStatus.CLEAR
    message: str = ""


# Backward-compatibility alias used by core/__init__.py
RiskResult = RiskDecision


@dataclass
class PortfolioState:
    """Snapshot of portfolio used for risk calculations."""
    equity: float
    buying_power: float
    positions: dict[str, float] = field(default_factory=dict)   # {symbol: market_value}
    sector_exposure: dict[str, float] = field(default_factory=dict)
    trades_today: int = 0
    daily_start_equity: float = 0.0
    weekly_start_equity: float = 0.0
    peak_equity: float = 0.0


# ---------------------------------------------------------------------------
# Circuit Breaker
# ---------------------------------------------------------------------------

class CircuitBreaker:
    """
    Six-state severity machine that escalates on drawdown breaches.
    Severity only increases within a period (no de-escalation until reset).
    Writes LOCK_FILE on HALTED_PEAK — requires manual deletion to resume.
    """

    LOCK_FILE = "trading_halted.lock"

    def __init__(
        self,
        config: dict,
        lock_file_path: Optional[str] = None,
    ) -> None:
        rc = config.get("risk", config)
        self._daily_reduce  = float(rc.get("daily_dd_reduce",  0.02))
        self._daily_halt    = float(rc.get("daily_dd_halt",    0.03))
        self._weekly_reduce = float(rc.get("weekly_dd_reduce", 0.05))
        self._weekly_halt   = float(rc.get("weekly_dd_halt",   0.07))
        self._peak_halt     = float(rc.get("max_dd_from_peak", 0.10))

        self._lock_path = Path(lock_file_path or self.LOCK_FILE)
        self.status: CircuitBreakerStatus = CircuitBreakerStatus.CLEAR
        self.was_hmm_wrong: bool = False
        self._history: list[dict] = []

    # ------------------------------------------------------------------

    def evaluate(
        self,
        daily_dd: float,
        weekly_dd: float,
        peak_dd: float,
        regime_label: str = "",
    ) -> CircuitBreakerStatus:
        """
        Update CB status given current drawdown levels.
        daily_dd / weekly_dd / peak_dd are negative fractions (e.g. -0.03).
        Severity only escalates — never drops within the same period.
        """
        prev = self.status

        # Peak drawdown overrides everything
        if abs(peak_dd) >= self._peak_halt:
            new_status = CircuitBreakerStatus.HALTED_PEAK
        elif abs(weekly_dd) >= self._weekly_halt:
            new_status = CircuitBreakerStatus.HALTED_WEEKLY
        elif abs(weekly_dd) >= self._weekly_reduce:
            new_status = CircuitBreakerStatus.REDUCED_WEEKLY
        elif abs(daily_dd) >= self._daily_halt:
            new_status = CircuitBreakerStatus.HALTED_DAILY
        elif abs(daily_dd) >= self._daily_reduce:
            new_status = CircuitBreakerStatus.REDUCED_DAILY
        else:
            new_status = CircuitBreakerStatus.CLEAR

        # Severity-escalation only: map statuses to ranks
        _rank = {
            CircuitBreakerStatus.CLEAR:           0,
            CircuitBreakerStatus.REDUCED_DAILY:   1,
            CircuitBreakerStatus.HALTED_DAILY:    2,
            CircuitBreakerStatus.REDUCED_WEEKLY:  3,
            CircuitBreakerStatus.HALTED_WEEKLY:   4,
            CircuitBreakerStatus.HALTED_PEAK:     5,
        }
        if _rank[new_status] > _rank[self.status]:
            self.status = new_status

        if self.status == CircuitBreakerStatus.HALTED_PEAK:
            self._write_lock()
            if regime_label.lower() in ("bull", "bullish", "uptrend"):
                self.was_hmm_wrong = True

        if self.status != prev:
            self._history.append({
                "ts": time.time(),
                "from": prev.value,
                "to": self.status.value,
                "daily_dd": daily_dd,
                "weekly_dd": weekly_dd,
                "peak_dd": peak_dd,
                "was_hmm_wrong": self.was_hmm_wrong,
            })
            logger.warning(
                "CircuitBreaker: %s → %s | daily=%.2f%% weekly=%.2f%% peak=%.2f%%",
                prev.value, self.status.value,
                daily_dd * 100, weekly_dd * 100, peak_dd * 100,
            )

        return self.status

    def is_halted(self) -> bool:
        return self.status in (
            CircuitBreakerStatus.HALTED_DAILY,
            CircuitBreakerStatus.HALTED_WEEKLY,
            CircuitBreakerStatus.HALTED_PEAK,
        )

    def size_multiplier(self) -> float:
        """Return the position-size scaling factor for the current CB state."""
        return {
            CircuitBreakerStatus.CLEAR:           1.0,
            CircuitBreakerStatus.REDUCED_DAILY:   0.5,
            CircuitBreakerStatus.HALTED_DAILY:    0.0,
            CircuitBreakerStatus.REDUCED_WEEKLY:  0.5,
            CircuitBreakerStatus.HALTED_WEEKLY:   0.0,
            CircuitBreakerStatus.HALTED_PEAK:     0.0,
        }[self.status]

    def lock_file_exists(self) -> bool:
        return self._lock_path.exists()

    def reset_daily(self) -> None:
        """Clear daily-level CB states at market open."""
        if self.status in (
            CircuitBreakerStatus.REDUCED_DAILY,
            CircuitBreakerStatus.HALTED_DAILY,
        ):
            self.status = CircuitBreakerStatus.CLEAR

    def reset_weekly(self) -> None:
        """Clear weekly-level CB states on Monday open."""
        if self.status in (
            CircuitBreakerStatus.REDUCED_WEEKLY,
            CircuitBreakerStatus.HALTED_WEEKLY,
        ):
            self.status = CircuitBreakerStatus.CLEAR

    def get_history(self) -> list[dict]:
        return list(self._history)

    def _write_lock(self) -> None:
        if not self._lock_path.exists():
            try:
                self._lock_path.write_text(
                    f"HALTED_PEAK — manual deletion required to resume trading.\n"
                    f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                )
                logger.critical("Lock file written: %s", self._lock_path)
            except OSError as exc:
                logger.error("Failed to write lock file %s: %s", self._lock_path, exc)


# ---------------------------------------------------------------------------
# Risk Manager
# ---------------------------------------------------------------------------

class RiskManager:
    """
    15-step trade validation gate plus position sizing and circuit breaker.

    Dependency injection for market_data and logger keeps __init__(config)
    backward-compatible with existing main.py calls.
    """

    def __init__(
        self,
        config: dict,
        market_data=None,
        logger: Optional[object] = None,
        lock_file_path: Optional[str] = None,
    ) -> None:
        rc = config.get("risk", config)

        self._max_risk_per_trade    = float(rc.get("max_risk_per_trade",    0.01))
        self._max_exposure          = float(rc.get("max_exposure",          0.80))
        self._max_leverage          = float(rc.get("max_leverage",          1.25))
        self._max_single_position   = float(rc.get("max_single_position",   0.15))
        self._max_concurrent        = int(rc.get("max_concurrent",          5))
        self._max_daily_trades      = int(rc.get("max_daily_trades",        20))
        self._max_sector_exposure   = float(rc.get("max_sector_exposure",   0.30))
        self._min_position_dollars  = float(rc.get("min_position_dollars",  100.0))
        self._max_spread_pct        = float(rc.get("max_spread_pct",        0.005))
        self._dup_window_sec        = float(rc.get("duplicate_window_seconds", 60.0))
        self._overnight_gap_mult    = float(rc.get("overnight_gap_multiplier",  3.0))
        self._overnight_gap_port    = float(rc.get("overnight_gap_portfolio_pct", 0.02))
        self._corr_reduce           = float(rc.get("correlation_reduce_threshold", 0.70))
        self._corr_reject           = float(rc.get("correlation_reject_threshold", 0.85))
        self._corr_lookback         = int(rc.get("correlation_lookback_days", 60))
        self._leverage_min_conf     = float(rc.get("leverage_min_confidence",  0.55))
        self._leverage_max_flicker  = float(rc.get("leverage_max_flicker_rate", 0.30))

        self._market_data = market_data
        self._trade_logger: Any = logger
        self.circuit_breaker = CircuitBreaker(config, lock_file_path=lock_file_path)

        # Mutable state
        self._trades_today: int = 0
        self._recent_signals: list[tuple[str, float]] = []   # (symbol, timestamp)
        self._portfolio_state = PortfolioState(
            equity=0.0, buying_power=0.0,
        )

    # ------------------------------------------------------------------
    # Primary entry points
    # ------------------------------------------------------------------

    def validate_signal(
        self,
        signal: TradeSignal,
        portfolio: PortfolioState,
    ) -> RiskDecision:
        """
        Run the 15-step validation chain. Returns on first rejection.

        Steps:
          1. Lock file check
          2. Circuit breaker halt
          3. Stop-loss sanity
          4. Buying power
          5. Spread width
          6. Duplicate signal
          7. Max daily trades
          8. Max concurrent positions
          9. Position sizing (compute shares)
         10. Single-position cap
         11. Total exposure
         12. Sector exposure
         13. Leverage
         14. Correlation
         15. Overnight gap risk
        """
        cb = self.circuit_breaker

        # 1. Lock file
        if cb.lock_file_exists():
            return self._reject(RejectionReason.LOCK_FILE_EXISTS, cb.status,
                                "trading_halted.lock exists — manual deletion required")

        # 2. Circuit breaker halt
        if cb.is_halted():
            return self._reject(RejectionReason.CIRCUIT_BREAKER_HALTED, cb.status,
                                f"CB status={cb.status.value}")

        # 3. Stop-loss sanity
        if signal.side == "buy" and signal.stop_loss >= signal.entry_price:
            return self._reject(RejectionReason.STOP_LOSS_TRIGGERED, cb.status,
                                "stop_loss >= entry_price for buy")
        if signal.side == "sell" and signal.stop_loss > 0 and signal.stop_loss <= signal.entry_price:
            return self._reject(RejectionReason.STOP_LOSS_TRIGGERED, cb.status,
                                "stop_loss <= entry_price for sell")

        # 4. Buying power
        if not self.check_buying_power(signal, portfolio):
            return self._reject(RejectionReason.INSUFFICIENT_BUYING_POWER, cb.status,
                                f"buying_power={portfolio.buying_power:.2f}")

        # 5. Spread
        if not self.check_spread(signal):
            return self._reject(RejectionReason.SPREAD_TOO_WIDE, cb.status,
                                f"spread exceeds max_spread_pct={self._max_spread_pct:.3%}")

        # 6. Duplicate
        if self.is_duplicate(signal):
            return self._reject(RejectionReason.DUPLICATE_SIGNAL, cb.status,
                                f"duplicate within {self._dup_window_sec}s")

        # 7. Max daily trades
        if self._trades_today >= self._max_daily_trades:
            return self._reject(RejectionReason.MAX_DAILY_TRADES, cb.status,
                                f"trades_today={self._trades_today} >= {self._max_daily_trades}")

        # 8. Max concurrent positions
        open_pos = len([v for v in portfolio.positions.values() if v > 0])
        if signal.side == "buy" and signal.symbol not in portfolio.positions:
            if open_pos >= self._max_concurrent:
                return self._reject(RejectionReason.MAX_CONCURRENT, cb.status,
                                    f"open={open_pos} >= max_concurrent={self._max_concurrent}")

        # 9. Position sizing
        cb_mult = cb.size_multiplier()
        shares = self.calculate_position_size(signal, portfolio.equity, cb_mult)
        if shares <= 0 or (shares * signal.entry_price) < self._min_position_dollars:
            return self._reject(RejectionReason.POSITION_SIZE_ZERO, cb.status,
                                f"sized shares={shares:.2f} below min_position_dollars")

        # 10. Single-position cap
        position_weight = (shares * signal.entry_price) / max(portfolio.equity, 1e-10)
        if position_weight > self._max_single_position:
            return self._reject(RejectionReason.SINGLE_POSITION_CAP, cb.status,
                                f"weight={position_weight:.2%} > max_single={self._max_single_position:.2%}")

        # 11. Total exposure
        new_exposure = sum(portfolio.positions.values()) / max(portfolio.equity, 1e-10)
        if signal.side == "buy":
            new_exposure += position_weight
        if new_exposure > self._max_exposure:
            return self._reject(RejectionReason.TOTAL_EXPOSURE, cb.status,
                                f"total_exposure={new_exposure:.2%} > max={self._max_exposure:.2%}")

        # 12. Sector exposure
        if signal.side == "buy":
            sector_val = portfolio.sector_exposure.get(signal.sector, 0.0)
            new_sector = (sector_val + shares * signal.entry_price) / max(portfolio.equity, 1e-10)
            if new_sector > self._max_sector_exposure:
                return self._reject(RejectionReason.SECTOR_EXPOSURE, cb.status,
                                    f"sector={signal.sector} exposure={new_sector:.2%}")

        # 13. Leverage
        gross = sum(abs(v) for v in portfolio.positions.values()) / max(portfolio.equity, 1e-10)
        if signal.side == "buy":
            gross += position_weight
        if gross > self._max_leverage:
            return self._reject(RejectionReason.LEVERAGE_EXCEEDED, cb.status,
                                f"gross_leverage={gross:.2f} > max={self._max_leverage:.2f}")

        # 14. Correlation (requires market_data — skip if unavailable)
        if self._market_data is not None and signal.side == "buy":
            corr_check = self.check_correlation(signal.symbol, list(portfolio.positions.keys()))
            if corr_check == "reject":
                return self._reject(RejectionReason.TOTAL_EXPOSURE, cb.status,
                                    f"correlation with existing positions exceeds reject threshold")

        # 15. Overnight gap risk
        gap_adj = self.overnight_gap_adjustment(signal, portfolio.equity)
        max_pos_val = (cb_mult * self._max_single_position * portfolio.equity * gap_adj)
        if (shares * signal.entry_price) > max_pos_val and max_pos_val > 0:
            return self._reject(RejectionReason.OVERNIGHT_GAP_RISK, cb.status,
                                f"position exceeds overnight-gap-adjusted cap")

        # All checks passed
        decision = RiskDecision(
            approved=True,
            reason=RejectionReason.APPROVED,
            adjusted_size=shares,
            cb_status=cb.status,
            message="all checks passed",
        )
        self._log_decision(signal, decision)
        self._record_signal(signal)
        return decision

    def validate_all(
        self,
        signals: list[TradeSignal],
        portfolio: PortfolioState,
    ) -> list[RiskDecision]:
        """
        Validate a batch of signals. Stops immediately on CIRCUIT_BREAKER_HALTED.
        """
        results: list[RiskDecision] = []
        for sig in signals:
            decision = self.validate_signal(sig, portfolio)
            results.append(decision)
            if decision.reason == RejectionReason.CIRCUIT_BREAKER_HALTED:
                # Halt all remaining signals with the same reason
                for _ in signals[len(results):]:
                    results.append(RiskDecision(
                        approved=False,
                        reason=RejectionReason.CIRCUIT_BREAKER_HALTED,
                        cb_status=self.circuit_breaker.status,
                        message="batch halted by circuit breaker",
                    ))
                break
        return results

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def calculate_position_size(
        self,
        signal: TradeSignal,
        equity: float,
        cb_multiplier: float = 1.0,
    ) -> float:
        """
        Risk-based position sizing: shares = (equity * max_risk) / |entry - stop|.
        Result is capped at cb_multiplier × max_single_position × equity / entry_price.
        Returns 0.0 if stop distance is zero or entry_price is zero.
        """
        if signal.entry_price <= 0:
            return 0.0
        stop_dist = abs(signal.entry_price - signal.stop_loss)
        if stop_dist < 1e-6:
            return 0.0

        risk_dollars = equity * self._max_risk_per_trade
        raw_shares = risk_dollars / stop_dist

        gap_adj = self.overnight_gap_adjustment(signal, equity)
        cap_val = cb_multiplier * self._max_single_position * equity * gap_adj
        cap_shares = cap_val / signal.entry_price

        return float(min(raw_shares, cap_shares))

    def overnight_gap_adjustment(
        self,
        signal: TradeSignal,
        equity: float,
    ) -> float:
        """
        Returns a [0, 1] scaling factor that reduces position size when the
        overnight gap risk (overnight_gap_multiplier × portfolio_pct × equity)
        is smaller than 1.0 of the full single-position cap.

        Sells are not subject to gap-down risk; returns 1.0 for them.
        Returns 1.0 when no meaningful adjustment is needed.
        """
        if signal.side == "sell":
            return 1.0
        if equity <= 0:
            return 1.0
        gap_limit_val = self._overnight_gap_mult * self._overnight_gap_port * equity
        full_cap_val = self._max_single_position * equity
        if full_cap_val <= 0:
            return 1.0
        ratio = gap_limit_val / full_cap_val
        return float(min(ratio, 1.0))

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def get_permitted_leverage(
        self,
        regime_confidence: float,
        flicker_rate: float,
    ) -> float:
        """
        Return the maximum leverage permitted given current HMM confidence.
        Returns 1.0 (no leverage) if confidence is too low or flicker too high.
        """
        if regime_confidence < self._leverage_min_conf:
            return 1.0
        if flicker_rate > self._leverage_max_flicker:
            return 1.0
        return float(self._max_leverage)

    def check_correlation(
        self,
        symbol: str,
        existing_symbols: list[str],
    ) -> str:
        """
        Compare symbol's return correlation against existing positions.
        Returns 'ok', 'reduce', or 'reject'.
        Requires self._market_data to be set; returns 'ok' if not available.
        """
        if self._market_data is None or not existing_symbols:
            return "ok"
        try:
            bars = self._market_data.get_latest_bars(symbol, self._corr_lookback + 5)
            rets = pd.Series(bars["close"].values).pct_change().dropna()
            max_corr = 0.0
            for sym in existing_symbols:
                try:
                    other_bars = self._market_data.get_latest_bars(sym, self._corr_lookback + 5)
                    other_rets = pd.Series(other_bars["close"].values).pct_change().dropna()
                    aligned = rets.align(other_rets, join="inner")
                    r, o = aligned[0].to_numpy(dtype=float), aligned[1].to_numpy(dtype=float)
                    if len(r) < 10:
                        continue
                    corr = float(np.corrcoef(r, o)[0, 1])
                    max_corr = max(max_corr, abs(corr))
                except Exception:
                    continue
            if max_corr >= self._corr_reject:
                return "reject"
            if max_corr >= self._corr_reduce:
                return "reduce"
            return "ok"
        except Exception as exc:
            logger.warning("check_correlation failed for %s: %s", symbol, exc)
            return "ok"

    def get_sector_exposure(
        self,
        portfolio: PortfolioState,
    ) -> dict[str, float]:
        """Return sector → fraction-of-equity mapping from portfolio state."""
        if portfolio.equity <= 0:
            return {}
        return {
            sector: val / portfolio.equity
            for sector, val in portfolio.sector_exposure.items()
        }

    def is_duplicate(self, signal: TradeSignal) -> bool:
        """True if the same symbol was signalled within duplicate_window_seconds."""
        now = time.time()
        self._recent_signals = [
            (sym, ts) for sym, ts in self._recent_signals
            if now - ts < self._dup_window_sec
        ]
        return any(sym == signal.symbol for sym, _ in self._recent_signals)

    def check_spread(self, signal: TradeSignal) -> bool:
        """True if spread is acceptable (or bid/ask not provided)."""
        if signal.ask <= 0 or signal.bid <= 0:
            return True
        mid = (signal.ask + signal.bid) / 2.0
        if mid <= 0:
            return True
        spread_pct = (signal.ask - signal.bid) / mid
        return spread_pct <= self._max_spread_pct

    def check_buying_power(
        self,
        signal: TradeSignal,
        portfolio: PortfolioState,
    ) -> bool:
        """True if buying power covers the proposed order value."""
        if signal.side != "buy":
            return True
        order_value = signal.proposed_weight * portfolio.equity
        return portfolio.buying_power >= order_value

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def reset_daily_counters(self) -> None:
        """Call at market open each day."""
        self._trades_today = 0
        self._recent_signals.clear()
        self.circuit_breaker.reset_daily()

    def reset_weekly_counters(self) -> None:
        """Call at market open each Monday."""
        self.circuit_breaker.reset_weekly()

    def increment_trade_count(self) -> None:
        self._trades_today += 1

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_decision(self, signal: TradeSignal, decision: RiskDecision) -> None:
        if self._trade_logger is None:
            return
        try:
            self._trade_logger.log_risk_event(
                event=decision.reason.value,
                details={
                    "symbol": signal.symbol,
                    "side": signal.side,
                    "approved": decision.approved,
                    "cb_status": decision.cb_status.value,
                    "adjusted_size": decision.adjusted_size,
                    "message": decision.message,
                },
            )
        except Exception as exc:
            logger.debug("_log_decision error: %s", exc)

    def _record_signal(self, signal: TradeSignal) -> None:
        self._recent_signals.append((signal.symbol, signal.timestamp))

    # ------------------------------------------------------------------
    # Helpers / summary
    # ------------------------------------------------------------------

    @staticmethod
    def _reject(
        reason: RejectionReason,
        cb_status: CircuitBreakerStatus,
        message: str = "",
    ) -> RiskDecision:
        logger.info("RiskManager REJECT: %s — %s", reason.value, message)
        return RiskDecision(
            approved=False,
            reason=reason,
            cb_status=cb_status,
            message=message,
        )

    def get_risk_summary(self) -> dict:
        """Snapshot of current risk state for dashboard / monitoring."""
        return {
            "cb_status":      self.circuit_breaker.status.value,
            "cb_halted":      self.circuit_breaker.is_halted(),
            "cb_multiplier":  self.circuit_breaker.size_multiplier(),
            "trades_today":   self._trades_today,
            "lock_file":      self.circuit_breaker.lock_file_exists(),
            "was_hmm_wrong":  self.circuit_breaker.was_hmm_wrong,
        }
