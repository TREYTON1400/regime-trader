"""
risk_manager.py
15-step trade validation, circuit breaker, and position sizing for regime-trader.
All thresholds load from config['risk']. No hardcoded values.
"""
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from core import portfolio_decision as pdc
from core.data_freshness import (
    InvalidQuoteError,
    NaiveTimestampError,
    QuoteVerdict,
    StaleQuoteError,
    assert_quote_usable,
    quote_age_bounds_from_config,
)
from core.spread_policy import (
    SpreadAssessment,
    SpreadPolicy,
    SpreadPolicyError,
    assess_spread,
    spread_bounds_from_config,
)
from core.symbol_policy import (
    SymbolPolicyError,
    canonical_symbol_map,
    canonicalize_symbol,
    source_bars_required,
)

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


#: The statuses that halt new exposure. One definition, used by `is_halted`
#: and by the trip latch, so the two can never disagree.
_HALTED_STATUSES = frozenset({
    CircuitBreakerStatus.HALTED_DAILY,
    CircuitBreakerStatus.HALTED_WEEKLY,
    CircuitBreakerStatus.HALTED_PEAK,
})


class RejectionReason(Enum):
    APPROVED                = "approved"
    LOCK_FILE_EXISTS        = "lock_file_exists"
    CIRCUIT_BREAKER_HALTED  = "circuit_breaker_halted"
    STOP_LOSS_TRIGGERED     = "stop_loss_triggered"
    INSUFFICIENT_BUYING_POWER = "insufficient_buying_power"
    SPREAD_TOO_WIDE         = "spread_too_wide"
    # Execution-quote gate (R2-B2b). Four distinct reasons rather than one
    # generic refusal, because they demand different operator actions: "no
    # quote arrived", "the feed sent me something impossible", "the feed
    # works but I read it too late", and "no threshold is configured" are
    # four different faults. Collapsing them would make the diagnosis
    # ambiguous exactly when an operator is trying to tell a broken feed from
    # a slow one -- the same argument data_freshness makes for keeping
    # InvalidQuoteError and StaleQuoteError separate.
    QUOTE_UNAVAILABLE       = "quote_unavailable"
    QUOTE_INVALID           = "quote_invalid"
    QUOTE_STALE             = "quote_stale"
    SPREAD_THRESHOLD_MISSING = "spread_threshold_missing"
    DUPLICATE_SIGNAL        = "duplicate_signal"
    MAX_DAILY_TRADES        = "max_daily_trades"
    MAX_CONCURRENT          = "max_concurrent"
    POSITION_SIZE_ZERO      = "position_size_zero"
    SINGLE_POSITION_CAP     = "single_position_cap"
    TOTAL_EXPOSURE          = "total_exposure"
    SECTOR_EXPOSURE         = "sector_exposure"
    LEVERAGE_EXCEEDED       = "leverage_exceeded"
    OVERNIGHT_GAP_RISK      = "overnight_gap_risk"
    # F12 S4: a reduction whose PortfolioDecision does not describe a SELL of
    # the signal's own symbol on the sell side. Distinct from every ENTRY
    # reason so a malformed reduction is never mistaken for a sizing refusal.
    REDUCTION_INVALID       = "reduction_invalid"


class DecisionAction(Enum):
    """What an approved RiskDecision authorises (F12 S4).

    ENTRY  -- the existing exposure-increasing (or ENTRY-side SELL) route,
              `OrderExecutor.submit_order`. The default, so every existing
              producer keeps its meaning without edits.
    REDUCE -- a bounded reduction produced only by `validate_reduction` and
              accepted only by `OrderExecutor.submit_reduction`.

    Each boundary accepts EXACTLY its own member, by identity: a string, a
    foreign enum with an equal value, or an absent field is refused there."""
    ENTRY = "entry"
    REDUCE = "reduce"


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
    #: F12 S4. Sixth field, appended so positional construction of the five
    #: existing fields is unchanged. Exact type only: a str such as "entry",
    #: None, or a foreign enum is a TypeError at construction.
    action: DecisionAction = DecisionAction.ENTRY

    def __post_init__(self):
        if type(self.action) is not DecisionAction:
            raise TypeError("RiskDecision.action must be a DecisionAction, "
                            "got %s" % type(self.action).__name__)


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

class RiskInputError(ValueError):
    """An input to the authoritative drawdown calculation is unusable."""


class Drawdowns(NamedTuple):
    """
    Drawdowns as NON-POSITIVE fractions (e.g. -0.03 for a 3% loss).

    A GAIN IS 0.0, NEVER A POSITIVE NUMBER. `CircuitBreaker.evaluate`
    compares `abs(dd)` against its thresholds, so a positive "drawdown" --
    equity above its baseline -- would read as a loss of the same size and
    halt the book on a good day. Clamping to zero here is what makes the
    `abs()` there mean what it says.
    """

    daily: float
    weekly: float
    peak: float


def _require_positive_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RiskInputError(
            f"{name} must be a real number, got {value!r} of type "
            f"{type(value).__name__}.")
    number = float(value)
    if not math.isfinite(number):
        raise RiskInputError(f"{name} must be finite, got {value!r}.")
    if number <= 0.0:
        raise RiskInputError(
            f"{name} must be strictly positive, got {value!r}. A zero or "
            f"negative reference makes a drawdown meaningless.")
    return number


def compute_drawdowns(*, current_equity: object,
                      session_start_equity: object,
                      week_start_equity: object,
                      peak_equity: object) -> Drawdowns:
    """
    THE authoritative drawdown formula for the circuit breaker. PURE.

    `dd = min(0, (current - baseline) / baseline)` for each of the three
    baselines. No broker access, no clock, no global state: every input is an
    argument, so the definition can be tested exhaustively and cannot drift
    between two call sites again.

    FAILS LOUDLY RATHER THAN MISLEADING. Every input must be a finite,
    strictly positive real number; `bool`, None, strings, NaN, infinities,
    zero and negatives raise `RiskInputError`. A silently computed drawdown
    from a zero or garbage baseline is exactly the kind of number that either
    disarms the breaker or halts it for no reason.

    Raises:
        RiskInputError: an input is unusable.
    """
    equity = _require_positive_finite(current_equity, "current_equity")
    session = _require_positive_finite(session_start_equity,
                                       "session_start_equity")
    week = _require_positive_finite(week_start_equity, "week_start_equity")
    peak = _require_positive_finite(peak_equity, "peak_equity")
    return Drawdowns(
        daily=min(0.0, (equity - session) / session),
        weekly=min(0.0, (equity - week) / week),
        peak=min(0.0, (equity - peak) / peak),
    )


class TripEvent(NamedTuple):
    """
    One latched transition into a HALTED status. Diagnostic; not authority.

    `trip_seq` counts trips within this breaker's lifetime, so two events can
    never be confused for one another.
    """

    trip_seq: int
    status: "CircuitBreakerStatus"
    daily_dd: float
    weekly_dd: float
    peak_dd: float
    at: float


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
        # THREAD SAFETY (circuit-breaker L0). Two threads evaluate this
        # object today -- the bar thread and the fill stream -- and a third,
        # the risk-off worker, is coming. One re-entrant lock covers every
        # read-modify-write of `status`, and the trip LATCH below is set
        # inside the same critical section as the transition it describes,
        # so two concurrent crossings of a threshold latch exactly one trip.
        self._state_lock = threading.RLock()
        self._pending_trip: Optional[TripEvent] = None
        self._trip_count: int = 0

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
        with self._state_lock:
            return self._evaluate_locked(daily_dd, weekly_dd, peak_dd,
                                         regime_label)

    def _evaluate_locked(self, daily_dd: float, weekly_dd: float,
                         peak_dd: float,
                         regime_label: str) -> CircuitBreakerStatus:
        """The unchanged evaluation body. Caller holds `_state_lock`."""
        prev = self.status
        was_halted = prev in _HALTED_STATUSES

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

        # THE LATCH: exactly one event per entry into HALTED. Escalation
        # between halted statuses is the same trip, not a new one, and
        # nothing here ever acts on the event -- it is only recorded for a
        # single consumer (`consume_trip`). No broker action happens in this
        # class, ever.
        if (not was_halted and self.status in _HALTED_STATUSES
                and self._pending_trip is None):
            self._trip_count += 1
            self._pending_trip = TripEvent(
                trip_seq=self._trip_count, status=self.status,
                daily_dd=daily_dd, weekly_dd=weekly_dd, peak_dd=peak_dd,
                at=time.time())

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
        with self._state_lock:
            return self.status in _HALTED_STATUSES

    def consume_trip(self) -> Optional[TripEvent]:
        """
        Take the latched trip event, if any. Exactly once per trip.

        Returns None if no trip is pending. The first caller after a trip
        receives the event and every later caller receives None, so a trip
        cannot be acted on twice through this primitive.
        """
        with self._state_lock:
            trip, self._pending_trip = self._pending_trip, None
            return trip

    def restore_halted_from_replay(
            self, status: "CircuitBreakerStatus") -> None:
        """
        Restore a DURABLY ACCEPTED halt read back from the journal.

        NOT A GENERAL SETTER. Only a HALTED status is accepted, and only
        onto a breaker that is not already halted differently. It creates
        no pending trip and leaves the trip counter alone: the durable
        acceptance is already the authority, so there is nothing new to
        consume, and a later halted evaluation latches nothing because the
        breaker is already halted. Restoring the same status again is a
        no-op. Nothing here ever clears a halt.

        Raises:
            ValueError: *status* is not a HALTED member, the breaker is
                already halted with a different status, or an in-memory
                trip is pending.
        """
        if not isinstance(status, CircuitBreakerStatus) \
                or status not in _HALTED_STATUSES:
            raise ValueError(
                f"only a HALTED status can be restored, got {status!r}.")
        with self._state_lock:
            if self.status is status:
                return
            if self.status in _HALTED_STATUSES:
                raise ValueError(
                    f"breaker is already {self.status.value}; refusing to "
                    f"restore a conflicting {status.value}.")
            if self._pending_trip is not None:
                raise ValueError(
                    "an in-memory trip is pending; a replayed halt must "
                    "not be restored over it.")
            prev = self.status
            self.status = status
            logger.warning(
                "CircuitBreaker: %s → %s restored from the durable journal",
                prev.value, status.value)

    def peek_trip(self) -> Optional[TripEvent]:
        """The pending trip without consuming it. Diagnostic only."""
        with self._state_lock:
            return self._pending_trip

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
        with self._state_lock:
            if self.status in (
                CircuitBreakerStatus.REDUCED_DAILY,
                CircuitBreakerStatus.HALTED_DAILY,
            ):
                self.status = CircuitBreakerStatus.CLEAR

    def reset_weekly(self) -> None:
        """Clear weekly-level CB states on Monday open."""
        with self._state_lock:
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
        quote_fetcher: Optional[Callable[[str], Any]] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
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

        # --- Execution-quote gate (R2-B2b) -----------------------------------
        #
        # EVIDENCE ACQUISITION is injected, never constructed here. RiskManager
        # must not build a MarketData or a broker client: it is a risk
        # EVALUATOR, and a component that can create its own market-data
        # connection is one that can be tested only with a network. The
        # contract is narrow on purpose -- symbol -> normalized Quote -- so a
        # test can inject a plain function and never touch a socket.
        #
        # ABSENT FETCHER FAILS CLOSED. A RiskManager with no quote source
        # cannot establish a price, so it refuses every gated BUY with
        # QUOTE_UNAVAILABLE. It deliberately does NOT skip the gate: silently
        # proceeding when the evidence source is missing is precisely the hole
        # B2b closes, and it would be invisible in production.
        self._quote_fetcher: Optional[Callable[[str], Any]] = quote_fetcher

        # `now` is always explicit for the freshness predicates, and it is
        # evaluated AT GATE TIME rather than at signal-build time. Injectable
        # so a test can pin "exactly at the bound" and "one microsecond past
        # it" in the same run. Mirrors OrderExecutor._now_fn.
        self._now_fn: Callable[[], datetime] = (
            now_fn if now_fn is not None else lambda: datetime.now(timezone.utc)
        )

        # Gate thresholds are resolved ONCE, here, and a resolution failure is
        # REMEMBERED rather than raised. Construction must not fail: the real
        # config is already validated at startup by
        # main.load_config -> spread_policy.validate_spread_policy, so raising
        # here would only duplicate that check while making RiskManager
        # unconstructable in any context with a partial config. Instead an
        # unusable policy disables new exposure -- every gated BUY refuses
        # with SPREAD_THRESHOLD_MISSING -- which is the fail-closed outcome.
        #
        # Both the spread policy and the quote-age bounds are covered by the
        # single error, because from the gate's point of view they are the
        # same condition: no usable threshold, so no BUY can be judged.
        self._spread_policy: Optional[SpreadPolicy] = None
        self._equity_quote_max_age: Optional[float] = None
        self._crypto_quote_max_age: Optional[float] = None
        self._gate_config_error: Optional[str] = None
        try:
            broker = config.get("broker", {}) if isinstance(config, dict) else {}
            crypto_symbols = (
                broker.get("crypto_symbols") if isinstance(broker, dict) else None
            )
            self._spread_policy = spread_bounds_from_config(
                config, crypto_symbols=crypto_symbols
            )
            (self._equity_quote_max_age,
             self._crypto_quote_max_age) = quote_age_bounds_from_config(config)
        except (SpreadPolicyError, ValueError, TypeError) as exc:
            self._spread_policy = None
            self._equity_quote_max_age = None
            self._crypto_quote_max_age = None
            self._gate_config_error = str(exc)

        # Canonical symbol authority (R2-B6). Resolved ONCE, and kept
        # DELIBERATELY SEPARATE from the quote-gate try block above: an
        # ambiguous crypto symbol set must not newly disable the R2-B2b
        # execution-quote gate, whose failure surface B6 does not change.
        #
        # A resolution failure degrades correlation to its pre-B6
        # exact-string behaviour (an empty map makes canonicalization a
        # no-op) rather than raising, for the same reason the gate
        # remembers its own error: RiskManager must stay constructable
        # under a partial config. Correlation is already fail-open, so a
        # degraded map cannot manufacture a rejection -- at worst a crypto
        # holding stays unmatched, exactly as before B6.
        self._symbol_map: "Mapping[str, str]" = canonical_symbol_map(None)
        self._symbol_map_error: Optional[str] = None
        try:
            broker_cfg = config.get("broker", {}) if isinstance(config, dict) else {}
            self._symbol_map = canonical_symbol_map(
                broker_cfg.get("crypto_symbols")
                if isinstance(broker_cfg, dict) else None
            )
        except (SymbolPolicyError, ValueError, TypeError) as exc:
            self._symbol_map = canonical_symbol_map(None)
            self._symbol_map_error = str(exc)
            # The MODULE logger, resolved explicitly. `__init__`'s `logger`
            # parameter shadows the module-level name, so a bare
            # `logger.warning` here would call `.warning` on the injected
            # trade logger -- which defaults to None, turning a degraded
            # symbol map into an AttributeError that makes RiskManager
            # unconstructable. Caught by test_40d.
            logging.getLogger(__name__).warning(
                "canonical symbol map unavailable (%s); correlation falls "
                "back to exact-string symbol matching, so a crypto holding "
                "reported in broker form will not be matched to its "
                "configured pair.", exc,
            )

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
          5. Execution quote + spread (BUY only)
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

        # 5. Execution quote + spread (R2-B2b). BUY / NEW EXPOSURE ONLY.
        #
        # A "sell" TradeSignal reduces exposure. The strategy is LONG or FLAT
        # only -- regime_strategies.Direction has no SHORT member, and its
        # module docstring says "ALWAYS LONG. NEVER SHORT." -- so `sell` can
        # never be opening a position. Gating it would let a bad feed or a
        # wide market trap the bot in exposure it is trying to shed, which is
        # the opposite of a safety property.
        #
        # This is the same discrimination the repository already makes at the
        # execution boundary: OrderExecutor.submit_order and the bounded BUY
        # retry (_submit_bounded_retry) apply the R2-A3 freshness backstop on
        # the BUY side only, the unpriced _submit_market_retry is SELL-only
        # and refuses a BUY outright, and execute_rebalance dropped buy legs
        # while keeping sell legs before it was retired. B2b reuses that rule
        # rather than inventing a second one.
        if str(getattr(signal, "side", "")).lower() == "buy":
            gate = self._quote_and_spread_gate(signal, cb.status)
            if gate is not None:
                return gate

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

    def validate_reduction(
        self,
        signal: TradeSignal,
        reduction: "pdc.PortfolioDecision",
    ) -> RiskDecision:
        """
        F12 S4: validate one bounded REDUCTION. Every return path -- approval
        and each rejection -- carries `action=DecisionAction.REDUCE`, so the
        result can only ever be accepted by `OrderExecutor.submit_reduction`
        and is refused by `submit_order`.

        The quantity is the pure decision core's (`reduction.quantity`); this
        method never re-sizes it. Exposure, sector, leverage, correlation,
        quote and buying-power checks do not apply: a SELL of held shares
        sheds exposure (see step 5 of `validate_signal`). The executor's
        in-lease clamp is what bounds the quantity against fresh holdings.

        Check order (first failure wins):
          1. lock file                      LOCK_FILE_EXISTS
          2. circuit-breaker halt           CIRCUIT_BREAKER_HALTED
          3. validity: SELL action, same
             symbol, signal side "sell"     REDUCTION_INVALID
          4. duplicate                      DUPLICATE_SIGNAL
          5. max daily trades               MAX_DAILY_TRADES
          6. quantity > 0                   POSITION_SIZE_ZERO

        NO PRODUCTION CALLER (S4). Activation is a later, separately
        authorised slice.

        Raises:
            TypeError: `reduction` is not exactly a PortfolioDecision, or
                `signal` lacks `symbol`/`side`.
        """
        if type(reduction) is not pdc.PortfolioDecision:
            raise TypeError("validate_reduction requires a PortfolioDecision, "
                            "got %s" % type(reduction).__name__)
        if not hasattr(signal, "symbol") or not hasattr(signal, "side"):
            raise TypeError("validate_reduction requires a signal with "
                            "`symbol` and `side`")
        cb = self.circuit_breaker
        reduce_ = DecisionAction.REDUCE

        # 1. Lock file
        if cb.lock_file_exists():
            return self._reject(RejectionReason.LOCK_FILE_EXISTS, cb.status,
                                "trading_halted.lock exists — manual deletion required",
                                action=reduce_)

        # 2. Circuit breaker halt
        if cb.is_halted():
            return self._reject(RejectionReason.CIRCUIT_BREAKER_HALTED, cb.status,
                                f"CB status={cb.status.value}", action=reduce_)

        # 3. Validity
        if reduction.action is not pdc.PortfolioAction.SELL:
            return self._reject(RejectionReason.REDUCTION_INVALID, cb.status,
                                f"reduction action={reduction.action.value}",
                                action=reduce_)
        if reduction.symbol != signal.symbol:
            return self._reject(RejectionReason.REDUCTION_INVALID, cb.status,
                                f"reduction symbol {reduction.symbol!r} != "
                                f"signal symbol {signal.symbol!r}", action=reduce_)
        if signal.side != "sell":
            return self._reject(RejectionReason.REDUCTION_INVALID, cb.status,
                                f"reduction requires side 'sell', got {signal.side!r}",
                                action=reduce_)

        # 4. Duplicate
        if self.is_duplicate(signal):
            return self._reject(RejectionReason.DUPLICATE_SIGNAL, cb.status,
                                f"duplicate within {self._dup_window_sec}s",
                                action=reduce_)

        # 5. Max daily trades
        if self._trades_today >= self._max_daily_trades:
            return self._reject(RejectionReason.MAX_DAILY_TRADES, cb.status,
                                f"trades_today={self._trades_today} >= {self._max_daily_trades}",
                                action=reduce_)

        # 6. Quantity
        if not reduction.quantity > 0:
            return self._reject(RejectionReason.POSITION_SIZE_ZERO, cb.status,
                                f"reduction quantity={reduction.quantity}",
                                action=reduce_)

        decision = RiskDecision(
            approved=True,
            reason=RejectionReason.APPROVED,
            adjusted_size=float(reduction.quantity),
            cb_status=cb.status,
            message="reduction checks passed",
            action=reduce_,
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
        Compare symbol's return correlation against DISTINCT existing positions.

        Returns 'ok', 'reduce', or 'reject'.
        Requires self._market_data to be set; returns 'ok' if not available.

        CROSS-SYMBOL ONLY -- the candidate is never compared with itself
        (R2-B5). Before B5, `validate_signal` step 14 passed
        `portfolio.positions.keys()` straight in, which INCLUDES the
        candidate whenever it is already held, so the loop computed
        `corr(SPY, SPY) == 1.0`.

        That was not merely a redundant rejection. `max_corr` takes the
        MAXIMUM over holdings, so a self term of 1.0 SATURATES the statistic
        and discards every other measurement: `check_correlation("SPY",
        ["SPY", <uncorrelated holding>])` rejected even though the only
        distinct holding correlated at 0.11. Every add-to-position BUY was
        therefore refused regardless of the portfolio's actual
        diversification -- an artifact of self-identity, not a measurement of
        concentration -- and the ~1.2 s of bar fetches that produced the real
        evidence was thrown away.

        SELF IS DECIDED ON THE CANONICAL FORM (R2-B6). B5 compared exact
        strings, which was right for equities -- signals, `broker.symbols`
        and equity broker positions are all plain uppercase tickers -- but
        wrong for crypto, because Alpaca uses TWO deliberate
        representations:

            HELD ASSET    (positions)            BTCUSD
            TRADABLE PAIR (orders, market data)  BTC/USD

        That is documented venue semantics, not malformed legacy data: the
        positions list names what you OWN, an order names what you EXCHANGE.
        `PositionTracker` keys on the broker's form, so a held crypto
        position reached here as "BTCUSD" while the signal said "BTC/USD" --
        two different instruments to a string comparison. B6 reduces both to
        the configured pair FIRST, via `symbol_policy`, so identity and
        evidence are decided on one representation. Unknown symbols pass
        through unchanged; nothing is guessed.

        EVIDENCE IS DATE-AWARE AND USES EQUIVALENT HOLDING PERIODS (R2-B6).
        Closes are indexed by normalized UTC date, both series are SAMPLED
        onto their common date grid, and returns are computed only AFTER
        sampling. See `_correlation_closes` for why the index must survive,
        and why sampling must precede differencing:

            an equity Friday->Monday return must be compared against the
            crypto FRIDAY->MONDAY return, not the crypto Sunday->Monday one

        Differencing first and sampling second would compare a 1-day crypto
        return against a 3-day equity return and silently discard the
        weekend move -- measured at -2.10% on 2026-05-15/18, against a
        -2.68% correct Friday->Monday figure and a -0.59% Sunday->Monday
        one. A market holiday behaves identically: the equity bar index
        itself defines the session grid, so no exchange calendar is needed.

        The cross-asset statistic is therefore a SESSION-TO-SESSION return
        correlation, which is the only common ground the two calendars have
        at daily frequency. Equity/equity and crypto/crypto results are
        unchanged -- verified bit-identical to pre-B6 -- because each of
        those pairs already shares one contiguous grid.

        STILL NOT SOLVED HERE -- R2-B7 owns the broader boundary. B6 creates
        the canonical authority and applies it at THIS consumer only.
        `PositionTracker` keys, `PortfolioState` outside correlation,
        `current_weights` and the crypto rebalance, trailing-stop symbol
        routing and `modify_stop` lookups all still carry the broker form.
        Applying canonicalization there changes WHICH TRADES OCCUR -- a held
        crypto position is currently invisible to `current_weights`, so the
        rebalance reads a zero weight -- and that deserves its own review
        rather than riding along inside an evidence fix.

        Everything else is untouched by B5 and B6: thresholds, the lookback
        VALUE, `np.corrcoef`, `abs()`, maximum-over-holdings, the `len < 10`
        skip, per-pair and whole-call fail-open behaviour, and the
        `TOTAL_EXPOSURE` rejection reason.

        `abs()` is preserved as-is: a genuine -0.95 still counts as 0.95 and
        still rejects. Whether a hedge should be treated as concentration is
        a real question and not B5's or B6's.
        """
        # 1. CANONICALIZE, before anything else (R2-B6). Broker position
        #    symbols name the HELD ASSET ("BTCUSD"); signals and market data
        #    name the TRADABLE PAIR ("BTC/USD"). Both must be reduced to one
        #    representation before identity or evidence can be compared --
        #    otherwise "BTC/USD" and "BTCUSD" are two different instruments
        #    to the self-filter and two different endpoints to the data
        #    layer. Unknown symbols pass through unchanged.
        candidate = canonicalize_symbol(symbol, self._symbol_map)
        if existing_symbols:
            existing_symbols = [
                canonicalize_symbol(s, self._symbol_map)
                for s in existing_symbols
            ]

        # 2. R2-B5 self-exclusion, now operating on canonical forms, so a
        #    "BTCUSD" holding is recognised as the candidate "BTC/USD".
        if existing_symbols:
            existing_symbols = [s for s in existing_symbols if s != candidate]

        # 3. An empty comparison set reuses the guard that was already here:
        # "no distinct holding to correlate against" is the ABSENCE of
        # evidence, not evidence of concentration. Nothing is fetched, no
        # zero correlation is fabricated, and it is not an error. A
        # concentrated single holding is bounded by steps 10-13, not by this.
        if self._market_data is None or not existing_symbols:
            return "ok"
        try:
            cand_close = self._correlation_closes(candidate)
            max_corr = 0.0
            for sym in existing_symbols:
                try:
                    other_close = self._correlation_closes(sym)

                    # 4. COMMON GRID FIRST, then SAMPLE, then DIFFERENCE.
                    #    The order is the whole point of B6 -- see
                    #    `_correlation_closes` for why the reverse is wrong.
                    grid = cand_close.index.intersection(
                        other_close.index).sort_values()
                    r_series = cand_close.reindex(grid).pct_change().dropna()
                    o_series = other_close.reindex(grid).pct_change().dropna()
                    r = r_series.to_numpy(dtype=float)
                    o = o_series.to_numpy(dtype=float)
                    if len(r) < 10:
                        # Unchanged fail-open skip, now with the reason
                        # visible: "no comparable history" is a different
                        # operator fact from "low correlation", and before
                        # B6 both were silent.
                        logger.debug(
                            "check_correlation: %s vs %s skipped -- only %d "
                            "comparable return(s) on %d common date(s); "
                            "minimum is 10.",
                            candidate, sym, len(r), len(grid),
                        )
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

    def _correlation_closes(self, symbol: str) -> "pd.Series":
        """
        The date-indexed close series used as correlation evidence (R2-B6).

        Returns a `pd.Series` of closes indexed by NORMALIZED UTC DATE.

        WHY THE INDEX MUST SURVIVE. The pre-B6 construction was
        `pd.Series(bars["close"].values)`, which throws the DatetimeIndex
        away and leaves a RangeIndex. `align(join="inner")` then joined two
        assets by ROW POSITION. Measured at the production lookback: SPY
        returned 65 bars spanning 95 calendar days while BTC/USD returned 65
        spanning 64 -- the same COUNT over windows a month apart -- so row 1
        of one was 2026-06-05 and row 1 of the other 2026-07-06. The
        resulting number was not an imprecise correlation; it was unrelated
        to the truth. Measured BTC/USD vs SPY: -0.1401 positional against
        +0.3581 correctly aligned -- the wrong SIGN. Equity-versus-equity
        was unaffected only because those pairs share one NYSE grid.

        WHY NORMALIZED DATE AND NOT RAW TIMESTAMP. Alpaca stamps daily
        equity bars at 00:00 America/New_York expressed in UTC -- 04:00
        during EDT, 05:00 during EST -- and crypto bars at 00:00 UTC. So the
        exact-timestamp intersection of an equity and a crypto window is
        ZERO, and a "date-aware" fix that simply preserved the index and
        aligned on timestamps would silently drop every cross-asset pair
        below the 10-return minimum: the same invisibility as before B6,
        reached by a different route and much harder to notice. Normalizing
        gives 46 common dates on the same data, and was verified across a
        DST boundary to equal the ET session date for all 400 sampled bars.

        NO NEW COERCION POLICY. `close` arrives float64 for both classes and
        `MarketData._validate_data` has already run, so nothing here calls
        `pd.to_numeric` or chooses an `errors=` behaviour. Whatever the
        retrieval layer returns is the authority, and an arithmetic failure
        lands in the caller's per-pair `except` exactly as before.

        SOURCE LENGTH IS ASSET-AWARE (`symbol_policy.source_bars_required`).
        Equity still requests `lookback + 5` -- 65 for the configured 60,
        byte-for-byte the pre-B6 value. Crypto requests ~93, because 65
        crypto calendar bars contain only ~46 equity sessions and so
        delivered ~45 of the configured 60 comparable returns.

        Asset class comes from `MarketData._is_crypto`, the repository's one
        classifier, imported locally so the risk layer carries no
        module-level dependency on the retrieval layer -- mirroring
        `_quote_and_spread_gate`.
        """
        from core.market_data import MarketData

        n = source_bars_required(
            self._corr_lookback, is_crypto=MarketData._is_crypto(symbol))
        bars = self._market_data.get_latest_bars(symbol, n)
        close = bars["close"].copy()
        close.index = close.index.normalize()
        return close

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

    def check_spread(self, verdict: QuoteVerdict) -> SpreadAssessment:
        """
        Measure a VALIDATED quote against the configured spread policy.

        R2-B2b replaced the pre-B2 implementation entirely. That version took
        a TradeSignal, re-derived spread from `signal.bid`/`signal.ask`, and
        compared it against a local `max_spread_pct` -- and because production
        signals carried 0.0/0.0 it hit its own `return True` guard and could
        never reject. Both halves of that were wrong: the fail-OPEN guard, and
        a second copy of the spread arithmetic living outside the policy
        module.

        Now it takes a `QuoteVerdict` -- meaning structure and freshness are
        already settled -- and delegates to `spread_policy.assess_spread`.
        There is exactly one spread threshold and one spread formula in the
        repository, both in `core/spread_policy.py`.

        Taking a verdict rather than a signal is also what makes the ordering
        unforgeable: it is impossible to call this with an unvalidated quote,
        because a QuoteVerdict can only be produced by `assert_quote_usable`.
        A crossed quote has a NEGATIVE spread and `negative <= max_bps` is
        True, so a width test on unvalidated input would wave a crossed book
        straight through.

        Args:
            verdict: From `assert_quote_usable`. Its bid/ask are proven
                     finite, strictly positive and non-crossed.

        Returns:
            SpreadAssessment -- `acceptable` is the verdict, the rest is the
            evidence behind it.

        Raises:
            SpreadPolicyError: no threshold applies (unconfigured crypto pair,
                               or the policy failed to load at construction).
        """
        if self._spread_policy is None:
            raise SpreadPolicyError(
                f"spread policy unavailable, so no quote can be judged: "
                f"{self._gate_config_error or 'not configured'}"
            )
        return assess_spread(
            verdict.bid,
            verdict.ask,
            symbol=verdict.symbol,
            is_crypto=verdict.is_crypto,
            policy=self._spread_policy,
        )

    def quote_age_bounds(self) -> "tuple[Optional[float], Optional[float]]":
        """
        The resolved (equity, crypto) quote-age bounds, in seconds.

        Added by R2-B3b so `OrderExecutor` can validate an execution-time
        quote against the SAME bounds this RiskManager resolved at
        construction, without reaching into private attributes and without
        re-ingesting config independently -- two copies of a safety bound is
        how they drift.

        Deliberately narrow: it exposes these two numbers and nothing else of
        the risk configuration. Spread policy is NOT exposed here, because
        `check_spread` already provides it as behaviour rather than as data,
        which keeps RiskManager the single spread-policy authority.

        Returns:
            (equity_max_age_seconds, crypto_max_age_seconds), or (None, None)
            when the gate could not be configured -- in which case a caller
            must refuse rather than substitute its own numbers.
        """
        return (self._equity_quote_max_age, self._crypto_quote_max_age)

    # ------------------------------------------------------------------
    # Execution-quote gate (R2-B2b)
    # ------------------------------------------------------------------

    def _quote_and_spread_gate(
        self,
        signal: TradeSignal,
        cb_status: "CircuitBreakerStatus",
    ) -> Optional[RiskDecision]:
        """
        Refuse a BUY whose execution quote is missing, broken, stale or wide.

        Returns None to continue the risk chain, or the RiskDecision that
        refuses it. BUY ONLY -- the caller enforces that, see `validate_signal`.

        ONE QUOTE, ONE FETCH. The fetcher is invoked exactly once and the
        SAME evidence flows through structural validation, freshness
        validation and spread assessment. Fetching a second quote for the
        spread stage would mean validating quote A and judging quote B, which
        is the class of bug this whole R2 series exists to remove.

        PINNED ORDER, and the order is a safety property:

            asset class -> policy present -> fetcher present -> fetch
              -> assert_quote_usable (structure, then provenance, then age)
              -> assess_spread
              -> attach evidence

        Structure and freshness settle before width. A quote that is both
        crossed and wide reports QUOTE_INVALID, and one that is both stale and
        wide reports QUOTE_STALE, because the earlier fault is the one an
        operator must act on.

        On success the VALIDATED bid/ask are written onto *signal*. That is a
        deliberate mutation of the caller's object: the executor and the order
        log read the signal, so the evidence has to travel with it. Nothing is
        written on any refusal path, so bid/ask stay 0.0/0.0 exactly as before
        whenever the gate refuses -- a partially-populated signal must never
        escape.
        """
        symbol = getattr(signal, "symbol", None)

        # 1. Asset class. Classification is MarketData's job -- the
        #    repository's one classifier -- so a symbol it cannot classify has
        #    no applicable policy. Imported locally, mirroring
        #    OrderExecutor._refuse_if_stale_for_new_exposure, so the risk
        #    layer does not carry a module-level dependency on the retrieval
        #    layer.
        if not isinstance(symbol, str) or not symbol.strip():
            return self._reject_quote_gate(
                signal, RejectionReason.SPREAD_THRESHOLD_MISSING, cb_status,
                f"unusable symbol {symbol!r}: asset class cannot be "
                f"determined, so no spread threshold applies",
            )
        from core.market_data import MarketData
        is_crypto = MarketData._is_crypto(symbol)

        # 2. Gate thresholds resolved at construction?
        if self._spread_policy is None or self._equity_quote_max_age is None:
            return self._reject_quote_gate(
                signal, RejectionReason.SPREAD_THRESHOLD_MISSING, cb_status,
                f"execution-quote gate is not configured, so no new exposure "
                f"can be priced: {self._gate_config_error or 'not configured'}",
            )

        # 3. Evidence source injected?
        if self._quote_fetcher is None:
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_UNAVAILABLE, cb_status,
                "no quote source is wired into RiskManager, so no price can "
                "be established for new exposure. Refused rather than "
                "skipped: a missing evidence source must not silently "
                "disable the gate",
            )

        # 4. Fetch, exactly once.
        try:
            quote = self._quote_fetcher(symbol)
        except Exception as exc:
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_UNAVAILABLE, cb_status,
                f"quote fetch failed for {symbol}: "
                f"{type(exc).__name__}: {exc}",
            )
        if quote is None:
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_UNAVAILABLE, cb_status,
                f"no quote available for {symbol}",
            )

        # 5. R2-B1 structural + freshness validation, on that one quote.
        try:
            verdict = assert_quote_usable(
                quote,
                now=self._now_fn(),
                is_crypto=is_crypto,
                symbol=symbol,
                equity_max_age_seconds=self._equity_quote_max_age,
                crypto_max_age_seconds=self._crypto_quote_max_age,
            )
        except StaleQuoteError as exc:
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_STALE, cb_status, str(exc))
        except InvalidQuoteError as exc:
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_INVALID, cb_status, str(exc))
        except (NaiveTimestampError, TypeError, ValueError) as exc:
            # A naive `now`, a non-datetime `now`, or an unusable age bound.
            # These are OUR faults rather than the feed's, but the outcome
            # must still be a refusal -- an unjudgeable quote cannot price new
            # exposure.
            return self._reject_quote_gate(
                signal, RejectionReason.QUOTE_INVALID, cb_status,
                f"quote for {symbol} could not be judged: "
                f"{type(exc).__name__}: {exc}",
            )

        # 6. R2-B2 spread policy, against that SAME verdict.
        try:
            assessment = self.check_spread(verdict)
        except SpreadPolicyError as exc:
            return self._reject_quote_gate(
                signal, RejectionReason.SPREAD_THRESHOLD_MISSING, cb_status,
                str(exc))

        if not assessment.acceptable:
            return self._reject_quote_gate(
                signal, RejectionReason.SPREAD_TOO_WIDE, cb_status,
                f"{symbol}: spread {assessment.spread_bps:.2f} bps "
                f"(${assessment.spread_usd:.4f} on a ${assessment.mid:.4f} "
                f"mid) exceeds the {assessment.max_bps:g} bps bound for "
                f"{'crypto' if is_crypto else 'equity'}",
            )

        # 7. Passed. Attach the validated evidence to the signal.
        signal.bid = verdict.bid
        signal.ask = verdict.ask
        return None

    def _reject_quote_gate(
        self,
        signal: TradeSignal,
        reason: RejectionReason,
        cb_status: "CircuitBreakerStatus",
        message: str,
    ) -> RiskDecision:
        """
        Refuse a BUY at the quote gate, and record it durably first.

        The durable record is emitted BEFORE the decision propagates, because
        several existing call sites log a rejection at INFO or DEBUG and move
        on -- the same reasoning behind
        OrderExecutor._log_stale_refusal. Carries symbol, side, reason,
        proposed weight and regime: enough to diagnose, and no credential,
        account id, balance or quantity.
        """
        if self._trade_logger is not None:
            try:
                self._trade_logger.log_rejection(
                    trade_id="",
                    symbol=str(getattr(signal, "symbol", "") or ""),
                    side=str(getattr(signal, "side", "") or ""),
                    rejection_reason=reason.value,
                    proposed_weight=float(
                        getattr(signal, "proposed_weight", 0.0) or 0.0),
                    regime=str(getattr(signal, "regime_name", "") or ""),
                )
            except Exception as exc:      # observability must not break the gate
                logger.debug("log_rejection failed: %s", exc)
        return self._reject(reason, cb_status, message)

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
                    "action": decision.action.value,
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
        *,
        action: DecisionAction = DecisionAction.ENTRY,
    ) -> RiskDecision:
        logger.info("RiskManager REJECT: %s — %s", reason.value, message)
        return RiskDecision(
            approved=False,
            reason=reason,
            cb_status=cb_status,
            message=message,
            action=action,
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
