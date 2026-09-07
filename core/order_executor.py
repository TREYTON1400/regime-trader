"""
order_executor.py
Handles order creation, submission, modification, and cancellation.
All orders must be pre-approved by RiskManager before reaching this module.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Callable, Optional

from alpaca.trading.requests import (
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)
from alpaca.trading.enums import OrderSide as alpaca_OrderSide
from alpaca.trading.enums import OrderClass, TimeInForce

from core.alpaca_client import AlpacaClient
from core.data_freshness import (
    StaleMarketDataError,
    StaleRegimeError,
    assert_market_data_asof_fresh,
    assert_regime_fresh,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class DryRunMutationError(RuntimeError):
    """
    A broker mutation was attempted through OrderExecutor while the executor
    was constructed with dry_run=True.

    This is a *backstop*, not the normal dry-run mechanism. Correctly written
    callers check their own dry-run state and skip the executor call entirely
    (see the `if not self._dry_run:` guards in core/orchestrator.py), so this
    error should never be raised in working code. When it is raised, a caller
    forgot its guard and the executor refused the mutation on its behalf.

    Deliberately a dedicated type rather than a generic ValueError/RuntimeError
    so callers can distinguish "refused because we are simulating" from a real
    broker failure, exactly as ModelProvenanceError is separable from artifact
    corruption.
    """


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class OrderSideLocal(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Backward-compat enums / dataclasses expected by core/__init__.py
# ---------------------------------------------------------------------------

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class OrderResult:
    """Outcome of a single order submission (backward-compat with main.py)."""
    order_id: str
    symbol: str
    side: "OrderSide"
    qty: float
    filled_qty: float
    filled_avg_price: float
    status: str
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# New Phase 5/6 dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OrderRecord:
    """Full internal record of an order throughout its lifecycle."""
    trade_id: str
    symbol: str
    side: str
    order_type: str
    qty: float
    limit_price: Optional[float]
    stop_loss: float
    take_profit: Optional[float]
    submitted_at: datetime
    filled_at: Optional[datetime]
    filled_qty: float
    filled_avg_price: float
    status: OrderStatus
    alpaca_order_id: Optional[str]
    regime_at_entry: str
    confidence_at_entry: float
    risk_decision_id: str
    error: Optional[str] = None
    modifications: list = field(default_factory=list)


@dataclass
class FillResult:
    """Result returned to the caller after submit_order / submit_bracket_order."""
    trade_id: str
    order_record: OrderRecord
    success: bool
    message: str


# ---------------------------------------------------------------------------
# _ALPACA_TERMINAL_STATUSES  — string values returned by alpaca-py
# ---------------------------------------------------------------------------

_FILLED_STATUSES = {"filled"}
_CANCELLED_STATUSES = {"canceled", "cancelled", "expired", "replaced",
                       "done_for_day", "rejected", "stopped", "suspended",
                       "pending_cancel", "pending_replace"}


def _alpaca_status_str(order) -> str:
    """Normalise alpaca order.status to a lowercase string."""
    raw = order.status
    if hasattr(raw, "value"):
        return str(raw.value).lower()
    return str(raw).lower()


# ---------------------------------------------------------------------------
# OrderExecutor
# ---------------------------------------------------------------------------

class OrderExecutor:
    """
    Submits, tracks, and cancels orders via AlpacaClient.
    Enforces that every signal-driven order has a valid RiskDecision approval.

    execute_rebalance() computes the delta between current and target weights,
    determines buy/sell order sizes, and submits them in a safe sequence
    (sells before buys to free up buying power).
    """

    def __init__(
        self,
        client: AlpacaClient,
        risk_manager,
        config: dict = None,
        logger=None,
        *,
        dry_run: bool = False,
        now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        """
        Initialise with live API client, risk gate, and optional config.

        Args:
            client:       Authenticated AlpacaClient instance.
            risk_manager: RiskManager instance (for future inline checks; currently
                          the caller is responsible for pre-approval via RiskDecision).
            config:       Full application config dict.  Reads broker sub-section.
            logger:       Optional TradeLogger or stdlib logger.  All calls are
                          guarded so None is safe.
            now_fn:       Keyword-only. Callable returning the current
                          timezone-aware time, used only by the freshness
                          backstop. Injected rather than read inline so the
                          backstop is deterministically testable -- a
                          pd.Timestamp.now() buried in each mutation method
                          could not be frozen, and an untestable time source
                          is how a delayed-signal check quietly stops working.
                          Defaults to datetime.now(timezone.utc).
            dry_run:      Keyword-only. When True, every broker-mutating method
                          refuses with DryRunMutationError before contacting the
                          broker. Bound once here so a caller cannot omit it at an
                          individual call site.

        The default is False on purpose. An omitted argument must yield a *live*
        executor: silently disabling order submission would also silently disable
        circuit-breaker liquidation and shutdown order cancellation, which is more
        dangerous than an ungated executor. Safety comes from there being exactly
        one production construction site, which passes the resolved state
        explicitly.
        """
        self._client = client
        self._risk_manager = risk_manager
        self._logger = logger
        self._dry_run: bool = bool(dry_run)
        self._now_fn: Callable[[], datetime] = (
            now_fn if now_fn is not None
            else (lambda: datetime.now(timezone.utc))
        )

        # Pull broker sub-section if present
        bc = (config or {}).get("broker", config or {})

        self._offset_pct: float = float(bc.get("limit_order_offset_pct", 0.001))
        self._timeout: int = int(bc.get("order_timeout_seconds", 30))
        self._rr_ratio: float = float(bc.get("default_rr_ratio", 2.0))
        self._retry_as_market: bool = bool(bc.get("retry_as_market", True))

        # Internal order log keyed by trade_id
        self._order_log: dict[str, OrderRecord] = {}

    # ------------------------------------------------------------------
    # Dry-run backstop
    # ------------------------------------------------------------------

    def _refuse_if_dry_run(self, action: str, detail: str = "") -> None:
        """
        Refuse a broker mutation when this executor is in dry-run mode.

        Inert in live mode: returns on the first line when self._dry_run is
        False, so live behaviour — including circuit-breaker liquidation and
        shutdown order cancellation — is byte-for-byte unchanged.

        In dry-run mode it emits a CRITICAL record *before* raising. The record
        matters independently of the exception: several existing callers wrap
        executor calls in `except Exception`, which would soften a bare raise to
        an error log, so the CRITICAL line is what guarantees a durable trace of
        the missing caller-side guard.

        Args:
            action: Name of the mutation that was attempted, e.g. "submit_order".
            detail: Short non-sensitive context, e.g. a symbol. Never a credential
                    or an account identifier.

        Raises:
            DryRunMutationError: Always, when self._dry_run is True.
        """
        if not self._dry_run:
            return

        message = (
            "[DRY RUN] would %s %s — refused at the OrderExecutor boundary; "
            "no broker call was made. A caller reached the executor without "
            "checking its own dry-run state."
        )
        logger.critical(message, action, detail)
        if self._logger is not None:
            try:
                self._logger.critical(message, action, detail)
            except Exception:  # pragma: no cover - logger is best-effort
                pass

        raise DryRunMutationError(
            f"dry-run: refusing to {action} {detail}".strip()
            + " — no broker call was made"
        )

    # ------------------------------------------------------------------
    # Freshness backstop for exposure-increasing mutations (R2-A3)
    # ------------------------------------------------------------------

    def _refuse_if_stale_for_new_exposure(
        self,
        action: str,
        symbol: str,
        market_data_asof,
        regime_asof,
        *,
        timeframe: str = "1Day",
    ) -> None:
        """
        Refuse an exposure-INCREASING mutation whose provenance is stale.

        The Orchestrator's A1 and A2 gates remain the primary mechanism and
        are unchanged; a correctly written caller refuses early and this is
        never reached. It fires only on a bypass, a delayed signal, or a retry
        that aged out -- each an anomaly, hence CRITICAL rather than WARNING.

        Time comes from the injected `self._now_fn`, evaluated HERE rather
        than when the signal was built. That is the whole point: a decision
        that was fresh at 09:30 can be stale by the time a limit order times
        out and the market retry fires.

        Asset class comes from `MarketData._is_crypto`, the repository's own
        classifier, so equity provenance is judged by NYSE session semantics
        and crypto by its 24/7 age bound. `regime_asof` is ALWAYS judged by
        equity session semantics, because the regime comes from the equity
        daily HMM even when the crypto path borrows it.

        Both predicates are the ones committed for A1 and A2 -- no third rule.

        Args:
            action:           Mutation being attempted, for diagnostics.
            symbol:           Ticker.
            market_data_asof: Newest venue observation behind the decision.
            regime_asof:      Observation behind the authorising regime.
            timeframe:        For diagnostics.

        Raises:
            StaleMarketDataError: market-data provenance unknown or stale.
            StaleRegimeError:     regime provenance unknown or stale.
        """
        from core.market_data import MarketData

        now = self._now_fn()

        try:
            assert_market_data_asof_fresh(
                market_data_asof,
                now,
                symbol=symbol,
                timeframe=timeframe,
                is_crypto=MarketData._is_crypto(symbol),
            )
        except StaleMarketDataError as exc:
            self._log_stale_refusal(action, symbol, "market data", exc)
            raise

        try:
            assert_regime_fresh(regime_asof, now, label=symbol)
        except StaleRegimeError as exc:
            self._log_stale_refusal(action, symbol, "regime", exc)
            raise

    def _log_stale_refusal(self, action: str, symbol: str, kind: str,
                           exc: Exception) -> None:
        """
        Emit the durable record BEFORE the refusal propagates.

        Several existing callers wrap executor calls in `except Exception`,
        which would soften a bare raise into an error log, so the CRITICAL
        line is what guarantees a trace. Carries no credential, account id,
        balance or quantity.
        """
        message = (
            "[STALE PROVENANCE] refusing %s for %s at the OrderExecutor "
            "boundary: %s provenance is not fresh — no broker call was made. "
            "The Orchestrator gates should have refused this earlier, so this "
            "indicates a bypass, a delayed signal, or a retry that aged out. "
            "%s"
        )
        logger.critical(message, action, symbol, kind, exc)
        if self._logger is not None:
            try:
                self._logger.critical(message, action, symbol, kind, exc)
            except Exception:  # pragma: no cover - logger is best-effort
                pass

    # ------------------------------------------------------------------
    # Public — signal-driven order submission
    # ------------------------------------------------------------------

    def submit_order(self, signal, risk_decision) -> FillResult:
        """
        Submit a limit order for *signal* after risk approval.

        Steps:
          1. Verify approval.
          2. Compute limit price with small offset.
          3. Determine share count from risk_decision.adjusted_size or proposed_weight.
          4. Submit as LimitOrderRequest; poll for fill.
          5. If not filled within timeout: cancel and optionally retry as market.

        Args:
            signal:        TradeSignal instance.
            risk_decision: RiskDecision that must be approved.

        Returns:
            FillResult with success flag and the updated OrderRecord.
        """
        self._refuse_if_dry_run("submit_order", signal.symbol)

        # Freshness backstop (R2-A3), BUY side only. A "sell" TradeSignal
        # reduces exposure -- the crypto path emits Direction.FLAT -> "sell"
        # -- and stale data must never trap the bot in a position.
        if str(getattr(signal, "side", "")).lower() == "buy":
            self._refuse_if_stale_for_new_exposure(
                "submit_order", signal.symbol,
                getattr(signal, "market_data_asof", None),
                getattr(signal, "regime_asof", None),
            )

        if not risk_decision.approved:
            raise ValueError(
                f"Cannot submit order for {signal.symbol}: "
                f"risk_decision not approved ({risk_decision.reason.value})"
            )

        trade_id = self._generate_trade_id()
        limit_price = self._compute_limit_price(signal.entry_price, signal.side)
        shares = self._resolve_shares(signal, risk_decision)

        alpaca_side = (
            alpaca_OrderSide.BUY if signal.side.lower() == "buy" else alpaca_OrderSide.SELL
        )

        order_req = LimitOrderRequest(
            symbol=signal.symbol,
            qty=shares,
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
        )

        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
        except Exception as exc:
            record = OrderRecord(
                trade_id=trade_id,
                symbol=signal.symbol,
                side=signal.side,
                order_type="limit",
                qty=shares,
                limit_price=limit_price,
                stop_loss=signal.stop_loss,
                take_profit=None,
                submitted_at=datetime.utcnow(),
                filled_at=None,
                filled_qty=0.0,
                filled_avg_price=0.0,
                status=OrderStatus.FAILED,
                alpaca_order_id=None,
                regime_at_entry=signal.regime_name,
                confidence_at_entry=signal.confidence,
                risk_decision_id=str(id(risk_decision)),
                error=str(exc),
            )
            self._order_log[trade_id] = record
            if self._logger:
                self._logger.log_error(f"submit_order failed for {signal.symbol}: {exc}")
            return FillResult(
                trade_id=trade_id,
                order_record=record,
                success=False,
                message=str(exc),
            )

        alpaca_id = str(order.id)
        record = OrderRecord(
            trade_id=trade_id,
            symbol=signal.symbol,
            side=signal.side,
            order_type="limit",
            qty=shares,
            limit_price=limit_price,
            stop_loss=signal.stop_loss,
            take_profit=None,
            submitted_at=datetime.utcnow(),
            filled_at=None,
            filled_qty=0.0,
            filled_avg_price=0.0,
            status=OrderStatus.SUBMITTED,
            alpaca_order_id=alpaca_id,
            regime_at_entry=signal.regime_name,
            confidence_at_entry=signal.confidence,
            risk_decision_id=str(id(risk_decision)),
        )
        self._order_log[trade_id] = record

        # Poll for fill
        final_status = self._poll_for_fill(alpaca_id, self._timeout)

        if final_status == OrderStatus.FILLED:
            return self._finalize_fill(record, alpaca_id, success=True,
                                       message="limit order filled")

        # Not filled — cancel the limit order
        try:
            self._client._trading.cancel_order_by_id(alpaca_id)
        except Exception:
            pass  # May already be cancelled / expired
        record.status = OrderStatus.CANCELLED

        if self._retry_as_market:
            return self._submit_market_retry(signal, record, shares, alpaca_side, trade_id)

        self._order_log[trade_id] = record
        return FillResult(
            trade_id=trade_id,
            order_record=record,
            success=False,
            message="limit order not filled within timeout; market retry disabled",
        )

    def submit_bracket_order(self, signal, risk_decision) -> FillResult:
        """
        Submit a bracket (limit entry + take-profit + stop-loss) order.

        Take-profit is computed from the configured R:R ratio:
          BUY:  tp = entry + rr_ratio * |entry - stop_loss|
          SELL: tp = entry - rr_ratio * |entry - stop_loss|

        Args:
            signal:        TradeSignal instance.
            risk_decision: RiskDecision that must be approved.

        Returns:
            FillResult with success flag and the updated OrderRecord.
        """
        self._refuse_if_dry_run("submit_bracket_order", signal.symbol)

        # Freshness backstop (R2-A3), BUY side only — see submit_order.
        if str(getattr(signal, "side", "")).lower() == "buy":
            self._refuse_if_stale_for_new_exposure(
                "submit_bracket_order", signal.symbol,
                getattr(signal, "market_data_asof", None),
                getattr(signal, "regime_asof", None),
            )

        if not risk_decision.approved:
            raise ValueError(
                f"Cannot submit bracket order for {signal.symbol}: "
                f"risk_decision not approved ({risk_decision.reason.value})"
            )

        trade_id = self._generate_trade_id()
        limit_price = self._compute_limit_price(signal.entry_price, signal.side)
        shares = self._resolve_shares(signal, risk_decision)
        stop_dist = abs(signal.entry_price - signal.stop_loss)

        if signal.side.lower() == "buy":
            take_profit = signal.entry_price + self._rr_ratio * stop_dist
            alpaca_side = alpaca_OrderSide.BUY
        else:
            take_profit = signal.entry_price - self._rr_ratio * stop_dist
            alpaca_side = alpaca_OrderSide.SELL

        take_profit = round(take_profit, 2)
        stop_loss = round(signal.stop_loss, 2)

        order_req = LimitOrderRequest(
            symbol=signal.symbol,
            qty=shares,
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
            order_class=OrderClass.BRACKET,
            take_profit=TakeProfitRequest(limit_price=take_profit),
            stop_loss=StopLossRequest(stop_price=stop_loss),
        )

        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
        except Exception as exc:
            record = OrderRecord(
                trade_id=trade_id,
                symbol=signal.symbol,
                side=signal.side,
                order_type="bracket",
                qty=shares,
                limit_price=limit_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                submitted_at=datetime.utcnow(),
                filled_at=None,
                filled_qty=0.0,
                filled_avg_price=0.0,
                status=OrderStatus.FAILED,
                alpaca_order_id=None,
                regime_at_entry=signal.regime_name,
                confidence_at_entry=signal.confidence,
                risk_decision_id=str(id(risk_decision)),
                error=str(exc),
            )
            self._order_log[trade_id] = record
            if self._logger:
                self._logger.log_error(
                    f"submit_bracket_order failed for {signal.symbol}: {exc}"
                )
            return FillResult(
                trade_id=trade_id,
                order_record=record,
                success=False,
                message=str(exc),
            )

        alpaca_id = str(order.id)
        record = OrderRecord(
            trade_id=trade_id,
            symbol=signal.symbol,
            side=signal.side,
            order_type="bracket",
            qty=shares,
            limit_price=limit_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            submitted_at=datetime.utcnow(),
            filled_at=None,
            filled_qty=0.0,
            filled_avg_price=0.0,
            status=OrderStatus.SUBMITTED,
            alpaca_order_id=alpaca_id,
            regime_at_entry=signal.regime_name,
            confidence_at_entry=signal.confidence,
            risk_decision_id=str(id(risk_decision)),
        )
        self._order_log[trade_id] = record

        final_status = self._poll_for_fill(alpaca_id, self._timeout)

        if final_status == OrderStatus.FILLED:
            return self._finalize_fill(record, alpaca_id, success=True,
                                       message="bracket order filled")

        # Not filled within timeout — cancel
        try:
            self._client._trading.cancel_order_by_id(alpaca_id)
        except Exception:
            pass
        record.status = OrderStatus.CANCELLED
        self._order_log[trade_id] = record

        return FillResult(
            trade_id=trade_id,
            order_record=record,
            success=False,
            message="bracket order not filled within timeout",
        )

    # ------------------------------------------------------------------
    # Stop modification
    # ------------------------------------------------------------------

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """
        Tighten the stop-loss on the most recent open/filled order for *symbol*.

        Only tightening is allowed:
          BUY  orders: new_stop must be > current_stop (move stop up).
          SELL orders: new_stop must be < current_stop (move stop down).

        Args:
            symbol:   Ticker symbol.
            new_stop: New stop-loss price.

        Returns:
            True if modification was submitted successfully, False otherwise.
        """
        self._refuse_if_dry_run("modify_stop", f"{symbol} stop->{new_stop}")

        record = self._find_active_record(symbol)
        if record is None:
            logging.getLogger(__name__).debug(
                "modify_stop: no active order record for %s (normal after restart)", symbol
            )
            return False

        current_stop = record.stop_loss

        if record.side.lower() == "buy":
            if new_stop <= current_stop:
                logging.getLogger(__name__).warning(
                    "modify_stop: refused to widen stop for BUY %s "
                    "(current=%.4f new=%.4f)",
                    symbol, current_stop, new_stop,
                )
                return False
        else:  # sell / short
            if new_stop >= current_stop:
                logging.getLogger(__name__).warning(
                    "modify_stop: refused to widen stop for SELL %s "
                    "(current=%.4f new=%.4f)",
                    symbol, current_stop, new_stop,
                )
                return False

        try:
            self._client._trading.replace_order_by_id(
                record.alpaca_order_id,
                ReplaceOrderRequest(stop_price=new_stop),
            )
        except Exception as exc:
            if self._logger:
                self._logger.log_error(
                    f"modify_stop failed for {symbol}: {exc}"
                )
            return False

        record.modifications.append({
            "ts": datetime.utcnow().isoformat(),
            "field": "stop_loss",
            "old": current_stop,
            "new": new_stop,
        })
        record.stop_loss = new_stop
        return True

    # ------------------------------------------------------------------
    # Order cancellation
    # ------------------------------------------------------------------

    def cancel_order(self, trade_id: str) -> bool:
        """
        Cancel a single order identified by our internal trade_id.

        Args:
            trade_id: Internal UUID assigned at submission time.

        Returns:
            True if cancellation was submitted, False if not found / already terminal.
        """
        self._refuse_if_dry_run("cancel_order", f"trade_id={trade_id}")

        record = self._order_log.get(trade_id)
        if record is None:
            return False

        if record.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.FAILED,
        ):
            return False

        if record.alpaca_order_id is None:
            return False

        try:
            self._client._trading.cancel_order_by_id(record.alpaca_order_id)
        except Exception as exc:
            if self._logger:
                self._logger.log_error(
                    f"cancel_order failed for trade_id={trade_id}: {exc}"
                )
            return False

        record.status = OrderStatus.CANCELLED
        return True

    def cancel_all_orders(self) -> int:
        """
        Cancel all open orders via the broker and mark in-flight records.

        Returns:
            Number of orders cancelled as reported by the broker.
        """
        self._refuse_if_dry_run("cancel_all_orders")

        count = self._client.cancel_all_orders()

        # Mark any in-flight records so local state is consistent
        for record in self._order_log.values():
            if record.status in (OrderStatus.SUBMITTED, OrderStatus.PENDING,
                                 OrderStatus.PARTIALLY_FILLED):
                record.status = OrderStatus.CANCELLED

        return count

    # ------------------------------------------------------------------
    # Position closing
    # ------------------------------------------------------------------

    def close_position(self, symbol: str, reason: str = "manual") -> FillResult:
        """
        Close the entire open position for *symbol* with a market order.

        Args:
            symbol: Ticker symbol.
            reason: Human-readable reason logged alongside the closure.

        Returns:
            FillResult indicating success or failure.
        """
        self._refuse_if_dry_run("close_position", f"{symbol} (reason={reason})")

        position = self._client.get_position(symbol)
        if position is None:
            trade_id = self._generate_trade_id()
            empty_record = OrderRecord(
                trade_id=trade_id,
                symbol=symbol,
                side="sell",
                order_type="market",
                qty=0.0,
                limit_price=None,
                stop_loss=0.0,
                take_profit=None,
                submitted_at=datetime.utcnow(),
                filled_at=None,
                filled_qty=0.0,
                filled_avg_price=0.0,
                status=OrderStatus.FAILED,
                alpaca_order_id=None,
                regime_at_entry="",
                confidence_at_entry=0.0,
                risk_decision_id="",
                error="no position",
            )
            return FillResult(
                trade_id=trade_id,
                order_record=empty_record,
                success=False,
                message="no position",
            )

        # Determine closing side
        is_long = position.side.lower() in ("long", "buy")
        close_side = alpaca_OrderSide.SELL if is_long else alpaca_OrderSide.BUY
        close_side_str = "sell" if is_long else "buy"
        qty = abs(position.qty)

        trade_id = self._generate_trade_id()
        order_req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=close_side,
            time_in_force=TimeInForce.DAY,
        )

        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
        except Exception as exc:
            record = OrderRecord(
                trade_id=trade_id,
                symbol=symbol,
                side=close_side_str,
                order_type="market",
                qty=qty,
                limit_price=None,
                stop_loss=0.0,
                take_profit=None,
                submitted_at=datetime.utcnow(),
                filled_at=None,
                filled_qty=0.0,
                filled_avg_price=0.0,
                status=OrderStatus.FAILED,
                alpaca_order_id=None,
                regime_at_entry="",
                confidence_at_entry=0.0,
                risk_decision_id="",
                error=str(exc),
            )
            self._order_log[trade_id] = record
            if self._logger:
                self._logger.log_error(
                    f"close_position failed for {symbol} (reason={reason}): {exc}"
                )
            return FillResult(
                trade_id=trade_id,
                order_record=record,
                success=False,
                message=str(exc),
            )

        alpaca_id = str(order.id)
        record = OrderRecord(
            trade_id=trade_id,
            symbol=symbol,
            side=close_side_str,
            order_type="market",
            qty=qty,
            limit_price=None,
            stop_loss=0.0,
            take_profit=None,
            submitted_at=datetime.utcnow(),
            filled_at=None,
            filled_qty=0.0,
            filled_avg_price=0.0,
            status=OrderStatus.SUBMITTED,
            alpaca_order_id=alpaca_id,
            regime_at_entry="",
            confidence_at_entry=0.0,
            risk_decision_id="",
        )
        self._order_log[trade_id] = record

        if self._logger:
            self._logger.log_trade(
                f"close_position: {symbol} qty={qty} side={close_side_str} reason={reason}"
            )

        final_status = self._poll_for_fill(alpaca_id, timeout_seconds=60)

        if final_status == OrderStatus.FILLED:
            return self._finalize_fill(record, alpaca_id, success=True,
                                       message=f"position closed ({reason})")

        record.status = final_status
        return FillResult(
            trade_id=trade_id,
            order_record=record,
            success=False,
            message=f"close_position: fill not confirmed within 60s (reason={reason})",
        )

    def close_all_positions(self, reason: str = "circuit_breaker") -> list:
        """
        Close all open positions via liquidate_all(), then verify.

        Args:
            reason: Human-readable reason (logged at WARNING level).

        Returns:
            List of FillResult objects — one per closure order.
        """
        self._refuse_if_dry_run("close_all_positions", f"(reason={reason})")

        log = logging.getLogger(__name__)
        log.warning("close_all_positions triggered: reason=%s", reason)

        if self._logger:
            self._logger.log_trade(
                f"close_all_positions: reason={reason}"
            )

        raw_orders = self._client.liquidate_all()

        # Build preliminary FillResult list from the broker response
        results: list[FillResult] = []
        for raw in raw_orders:
            symbol = raw.get("symbol", "unknown")
            alpaca_id = raw.get("id", "")
            status_str = str(raw.get("status", "")).lower()
            trade_id = self._generate_trade_id()

            filled = status_str in _FILLED_STATUSES
            record = OrderRecord(
                trade_id=trade_id,
                symbol=symbol,
                side=str(raw.get("side", "sell")),
                order_type="market",
                qty=float(raw.get("qty") or 0),
                limit_price=None,
                stop_loss=0.0,
                take_profit=None,
                submitted_at=datetime.utcnow(),
                filled_at=datetime.utcnow() if filled else None,
                filled_qty=float(raw.get("filled_qty") or 0),
                filled_avg_price=float(raw.get("filled_avg_price") or 0),
                status=OrderStatus.FILLED if filled else OrderStatus.SUBMITTED,
                alpaca_order_id=alpaca_id,
                regime_at_entry="",
                confidence_at_entry=0.0,
                risk_decision_id="",
            )
            self._order_log[trade_id] = record
            results.append(FillResult(
                trade_id=trade_id,
                order_record=record,
                success=filled,
                message=f"liquidate_all ({reason}): status={status_str}",
            ))

        # Verify positions are actually gone — poll for up to 60 s
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            try:
                remaining = self._client.get_positions()
                if not remaining:
                    break
            except Exception:
                pass
            time.sleep(5)
        else:
            log.warning(
                "close_all_positions: positions may not be fully cleared after 60s"
            )

        return results

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    def _poll_for_fill(self, alpaca_order_id: str, timeout_seconds: int) -> OrderStatus:
        """
        Poll Alpaca every 5 seconds until the order is filled, cancelled, or
        the timeout expires.

        Args:
            alpaca_order_id: Alpaca UUID string.
            timeout_seconds: Maximum seconds to wait.

        Returns:
            OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.EXPIRED,
            or OrderStatus.PENDING on timeout.
        """
        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline:
            try:
                order = self._client._trading.get_order_by_id(alpaca_order_id)
                status_str = _alpaca_status_str(order)

                if status_str in _FILLED_STATUSES:
                    return OrderStatus.FILLED

                if status_str in _CANCELLED_STATUSES:
                    return OrderStatus.CANCELLED

                # partially_filled — keep waiting
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "_poll_for_fill: error fetching order %s: %s",
                    alpaca_order_id, exc,
                )

            time.sleep(5)

        # Timed out
        return OrderStatus.PENDING

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_limit_price(self, current_price: float, side: str) -> float:
        """
        Compute a limit price with a small offset so the order is likely to fill
        immediately while still providing some price protection.

        BUY:  limit = current_price * (1 + offset_pct)   (pay slightly above)
        SELL: limit = current_price * (1 - offset_pct)   (accept slightly below)

        Returns:
            Rounded to 2 decimal places.
        """
        if side.lower() == "buy":
            return round(current_price * (1.0 + self._offset_pct), 2)
        return round(current_price * (1.0 - self._offset_pct), 2)

    @staticmethod
    def _generate_trade_id() -> str:
        """Generate a unique trade identifier."""
        return str(uuid.uuid4())

    def _resolve_shares(self, signal, risk_decision) -> float:
        """
        Determine share count from risk_decision.adjusted_size if available,
        otherwise fall back to proposed_weight × (a reasonable notional guess).

        NOTE: When adjusted_size is None the caller should ideally provide a
        portfolio_value; here we use proposed_weight directly as a fractional
        quantity which will be overridden by the notional path in practice.
        """
        if risk_decision.adjusted_size is not None and risk_decision.adjusted_size > 0:
            return float(risk_decision.adjusted_size)
        # Fallback: use proposed_weight as a unit share count (caller should
        # always set adjusted_size, but this prevents a crash)
        return max(1.0, float(signal.proposed_weight))

    def _finalize_fill(
        self,
        record: OrderRecord,
        alpaca_id: str,
        success: bool,
        message: str,
    ) -> FillResult:
        """
        Fetch the final fill details from the broker and update the record.
        """
        try:
            order = self._client._trading.get_order_by_id(alpaca_id)
            record.filled_qty = float(order.filled_qty or 0)
            record.filled_avg_price = float(order.filled_avg_price or 0)
            record.filled_at = datetime.utcnow()
        except Exception:
            pass  # Use whatever we have; the fill status is already confirmed

        record.status = OrderStatus.FILLED if success else record.status

        if self._logger:
            try:
                self._logger.log_trade(
                    record.trade_id,
                    record.symbol,
                    record.side,
                    record.filled_qty,
                    record.filled_avg_price,
                    getattr(record, "order_type", "market"),
                    getattr(record, "stop_loss", None),
                    getattr(record, "take_profit", None),
                    getattr(record, "regime", ""),
                    getattr(record, "confidence", 0.0),
                    record.trade_id,
                )
            except Exception:
                pass

        return FillResult(
            trade_id=record.trade_id,
            order_record=record,
            success=success,
            message=message,
        )

    def _submit_market_retry(
        self,
        signal,
        original_record: OrderRecord,
        shares: float,
        alpaca_side: alpaca_OrderSide,
        trade_id: str,
    ) -> FillResult:
        """
        Retry a failed limit order as a market order.

        Reuses the same trade_id so the caller sees a single logical trade.
        """
        self._refuse_if_dry_run("_submit_market_retry", signal.symbol)

        # Freshness backstop (R2-A3), re-evaluated AT RETRY TIME. This is the
        # load-bearing case: submit_order polled for up to
        # order_timeout_seconds before delegating here, so a decision that
        # was fresh at first submission can have aged out. Relying on the
        # original check would leave exactly the delayed-signal hole this
        # step exists to close. BUY side only.
        if alpaca_side == alpaca_OrderSide.BUY:
            self._refuse_if_stale_for_new_exposure(
                "_submit_market_retry", signal.symbol,
                getattr(signal, "market_data_asof", None),
                getattr(signal, "regime_asof", None),
            )

        order_req = MarketOrderRequest(
            symbol=signal.symbol,
            qty=shares,
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
        )

        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
        except Exception as exc:
            original_record.status = OrderStatus.FAILED
            original_record.error = f"market retry failed: {exc}"
            self._order_log[trade_id] = original_record
            if self._logger:
                self._logger.log_error(
                    f"market retry failed for {signal.symbol}: {exc}"
                )
            return FillResult(
                trade_id=trade_id,
                order_record=original_record,
                success=False,
                message=str(exc),
            )

        market_alpaca_id = str(order.id)
        original_record.alpaca_order_id = market_alpaca_id
        original_record.order_type = "market"
        original_record.limit_price = None
        original_record.status = OrderStatus.SUBMITTED
        self._order_log[trade_id] = original_record

        final_status = self._poll_for_fill(market_alpaca_id, self._timeout)

        if final_status == OrderStatus.FILLED:
            return self._finalize_fill(
                original_record, market_alpaca_id, success=True,
                message="filled via market retry",
            )

        original_record.status = final_status
        return FillResult(
            trade_id=trade_id,
            order_record=original_record,
            success=False,
            message="market retry not filled within timeout",
        )

    def _find_active_record(self, symbol: str) -> Optional[OrderRecord]:
        """
        Return the most recent SUBMITTED or FILLED order record for *symbol*.
        """
        active_statuses = {OrderStatus.SUBMITTED, OrderStatus.FILLED,
                           OrderStatus.PARTIALLY_FILLED}
        candidates = [
            r for r in self._order_log.values()
            if r.symbol == symbol and r.status in active_statuses
        ]
        if not candidates:
            return None
        # Most recently submitted
        return max(candidates, key=lambda r: r.submitted_at)

    # ------------------------------------------------------------------
    # Order log accessors
    # ------------------------------------------------------------------

    def get_order_log(self) -> list:
        """Return all OrderRecord instances."""
        return list(self._order_log.values())

    def get_order_by_trade_id(self, trade_id: str) -> Optional[OrderRecord]:
        """Return the OrderRecord for *trade_id*, or None."""
        return self._order_log.get(trade_id)

    def get_fills_today(self) -> list:
        """Return all OrderRecord instances filled today (UTC date)."""
        today = date.today()
        return [
            r for r in self._order_log.values()
            if r.filled_at is not None and r.filled_at.date() == today
        ]

    # ------------------------------------------------------------------
    # Backward-compat methods (used by older callers / main.py)
    # ------------------------------------------------------------------

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: OrderSide,
        stop_loss: float = 0.0,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> OrderResult:
        """
        Submit a market order (backward-compat interface).

        Args:
            symbol:    Ticker to trade.
            qty:       Number of shares (fractional allowed).
            side:      OrderSide.BUY or OrderSide.SELL.
            stop_loss: Stop-loss price (informational; not sent as bracket).

        Returns:
            OrderResult with fill details or error.
        """
        self._refuse_if_dry_run("submit_market_order", f"{symbol} qty={qty}")

        # Freshness backstop (R2-A3). `side` is explicit here, so gate BUY
        # only: a SELL market order is exposure-reducing.
        if side == OrderSide.BUY:
            self._refuse_if_stale_for_new_exposure(
                "submit_market_order", symbol, market_data_asof, regime_asof,
            )

        alpaca_side = (
            alpaca_OrderSide.BUY if side == OrderSide.BUY else alpaca_OrderSide.SELL
        )
        order_req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
        )
        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
            return OrderResult(
                order_id=str(order.id),
                symbol=symbol,
                side=side,
                qty=float(order.qty or qty),
                filled_qty=float(order.filled_qty or 0),
                filled_avg_price=float(order.filled_avg_price or 0),
                status=str(order.status),
            )
        except Exception as exc:
            return OrderResult(
                order_id="",
                symbol=symbol,
                side=side,
                qty=qty,
                filled_qty=0,
                filled_avg_price=0,
                status="failed",
                error=str(exc),
            )

    def submit_limit_order(
        self,
        symbol: str,
        qty: float,
        side: OrderSide,
        limit_price: float,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> OrderResult:
        """
        Submit a limit order (backward-compat interface).

        Args:
            symbol:      Ticker to trade.
            qty:         Number of shares.
            side:        OrderSide.BUY or OrderSide.SELL.
            limit_price: Limit price in USD.

        Returns:
            OrderResult with submission status.
        """
        self._refuse_if_dry_run("submit_limit_order", f"{symbol} qty={qty}")

        # Freshness backstop (R2-A3), BUY side only.
        if side == OrderSide.BUY:
            self._refuse_if_stale_for_new_exposure(
                "submit_limit_order", symbol, market_data_asof, regime_asof,
            )

        alpaca_side = (
            alpaca_OrderSide.BUY if side == OrderSide.BUY else alpaca_OrderSide.SELL
        )
        order_req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=alpaca_side,
            time_in_force=TimeInForce.DAY,
            limit_price=limit_price,
        )
        try:
            order = self._client._with_retry(
                self._client._trading.submit_order,
                order_data=order_req,
            )
            return OrderResult(
                order_id=str(order.id),
                symbol=symbol,
                side=side,
                qty=float(order.qty or qty),
                filled_qty=float(order.filled_qty or 0),
                filled_avg_price=float(order.filled_avg_price or 0),
                status=str(order.status),
            )
        except Exception as exc:
            return OrderResult(
                order_id="",
                symbol=symbol,
                side=side,
                qty=qty,
                filled_qty=0,
                filled_avg_price=0,
                status="failed",
                error=str(exc),
            )

    def cancel_order_by_id(self, order_id: str) -> bool:
        """
        Cancel a specific open order by Alpaca order ID (backward-compat).

        Args:
            order_id: Alpaca order UUID.

        Returns:
            True if successfully cancelled, False otherwise.
        """
        self._refuse_if_dry_run("cancel_order_by_id", f"order_id={order_id}")

        try:
            self._client._trading.cancel_order_by_id(order_id)
            # Also mark any matching record in the log
            for record in self._order_log.values():
                if record.alpaca_order_id == order_id:
                    record.status = OrderStatus.CANCELLED
            return True
        except Exception:
            return False

    def cancel_all(self) -> int:
        """
        Cancel all open orders (backward-compat alias for cancel_all_orders).

        Returns:
            Number of orders cancelled.
        """
        return self.cancel_all_orders()

    def get_order_status(self, order_id: str) -> OrderResult:
        """
        Fetch current status of an order by Alpaca order ID (backward-compat).

        Args:
            order_id: Alpaca order UUID.

        Returns:
            OrderResult reflecting current fill state.
        """
        try:
            order = self._client._trading.get_order_by_id(order_id)
            side_str = _alpaca_status_str(order)
            side_enum = OrderSide.BUY if "buy" in str(order.side).lower() else OrderSide.SELL
            return OrderResult(
                order_id=order_id,
                symbol=str(order.symbol),
                side=side_enum,
                qty=float(order.qty or 0),
                filled_qty=float(order.filled_qty or 0),
                filled_avg_price=float(order.filled_avg_price or 0),
                status=_alpaca_status_str(order),
            )
        except Exception as exc:
            return OrderResult(
                order_id=order_id,
                symbol="",
                side=OrderSide.BUY,
                qty=0,
                filled_qty=0,
                filled_avg_price=0,
                status="error",
                error=str(exc),
            )

    def wait_for_fill(self, order_id: str, timeout_seconds: int = 60) -> OrderResult:
        """
        Poll order status until filled or timeout expires (backward-compat).

        Args:
            order_id:        Alpaca order UUID.
            timeout_seconds: Max seconds to wait before returning partial/unfilled.

        Returns:
            Final OrderResult after fill or timeout.
        """
        self._poll_for_fill(order_id, timeout_seconds)
        return self.get_order_status(order_id)

    def execute_rebalance(
        self,
        current_weights: dict,
        target_weights: dict,
        portfolio_value: float,
        *,
        market_data_asof=None,
        regime_asof=None,
    ) -> list:
        """
        Submit sell orders first (to free buying power), then buys.
        Uses market orders with notional values for rebalance simplicity.

        Args:
            current_weights: Current portfolio weights {symbol: weight}.
            target_weights:  Desired portfolio weights {symbol: weight}.
            portfolio_value: Total portfolio value used to convert weights to dollars.

        Returns:
            List of OrderResult for every order submitted.
        """
        self._refuse_if_dry_run("execute_rebalance", f"{len(target_weights)} target weights")

        # Freshness backstop (R2-A3), applied per LEG rather than to the whole
        # call. A rebalance both buys and sells: refusing it wholesale on
        # stale data would block the exposure-REDUCING sells too, and a
        # data problem must never trap the bot in a position. So stale
        # provenance drops the buy legs and keeps the sell legs.
        buys_allowed = True
        try:
            self._refuse_if_stale_for_new_exposure(
                "execute_rebalance", "<rebalance>", market_data_asof, regime_asof,
            )
        except (StaleMarketDataError, StaleRegimeError):
            buys_allowed = False

        results: list[OrderResult] = []
        equity = portfolio_value

        sells: list[tuple[str, float]] = []
        buys: list[tuple[str, float]] = []

        for sym, target_w in target_weights.items():
            current_w = current_weights.get(sym, 0.0)
            delta_w = target_w - current_w
            if abs(delta_w) < 0.005:
                continue
            if delta_w < 0:
                sells.append((sym, delta_w))
            else:
                buys.append((sym, delta_w))

        if not buys_allowed and buys:
            logger.critical(
                "[STALE PROVENANCE] execute_rebalance: dropping %d buy leg(s) "
                "on stale provenance; %d exposure-reducing sell leg(s) "
                "proceed. Symbols dropped: %s",
                len(buys), len(sells), sorted(sym for sym, _ in buys),
            )
            buys = []

        for sym, delta_w in sells + buys:
            side = OrderSide.SELL if delta_w < 0 else OrderSide.BUY
            dollar_val = abs(delta_w) * equity
            alpaca_side = (
                alpaca_OrderSide.SELL if side == OrderSide.SELL else alpaca_OrderSide.BUY
            )
            try:
                order_req = MarketOrderRequest(
                    symbol=sym,
                    notional=round(dollar_val, 2),
                    side=alpaca_side,
                    time_in_force=TimeInForce.DAY,
                )
                order = self._client._with_retry(
                    self._client._trading.submit_order,
                    order_data=order_req,
                )
                results.append(OrderResult(
                    order_id=str(order.id),
                    symbol=sym,
                    side=side,
                    qty=float(order.qty or 0),
                    filled_qty=float(order.filled_qty or 0),
                    filled_avg_price=float(order.filled_avg_price or 0),
                    status=str(order.status),
                ))
            except Exception as exc:
                results.append(OrderResult(
                    order_id="",
                    symbol=sym,
                    side=side,
                    qty=0,
                    filled_qty=0,
                    filled_avg_price=0,
                    status="failed",
                    error=str(exc),
                ))

        return results
