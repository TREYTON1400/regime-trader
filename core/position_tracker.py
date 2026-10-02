"""
position_tracker.py
Single source of truth for portfolio state in regime-trader.

Combines:
  1. REST polling (via AlpacaClient) for periodic sync
  2. WebSocket fills stream for real-time updates
  3. Integration with CircuitBreaker for drawdown monitoring
"""

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from core.symbol_policy import (
    SymbolPolicyError,
    canonical_symbol_map,
    canonicalize_symbol,
)

import pandas as pd


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Position:
    """Phase-1 / core/__init__.py compatibility dataclass."""
    symbol: str
    qty: float
    avg_cost: float
    current_price: float
    market_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    weight: float


@dataclass
class TrackedPosition:
    """Full position record with regime context and risk levels."""
    symbol: str
    side: str
    qty: float
    entry_price: float
    entry_time: datetime
    current_price: float
    stop_loss: float
    take_profit: Optional[float]
    unrealized_pnl: float
    unrealized_pnl_pct: float
    holding_period_hours: float
    regime_at_entry: str
    current_regime: str
    regime_changed: bool
    trade_id: str
    weight: float

    #: The broker's HELD-ASSET identifier for this position (R2-B7).
    #:
    #: `symbol` above is the CANONICAL tradable representation -- the one
    #: strategies, config, market data, order submission and every policy
    #: module use ("BTC/USD"). Alpaca addresses a POSITION by the held asset
    #: instead ("BTCUSD"), and that is deliberate venue semantics rather than
    #: malformed data: the positions list names what you OWN, an order names
    #: what you EXCHANGE. Neither string is valid at the other's boundary --
    #: `/v2/positions/BTC/USD` 404s because the slash adds a path segment,
    #: and the crypto bars endpoint rejects "BTCUSD" outright.
    #:
    #: So this field is not a duplicate of `symbol`; it is the identifier the
    #: Alpaca positions resource requires. Equities and unmapped symbols
    #: carry the same value in both fields.
    #:
    #: Defaulted so the pre-B7 construction sites remain valid unchanged.
    broker_symbol: str = ""


@dataclass
class PortfolioSnapshot:
    """Point-in-time view of the whole portfolio."""
    equity: float
    cash: float
    buying_power: float
    positions: dict  # dict[str, TrackedPosition]
    daily_pnl: float
    daily_pnl_pct: float
    weekly_pnl: float
    weekly_pnl_pct: float
    weekly_start_equity: float
    peak_equity: float
    current_drawdown: float
    total_exposure: float
    total_unrealized_pnl: float
    snapshot_time: datetime


# ---------------------------------------------------------------------------
# PositionTracker
# ---------------------------------------------------------------------------

class PositionTracker:
    """
    Maintains real-time position state synced with Alpaca.

    Thread-safe: all mutation of internal state is protected by self._lock.
    Starts a background WebSocket thread for real-time trade updates.
    Falls back gracefully to REST-only mode if credentials are unavailable.
    """

    def __init__(
        self,
        client,
        risk_nudge: "Optional[Callable[[], None]]" = None,
        config: Optional[dict] = None,
        logger=None,
        canonicalize: "Optional[Callable[[str], str]]" = None,
    ) -> None:
        """
        Args:
            client:          AlpacaClient instance.
            risk_nudge:      Optional zero-argument callable invoked once per
                             fill to request a prompt risk evaluation. Its
                             ONLY power is "please evaluate soon": the
                             tracker no longer evaluates the circuit breaker
                             itself (circuit-breaker L1) -- the risk-off
                             worker is the sole evaluator, reading exact
                             account equity rather than this tracker's
                             startup-only `_equity`.
            config:          Full app config dict; reads from config['broker'].
            logger:          Optional logger; falls back to stdlib if None.
            canonicalize:    Optional symbol canonicalizer (R2-B7). Defaults
                             to one derived from
                             config['broker']['crypto_symbols'] via
                             core.symbol_policy -- injected rather than
                             imported globally so a test can supply a plain
                             function with no config.
        """
        self._client = client
        self._risk_nudge = risk_nudge
        self._logger = logger if logger is not None else logging.getLogger(__name__)

        # Pull reconnect params from config['broker'] or top-level config
        _cfg: dict = config if config is not None else {}
        bc: dict = _cfg.get("broker", _cfg)
        self._reconnect_attempts: int = int(bc.get("reconnect_max_attempts", 10))
        self._base_delay: float = float(bc.get("reconnect_base_delay_seconds", 1.0))

        # --- Canonical position identity (R2-B7) --------------------------
        #
        # ONE authority: core/symbol_policy.py, the same module R2-B6 already
        # uses for correlation. This is a second CONSUMER of an immutable
        # mapping derived from the same configured universe, not a second
        # normalization algorithm.
        #
        # A construction failure (an ambiguous configured set) logs CRITICAL
        # and falls back to the IDENTITY mapping. It must never refuse to
        # track positions: position visibility is risk-reducing information,
        # and losing all of it because one config entry is ambiguous would be
        # strictly worse than mis-keying one crypto holding. Equities are
        # unaffected either way, since they have no distinct broker form.
        self._symbol_map = canonical_symbol_map(None)
        self._symbol_map_error: Optional[str] = None
        if canonicalize is not None:
            self._canonicalize: Callable[[str], str] = canonicalize
        else:
            try:
                self._symbol_map = canonical_symbol_map(bc.get("crypto_symbols"))
            except (SymbolPolicyError, ValueError, TypeError) as exc:
                self._symbol_map = canonical_symbol_map(None)
                self._symbol_map_error = str(exc)
                self._logger.critical(
                    "PositionTracker: canonical symbol map unavailable (%s); "
                    "falling back to broker-form position keys. Crypto "
                    "positions will not be matched to their configured pair, "
                    "so rebalance weights, trailing stops and correlation "
                    "may mis-read them. Positions remain fully visible.",
                    exc,
                )
            self._canonicalize = (
                lambda s: canonicalize_symbol(s, self._symbol_map))

        # The configured tradable universe, for detecting a broker position
        # this bot cannot manage. Membership is checked, never guessed.
        self._known_symbols: set = set()
        for s in (bc.get("symbols") or []):
            if isinstance(s, str) and s.strip():
                self._known_symbols.add(s.strip())
        self._known_symbols |= set(self._symbol_map.keys())
        self._known_symbols |= set(self._symbol_map.values())

        #: Unmapped broker symbols already warned about, so an unmanaged
        #: holding is reported once rather than on every sync.
        self._unmanaged_warned: set = set()

        # Thread-safe state
        self._lock = threading.Lock()
        self._positions: dict[str, TrackedPosition] = {}
        self._equity: float = 0.0
        self._cash: float = 0.0
        self._buying_power: float = 0.0
        self._peak_equity: float = 0.0
        self._daily_start_equity: float = 0.0
        self._weekly_start_equity: float = 0.0
        self._current_regime: str = ""

        # WebSocket / fill callbacks
        self._fill_callbacks: list[Callable] = []
        self._ws_stream = None
        self._ws_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Startup / shutdown
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Perform initial REST sync then launch the WebSocket listener thread.
        Safe to call multiple times (subsequent calls are no-ops if already running).
        """
        self.sync()

        # Only start the WebSocket stream if credentials are present
        api_key = getattr(self._client, "_api_key", "")
        secret_key = getattr(self._client, "_secret_key", "")
        if not api_key or not secret_key:
            self._logger.warning(
                "PositionTracker: no API credentials — running in REST-only mode"
            )
            return

        if self._ws_thread is not None and self._ws_thread.is_alive():
            return

        self._stop_event.clear()
        self._ws_thread = threading.Thread(
            target=self._run_ws_with_reconnect,
            name="position-tracker-ws",
            daemon=True,
        )
        self._ws_thread.start()
        self._logger.info("PositionTracker WebSocket thread started.")

    def stop(self) -> None:
        """Signal the WebSocket thread to stop and log a final snapshot."""
        self._stop_event.set()
        if self._ws_stream is not None:
            try:
                self._ws_stream.stop()
            except Exception as exc:
                self._logger.warning("Error stopping WebSocket stream: %s", exc)

        snap = self.snapshot()
        self._logger.info(
            "PositionTracker stopped. Final snapshot: equity=%.2f, positions=%d, "
            "daily_pnl=%.2f",
            snap["portfolio_value"],
            len(snap["positions"]),
            snap["daily_pnl"],
        )

    # ------------------------------------------------------------------
    # REST sync
    # ------------------------------------------------------------------

    def _canonical_broker_view(self, broker_positions) -> dict:
        """
        A CANONICAL view of the broker's positions (R2-B7).

        Returns `{canonical_symbol: BrokerPosition}`.

        CANONICALIZE ONCE, UP FRONT. Everything downstream -- the write key,
        the broker-symbol set, the stale-removal arithmetic, mismatch
        detection and `TrackedPosition.symbol` -- must speak ONE identity.
        Canonicalizing only the write key would be actively destructive:
        `sync()` deletes any tracked key absent from the broker set, so a
        canonical key written from a "BTCUSD" position would be removed in
        the SAME call, and `reconcile()`'s set arithmetic has the identical
        shape. That failure is invisible to a single-position test and only
        appears on a SECOND consecutive sync.

        UNMANAGED POSITIONS ARE RETAINED, NEVER GUESSED OR DROPPED. If the
        broker reports a symbol that is neither a configured crypto pair (in
        either representation) nor a configured equity, it is kept under its
        own symbol and warned about ONCE. It must stay visible through
        `get_all_positions`, `get_weights` and `PortfolioState`, and keep
        contributing to the position count, total exposure and gross
        leverage -- the bot cannot trade what it cannot name, but an
        unexpected holding is precisely what an operator must see. Inventing
        a pair for it would be worse than either: it would name a DIFFERENT
        instrument.

        A duplicate canonical key cannot arise from a well-formed configured
        set, because `canonical_symbol_map` refuses an ambiguous one at
        construction. If one somehow does, the later position wins and a
        warning is emitted rather than silently merging two holdings.
        """
        view: dict = {}
        for bp in broker_positions:
            raw = getattr(bp, "symbol", None)
            if not isinstance(raw, str) or not raw:
                self._logger.warning(
                    "PositionTracker: broker position with unusable symbol "
                    "%r skipped", raw,
                )
                continue

            canonical = self._canonicalize(raw)

            if canonical not in self._known_symbols and raw not in self._known_symbols:
                if raw not in self._unmanaged_warned:
                    self._unmanaged_warned.add(raw)
                    self._logger.warning(
                        "PositionTracker: UNMAPPED broker position %r is not "
                        "in the configured tradable universe (neither "
                        "broker.symbols nor broker.crypto_symbols). It is "
                        "retained and counts toward exposure, but the bot "
                        "will not manage it. No tradable pair was guessed "
                        "for it.", raw,
                    )

            if canonical in view:
                self._logger.warning(
                    "PositionTracker: two broker positions (%r and %r) map "
                    "to the canonical symbol %r; keeping the later one",
                    getattr(view[canonical], "symbol", None), raw, canonical,
                )
            view[canonical] = bp

        return view

    def sync(self) -> None:
        """
        Pull latest account and position data from Alpaca and update cache.
        Main entry point for periodic refresh; also called by start().
        """
        try:
            self._client._rate_limit()
            acct = self._client.get_account()
        except Exception as exc:
            self._logger.error("PositionTracker.sync: account fetch failed: %s", exc)
            return

        with self._lock:
            self._equity = acct.equity
            self._cash = acct.cash
            self._buying_power = acct.buying_power

            # Initialise high-water marks on first sync or if equity improved
            if self._peak_equity == 0.0 or self._equity > self._peak_equity:
                self._peak_equity = self._equity
                self._daily_start_equity = self._equity
                self._weekly_start_equity = self._equity

        try:
            broker_positions = self._client.get_positions()
        except Exception as exc:
            self._logger.error(
                "PositionTracker.sync: position fetch failed: %s", exc
            )
            return

        # R2-B7: one canonical identity for the whole reconciliation. The
        # set below and the write key below MUST come from the same view, or
        # a canonical key would be created and then deleted as stale.
        broker_view = self._canonical_broker_view(broker_positions)

        with self._lock:
            broker_symbols = set(broker_view.keys())

            # Update or create tracked positions
            for canonical, bp in broker_view.items():
                existing = self._positions.get(canonical)
                self._positions[canonical] = self._broker_pos_to_tracked(
                    bp, existing, canonical_symbol=canonical)

            # Remove positions no longer held at the broker
            stale = [sym for sym in list(self._positions.keys())
                     if sym not in broker_symbols]
            for sym in stale:
                self._logger.debug(
                    "PositionTracker.sync: removing closed position %s", sym
                )
                del self._positions[sym]

        self._logger.debug(
            "PositionTracker.sync complete: equity=%.2f positions=%d",
            self._equity, len(self._positions),
        )

    def reconcile(self) -> dict:
        """
        Compare internal position state against the broker and fix discrepancies.

        Returns:
            Dict with keys: matched, missing_internal, missing_alpaca, qty_mismatches.
        """
        try:
            broker_positions = self._client.get_positions()
        except Exception as exc:
            self._logger.error("PositionTracker.reconcile: fetch failed: %s", exc)
            return {
                "matched": [],
                "missing_internal": [],
                "missing_alpaca": [],
                "qty_mismatches": [],
            }

        # R2-B7: canonical identity, exactly as in sync(), so the set
        # arithmetic below compares like with like.
        broker_map = self._canonical_broker_view(broker_positions)

        with self._lock:
            internal_symbols = set(self._positions.keys())
            broker_symbols = set(broker_map.keys())

            matched = list(internal_symbols & broker_symbols)
            missing_internal = list(broker_symbols - internal_symbols)  # broker has it, we don't
            missing_alpaca = list(internal_symbols - broker_symbols)    # we have it, broker doesn't

            qty_mismatches = []
            for sym in matched:
                internal_qty = self._positions[sym].qty
                broker_qty = broker_map[sym].qty
                if abs(internal_qty - broker_qty) > 1e-6:
                    qty_mismatches.append({
                        "symbol": sym,
                        "internal_qty": internal_qty,
                        "broker_qty": broker_qty,
                    })
                    self._logger.warning(
                        "PositionTracker.reconcile: qty mismatch %s internal=%.4f broker=%.4f",
                        sym, internal_qty, broker_qty,
                    )

            # Add positions missing from internal tracker
            for sym in missing_internal:
                bp = broker_map[sym]
                self._positions[sym] = self._broker_pos_to_tracked(
                    bp, existing=None, canonical_symbol=sym)
                self._logger.warning(
                    "PositionTracker.reconcile: added missing internal position %s", sym
                )

            # Remove positions that no longer exist at broker
            for sym in missing_alpaca:
                self._logger.warning(
                    "PositionTracker.reconcile: removing stale position %s", sym
                )
                del self._positions[sym]

        return {
            "matched": matched,
            "missing_internal": missing_internal,
            "missing_alpaca": missing_alpaca,
            "qty_mismatches": qty_mismatches,
        }

    # ------------------------------------------------------------------
    # WebSocket reconnect loop
    # ------------------------------------------------------------------

    def _run_ws_with_reconnect(self) -> None:
        """
        Background thread target.  Starts the TradingStream and reconnects
        with exponential backoff on failure.  Stops when _stop_event is set.
        """
        try:
            from alpaca.trading.stream import TradingStream
        except ImportError:
            self._logger.error(
                "PositionTracker: alpaca TradingStream not available — "
                "running REST-only"
            )
            return

        attempt = 0
        while not self._stop_event.is_set():
            try:
                paper = getattr(self._client, "_paper", True)
                stream = TradingStream(
                    api_key=self._client._api_key,
                    secret_key=self._client._secret_key,
                    paper=paper,
                )
                stream.subscribe_trade_updates(self._on_trade_update)

                with self._lock:
                    self._ws_stream = stream

                self._logger.info("PositionTracker: WebSocket stream connected.")
                attempt = 0  # reset backoff on successful connect
                stream.run()  # blocks until stream stops

            except Exception as exc:
                if self._stop_event.is_set():
                    break
                attempt += 1
                delay = self._base_delay * (2 ** min(attempt - 1, 9))
                self._logger.warning(
                    "PositionTracker: WebSocket error (attempt %d/%d): %s — "
                    "retrying in %.1fs",
                    attempt, self._reconnect_attempts, exc, delay,
                )
                if attempt >= self._reconnect_attempts:
                    self._logger.critical(
                        "PositionTracker: max reconnect attempts (%d) reached. "
                        "Giving up WebSocket; REST-only mode.",
                        self._reconnect_attempts,
                    )
                    break
                self._stop_event.wait(timeout=delay)

        self._logger.info("PositionTracker: WebSocket thread exiting.")

    # ------------------------------------------------------------------
    # WebSocket event handlers
    # ------------------------------------------------------------------

    async def _on_trade_update(self, data) -> None:
        """
        Handle a TradeUpdate from the Alpaca stream.

        Responds to "fill" and "partial_fill" events; logs all others.
        """
        event = getattr(data, "event", "")

        if event not in ("fill", "partial_fill"):
            self._logger.debug(
                "PositionTracker._on_trade_update: event=%s (ignored)", event
            )
            return

        order = getattr(data, "order", None)
        if order is None:
            self._logger.warning(
                "PositionTracker._on_trade_update: fill event with no order object"
            )
            return

        symbol = getattr(order, "symbol", None)
        if not symbol:
            return

        fill_price = float(getattr(data, "price", 0.0) or 0.0)
        fill_qty = float(getattr(data, "position_qty", 0.0) or 0.0)

        self._logger.info(
            "PositionTracker: %s fill — symbol=%s price=%.4f position_qty=%.4f",
            event, symbol, fill_price, fill_qty,
        )

        with self._lock:
            if fill_qty == 0.0:
                # Position fully closed
                if symbol in self._positions:
                    del self._positions[symbol]
                    self._logger.info(
                        "PositionTracker: position %s closed via fill", symbol
                    )
            else:
                existing = self._positions.get(symbol)
                side_raw = getattr(order, "side", None)
                if side_raw is None:
                    side = "long"
                elif hasattr(side_raw, "value"):
                    side = side_raw.value
                else:
                    side = str(side_raw)

                if existing is not None:
                    # Update in place — keep regime/stop/trade_id context
                    holding_hours = (
                        datetime.now() - existing.entry_time
                    ).total_seconds() / 3600.0
                    mv = fill_qty * fill_price
                    new_pos = TrackedPosition(
                        symbol=symbol,
                        side=existing.side,
                        qty=fill_qty,
                        entry_price=existing.entry_price,
                        entry_time=existing.entry_time,
                        current_price=fill_price,
                        stop_loss=existing.stop_loss,
                        take_profit=existing.take_profit,
                        unrealized_pnl=(fill_price - existing.entry_price) * fill_qty,
                        unrealized_pnl_pct=(
                            (fill_price - existing.entry_price) / max(existing.entry_price, 1e-10)
                        ),
                        holding_period_hours=holding_hours,
                        regime_at_entry=existing.regime_at_entry,
                        current_regime=self._current_regime,
                        regime_changed=(
                            self._current_regime != existing.regime_at_entry
                            and bool(existing.regime_at_entry)
                        ),
                        trade_id=existing.trade_id,
                        weight=mv / max(self._equity, 1e-10),
                    )
                else:
                    # New position from fill (missed the REST sync window)
                    now = datetime.now()
                    stop = fill_price * 0.95
                    trade_id = str(uuid.uuid4())
                    mv = fill_qty * fill_price
                    new_pos = TrackedPosition(
                        symbol=symbol,
                        side=side,
                        qty=fill_qty,
                        entry_price=fill_price,
                        entry_time=now,
                        current_price=fill_price,
                        stop_loss=stop,
                        take_profit=None,
                        unrealized_pnl=0.0,
                        unrealized_pnl_pct=0.0,
                        holding_period_hours=0.0,
                        regime_at_entry=self._current_regime,
                        current_regime=self._current_regime,
                        regime_changed=False,
                        trade_id=trade_id,
                        weight=mv / max(self._equity, 1e-10),
                    )
                self._positions[symbol] = new_pos

        # A fill may have moved equity: ask the risk-off worker to evaluate
        # promptly. ONE nudge per fill, outside the lock, never an
        # evaluation here -- the worker coalesces nudges and reads exact
        # account equity itself. A failing nudge must not break the stream.
        if self._risk_nudge is not None:
            try:
                self._risk_nudge()
            except Exception as exc:
                self._logger.warning(
                    "PositionTracker: risk nudge raised: %s", exc
                )

        # Fire fill callbacks
        for cb in list(self._fill_callbacks):
            try:
                cb(data)
            except Exception as exc:
                self._logger.warning(
                    "PositionTracker: fill callback raised: %s", exc
                )

    async def _on_bar_update(self, bar) -> None:
        """
        Handle a bar/quote update — update current_price and derived fields.
        Checks stop-loss breach for long positions.
        """
        symbol = getattr(bar, "symbol", None)
        if not symbol:
            return

        close = float(getattr(bar, "close", 0.0) or 0.0)
        if close <= 0:
            return

        with self._lock:
            pos = self._positions.get(symbol)
            if pos is None:
                return

            mv = pos.qty * close
            upnl = (close - pos.entry_price) * pos.qty
            upnl_pct = (close - pos.entry_price) / max(pos.entry_price, 1e-10)

            updated = TrackedPosition(
                symbol=pos.symbol,
                broker_symbol=pos.broker_symbol,
                side=pos.side,
                qty=pos.qty,
                entry_price=pos.entry_price,
                entry_time=pos.entry_time,
                current_price=close,
                stop_loss=pos.stop_loss,
                take_profit=pos.take_profit,
                unrealized_pnl=upnl,
                unrealized_pnl_pct=upnl_pct,
                holding_period_hours=(
                    datetime.now() - pos.entry_time
                ).total_seconds() / 3600.0,
                regime_at_entry=pos.regime_at_entry,
                current_regime=pos.current_regime,
                regime_changed=pos.regime_changed,
                trade_id=pos.trade_id,
                weight=mv / max(self._equity, 1e-10),
            )
            self._positions[symbol] = updated

            # Stop-loss breach check
            if pos.side in ("long", "buy") and close <= pos.stop_loss:
                self._logger.warning(
                    "STOP-LOSS BREACH: %s current_price=%.4f <= stop_loss=%.4f",
                    symbol, close, pos.stop_loss,
                )

    # ------------------------------------------------------------------
    # Position access — backward-compat API (used by main.py)
    # ------------------------------------------------------------------

    def get_position(self, symbol: str) -> Optional[TrackedPosition]:
        """Return the TrackedPosition for *symbol*, or None if not held."""
        with self._lock:
            return self._positions.get(symbol)

    def get_all_positions(self) -> list:
        """
        Return all open positions sorted by weight descending.
        Objects expose .symbol, .qty, .current_price (main.py compat).
        """
        with self._lock:
            return sorted(
                self._positions.values(),
                key=lambda p: p.weight,
                reverse=True,
            )

    def get_position_count(self) -> int:
        """Return the number of open positions."""
        with self._lock:
            return len(self._positions)

    def get_weights(self) -> dict:
        """Return {symbol: weight} mapping (main.py calls this)."""
        with self._lock:
            return {sym: pos.weight for sym, pos in self._positions.items()}

    def get_portfolio_value(self) -> float:
        """Return total portfolio equity in USD (main.py calls this)."""
        with self._lock:
            return self._equity

    # ------------------------------------------------------------------
    # Old API compat
    # ------------------------------------------------------------------

    def get_cash(self) -> float:
        """Return available cash balance."""
        with self._lock:
            return self._cash

    def get_daily_pnl(self) -> float:
        """Return today's P&L in USD (equity − daily start equity)."""
        with self._lock:
            return self._equity - self._daily_start_equity

    def get_total_pnl(self) -> float:
        """Return sum of unrealized P&L across all open positions."""
        with self._lock:
            return sum(p.unrealized_pnl for p in self._positions.values())

    def to_dataframe(self) -> pd.DataFrame:
        """Return all positions as a DataFrame (one row per position)."""
        with self._lock:
            if not self._positions:
                return pd.DataFrame(columns=[
                    "symbol", "side", "qty", "entry_price", "current_price",
                    "stop_loss", "take_profit", "unrealized_pnl",
                    "unrealized_pnl_pct", "holding_period_hours",
                    "regime_at_entry", "current_regime", "regime_changed",
                    "trade_id", "weight",
                ])
            rows = []
            for pos in self._positions.values():
                rows.append({
                    "symbol": pos.symbol,
                    "side": pos.side,
                    "qty": pos.qty,
                    "entry_price": pos.entry_price,
                    "current_price": pos.current_price,
                    "stop_loss": pos.stop_loss,
                    "take_profit": pos.take_profit,
                    "unrealized_pnl": pos.unrealized_pnl,
                    "unrealized_pnl_pct": pos.unrealized_pnl_pct,
                    "holding_period_hours": pos.holding_period_hours,
                    "regime_at_entry": pos.regime_at_entry,
                    "current_regime": pos.current_regime,
                    "regime_changed": pos.regime_changed,
                    "trade_id": pos.trade_id,
                    "weight": pos.weight,
                })
            return pd.DataFrame(rows)

    def snapshot(self) -> dict:
        """
        Return a full portfolio snapshot dict for the dashboard or logging.

        Keys: portfolio_value, cash, positions (list of dicts), daily_pnl,
              total_pnl, weights, timestamp.
        """
        with self._lock:
            positions_list = []
            for pos in self._positions.values():
                positions_list.append({
                    "symbol": pos.symbol,
                    "side": pos.side,
                    "qty": pos.qty,
                    "entry_price": pos.entry_price,
                    "current_price": pos.current_price,
                    "unrealized_pnl": pos.unrealized_pnl,
                    "unrealized_pnl_pct": pos.unrealized_pnl_pct,
                    "weight": pos.weight,
                    "stop_loss": pos.stop_loss,
                    "take_profit": pos.take_profit,
                    "regime_at_entry": pos.regime_at_entry,
                    "current_regime": pos.current_regime,
                    "regime_changed": pos.regime_changed,
                    "trade_id": pos.trade_id,
                    "holding_period_hours": pos.holding_period_hours,
                })
            daily_pnl = self._equity - self._daily_start_equity
            total_pnl = sum(p.unrealized_pnl for p in self._positions.values())
            weights = {sym: p.weight for sym, p in self._positions.items()}

        return {
            "portfolio_value": self._equity,
            "cash": self._cash,
            "positions": positions_list,
            "daily_pnl": daily_pnl,
            "total_pnl": total_pnl,
            "weights": weights,
            "timestamp": datetime.now().isoformat(),
        }

    # ------------------------------------------------------------------
    # New API
    # ------------------------------------------------------------------

    def get_snapshot(self) -> PortfolioSnapshot:
        """Build and return a full PortfolioSnapshot from current state."""
        with self._lock:
            positions_copy = dict(self._positions)
            equity = self._equity
            cash = self._cash
            buying_power = self._buying_power
            daily_start = self._daily_start_equity
            weekly_start = self._weekly_start_equity
            peak = self._peak_equity

        daily_pnl = equity - daily_start
        weekly_pnl = equity - weekly_start
        daily_pnl_pct = daily_pnl / max(daily_start, 1e-10)
        weekly_pnl_pct = weekly_pnl / max(weekly_start, 1e-10)
        current_drawdown = (equity - peak) / max(peak, 1e-10)
        total_exposure = sum(p.weight for p in positions_copy.values())
        total_unrealized_pnl = sum(p.unrealized_pnl for p in positions_copy.values())

        return PortfolioSnapshot(
            equity=equity,
            cash=cash,
            buying_power=buying_power,
            positions=positions_copy,
            daily_pnl=daily_pnl,
            daily_pnl_pct=daily_pnl_pct,
            weekly_pnl=weekly_pnl,
            weekly_pnl_pct=weekly_pnl_pct,
            weekly_start_equity=weekly_start,
            peak_equity=peak,
            current_drawdown=current_drawdown,
            total_exposure=total_exposure,
            total_unrealized_pnl=total_unrealized_pnl,
            snapshot_time=datetime.now(),
        )

    def get_portfolio_state(
        self,
        hmm_regime: str = "",
        hmm_confidence: float = 0.0,
        flicker_rate: float = 0.0,
    ):
        """
        Build a PortfolioState for use by RiskManager.validate_signal.

        hmm_regime, hmm_confidence, and flicker_rate are accepted for API
        consistency with callers; they are not used internally (the risk
        manager applies its own leverage logic from these values separately).

        Imports PortfolioState lazily to avoid circular imports.
        """
        # Acknowledge params to satisfy static analysis; callers may inspect them.
        _ = (hmm_regime, hmm_confidence, flicker_rate)

        from core.risk_manager import PortfolioState

        with self._lock:
            positions_mv = {
                sym: p.qty * p.current_price
                for sym, p in self._positions.items()
            }
            equity = self._equity
            buying_power = self._buying_power
            daily_start = self._daily_start_equity
            weekly_start = self._weekly_start_equity
            peak = self._peak_equity

        return PortfolioState(
            equity=equity,
            buying_power=buying_power,
            positions=positions_mv,
            sector_exposure={},          # no sector feed without additional data source
            trades_today=0,              # caller tracks trade count
            daily_start_equity=daily_start,
            weekly_start_equity=weekly_start,
            peak_equity=peak,
        )

    def get_peak_equity(self) -> float:
        """Return the all-time peak portfolio equity recorded so far."""
        with self._lock:
            return self._peak_equity

    def update_current_regime(self, regime_name: str) -> None:
        """
        Record the current HMM regime and propagate it to all open positions.
        Sets regime_changed=True on any position whose entry regime differs.
        """
        with self._lock:
            self._current_regime = regime_name
            for sym, pos in self._positions.items():
                changed = bool(pos.regime_at_entry) and (regime_name != pos.regime_at_entry)
                self._positions[sym] = TrackedPosition(
                    symbol=pos.symbol,
                    broker_symbol=pos.broker_symbol,
                    side=pos.side,
                    qty=pos.qty,
                    entry_price=pos.entry_price,
                    entry_time=pos.entry_time,
                    current_price=pos.current_price,
                    stop_loss=pos.stop_loss,
                    take_profit=pos.take_profit,
                    unrealized_pnl=pos.unrealized_pnl,
                    unrealized_pnl_pct=pos.unrealized_pnl_pct,
                    holding_period_hours=pos.holding_period_hours,
                    regime_at_entry=pos.regime_at_entry,
                    current_regime=regime_name,
                    regime_changed=changed,
                    trade_id=pos.trade_id,
                    weight=pos.weight,
                )

    def set_weekly_start_equity(self, value: float) -> None:
        """Override the weekly-start equity (called on session restore to preserve cross-restart P&L)."""
        with self._lock:
            if value > 0:
                self._weekly_start_equity = value

    def register_on_fill(self, callback: Callable) -> None:
        """Register a callable to be invoked on every fill event."""
        self._fill_callbacks.append(callback)

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    def _broker_pos_to_tracked(
        self,
        bp,
        existing: Optional[TrackedPosition] = None,
        *,
        canonical_symbol: Optional[str] = None,
    ) -> TrackedPosition:
        """
        Convert a BrokerPosition to a TrackedPosition, preserving context
        (entry_time, entry_price, stop_loss, regime, trade_id) from *existing*
        if available.

        `canonical_symbol` is the DOMAIN identity (R2-B7) and is supplied by
        `_canonical_broker_view` so the whole reconciliation agrees on one
        key. The broker's own representation is retained separately as
        `broker_symbol`, because the Alpaca positions resource requires it
        and the canonical pair is invalid in that URL path. Omitting the
        argument falls back to the broker form, which keeps any direct
        caller working unchanged.
        """
        now = datetime.now()
        entry_time = existing.entry_time if existing else now
        entry_price = existing.entry_price if existing else bp.avg_entry_price
        stop_loss = existing.stop_loss if existing else bp.avg_entry_price * 0.95
        regime = existing.regime_at_entry if existing else self._current_regime
        tp = existing.take_profit if existing else None
        trade_id = existing.trade_id if existing else str(uuid.uuid4())
        holding_hours = (now - entry_time).total_seconds() / 3600.0

        return TrackedPosition(
            symbol=(canonical_symbol if canonical_symbol is not None
                    else bp.symbol),
            broker_symbol=bp.symbol,
            side=bp.side,
            qty=bp.qty,
            entry_price=entry_price,
            entry_time=entry_time,
            current_price=bp.current_price,
            stop_loss=stop_loss,
            take_profit=tp,
            unrealized_pnl=bp.unrealized_pnl,
            unrealized_pnl_pct=bp.unrealized_pnl_pct,
            holding_period_hours=holding_hours,
            regime_at_entry=regime,
            current_regime=self._current_regime,
            regime_changed=(
                self._current_regime != regime and bool(regime)
            ),
            trade_id=trade_id,
            weight=bp.market_value / max(self._equity, 1e-10),
        )
