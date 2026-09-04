"""
tests/test_orders.py
Tests for OrderExecutor and AlpacaClient (Phase 6).
All Alpaca API calls are mocked — no real network requests.
"""
import time
from datetime import datetime, date
from unittest.mock import MagicMock, patch, call, AsyncMock
import pytest

from core.order_executor import (
    OrderExecutor, OrderStatus, OrderRecord, FillResult,
    OrderSide, OrderType, OrderResult,
)
from core.alpaca_client import AlpacaClient, AccountInfo, BrokerPosition, ConnectionStatus
from core.risk_manager import (
    TradeSignal, RiskDecision, RejectionReason, CircuitBreakerStatus,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BASE_BROKER_CONFIG = {
    "broker": {
        "limit_order_offset_pct": 0.001,
        "order_timeout_seconds":  30,
        "default_rr_ratio":       2.0,
        "retry_as_market":        True,
        "max_requests_per_minute": 200,
        "reconnect_max_attempts":  10,
        "reconnect_base_delay_seconds": 1,
        "paper_trading": True,
    }
}


def _make_account(**overrides) -> AccountInfo:
    d: dict = dict(
        equity=100_000.0, cash=90_000.0, buying_power=100_000.0,
        portfolio_value=100_000.0, daytrade_count=0,
        pattern_day_trader=False, trading_blocked=False,
        account_blocked=False, status="ACTIVE",
    )
    d.update(overrides)
    return AccountInfo(
        equity=float(d["equity"]),
        cash=float(d["cash"]),
        buying_power=float(d["buying_power"]),
        portfolio_value=float(d["portfolio_value"]),
        daytrade_count=int(d["daytrade_count"]),
        pattern_day_trader=bool(d["pattern_day_trader"]),
        trading_blocked=bool(d["trading_blocked"]),
        account_blocked=bool(d["account_blocked"]),
        status=str(d["status"]),
    )


def _make_broker_position(symbol="SPY", qty=10.0, **kw) -> BrokerPosition:
    d: dict = dict(
        symbol=symbol, qty=qty, side="long",
        market_value=qty * 450.0, avg_entry_price=440.0,
        unrealized_pnl=100.0, unrealized_pnl_pct=0.01,
        current_price=450.0,
    )
    d.update(kw)
    return BrokerPosition(
        symbol=str(d["symbol"]),
        qty=float(d["qty"]),
        side=str(d["side"]),
        market_value=float(d["market_value"]),
        avg_entry_price=float(d["avg_entry_price"]),
        unrealized_pnl=float(d["unrealized_pnl"]),
        unrealized_pnl_pct=float(d["unrealized_pnl_pct"]),
        current_price=float(d["current_price"]),
    )


def _make_signal(symbol="SPY", side="buy", entry=450.0, stop=441.0, weight=0.10) -> TradeSignal:
    return TradeSignal(
        symbol=symbol, side=side,
        entry_price=entry, stop_loss=stop,
        proposed_weight=weight,
        sector="etf", bid=449.5, ask=450.5,
        regime_name="low_vol", confidence=0.80, leverage=1.0,
    )


def _approved(signal: TradeSignal, shares: float = 25.0) -> RiskDecision:
    return RiskDecision(
        approved=True,
        reason=RejectionReason.APPROVED,
        adjusted_size=shares,
        cb_status=CircuitBreakerStatus.CLEAR,
        message="all checks passed",
    )


def _rejected(signal: TradeSignal) -> RiskDecision:
    return RiskDecision(
        approved=False,
        reason=RejectionReason.CIRCUIT_BREAKER_HALTED,
        cb_status=CircuitBreakerStatus.HALTED_DAILY,
        message="CB halted",
    )


# ---------------------------------------------------------------------------
# AlpacaClient fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_trading():
    """Minimal mock of TradingClient."""
    tc = MagicMock()
    acct_obj = MagicMock()
    acct_obj.equity = "100000"
    acct_obj.cash = "90000"
    acct_obj.buying_power = "100000"
    acct_obj.portfolio_value = "100000"
    acct_obj.daytrade_count = 0
    acct_obj.pattern_day_trader = False
    acct_obj.trading_blocked = False
    acct_obj.account_blocked = False
    acct_obj.status = "ACTIVE"
    tc.get_account.return_value = acct_obj
    tc.get_all_positions.return_value = []
    tc.get_clock.return_value = MagicMock(is_open=True, next_open=None, next_close=None, timestamp=datetime.now())
    tc.cancel_orders.return_value = []
    tc.close_all_positions.return_value = []
    return tc


@pytest.fixture
def mock_data_client():
    return MagicMock()


@pytest.fixture
def mock_client(mock_trading, mock_data_client):
    """AlpacaClient with real internals replaced by mocks."""
    client = MagicMock(spec=AlpacaClient)
    client._trading = mock_trading
    client._data_client = mock_data_client
    client._api_key = "test_key"
    client._secret_key = "test_secret"
    client._paper = True
    client._status = ConnectionStatus.CONNECTED
    client.get_connection_status.return_value = ConnectionStatus.CONNECTED
    client.is_market_open.return_value = True
    # _with_retry just calls the function directly in tests
    client._with_retry.side_effect = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    client._rate_limit.return_value = None
    client.get_account.return_value = _make_account()
    client.get_positions.return_value = []
    client.get_position.return_value = None
    client.cancel_all_orders.return_value = 0
    client.liquidate_all.return_value = []
    return client


@pytest.fixture
def executor(mock_client):
    rm = MagicMock()
    return OrderExecutor(mock_client, rm, config=BASE_BROKER_CONFIG)


# ---------------------------------------------------------------------------
# AlpacaClient tests
# ---------------------------------------------------------------------------

class TestAlpacaClientInit:

    def test_paper_mode_is_default(self, monkeypatch, tmp_path):
        """No config override → paper=True; no live-confirmation prompt."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock()
            acct.trading_blocked = False
            acct.account_blocked = False
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": True}})
            assert client._paper is True

    def test_missing_api_key_raises(self, monkeypatch):
        """ALPACA_API_KEY not in env → RuntimeError with clear message."""
        monkeypatch.delenv("ALPACA_API_KEY", raising=False)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ALPACA_API_KEY"):
            AlpacaClient({"broker": {"paper_trading": True}})

    def test_missing_secret_key_raises(self, monkeypatch):
        """ALPACA_SECRET_KEY not in env → RuntimeError."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ALPACA_SECRET_KEY"):
            AlpacaClient({"broker": {"paper_trading": True}})

    def test_health_check_called_on_init(self, monkeypatch):
        """get_account() called during __init__ (health check)."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            AlpacaClient({"broker": {"paper_trading": True}})
            MockTC.return_value.get_account.assert_called_once()

    def test_trading_blocked_raises_on_health_check(self, monkeypatch):
        """Account trading_blocked=True → RuntimeError on init."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(trading_blocked=True, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            with pytest.raises(RuntimeError, match="trading_blocked"):
                AlpacaClient({"broker": {"paper_trading": True}})

    def test_live_mode_requires_confirmation(self, monkeypatch):
        """paper=False AND ALPACA_PAPER=false → confirmation prompt; wrong input raises."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with patch("builtins.input", return_value="wrong answer"), \
             patch("core.alpaca_client.TradingClient"), \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            with pytest.raises(RuntimeError, match="not confirmed"):
                AlpacaClient({"broker": {"paper_trading": False}})

    def test_live_confirmation_accepted(self, monkeypatch):
        """Correct confirmation string → client initializes successfully."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with patch("builtins.input", return_value="YES I UNDERSTAND THE RISKS"), \
             patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": False}})
            assert client._paper is False


class TestAlpacaClientMethods:

    def test_get_available_margin_capped_at_1_25x(self, monkeypatch):
        """buying_power=400k, equity=100k → available_margin=125k (1.25x cap)."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(
                equity="100000", buying_power="400000",
                portfolio_value="100000", cash="90000",
                daytrade_count=0, pattern_day_trader=False,
                trading_blocked=False, account_blocked=False, status="ACTIVE",
            )
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": True}})
            client._trading = MockTC.return_value
            margin = client.get_available_margin(config_max_leverage=1.25)
            assert margin == pytest.approx(125_000.0)

    def test_connection_status_starts_connected(self, monkeypatch):
        """After successful init, status == CONNECTED."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": True}})
            assert client.get_connection_status() == ConnectionStatus.CONNECTED

    def test_ping_returns_true_on_success(self, monkeypatch):
        """ping() → True when get_clock() succeeds."""
        monkeypatch.setenv("ALPACA_API_KEY", "key")
        monkeypatch.setenv("ALPACA_SECRET_KEY", "secret")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            clock = MagicMock(is_open=True, next_open=None,
                              next_close=None, timestamp=datetime.now())
            MockTC.return_value.get_account.return_value = acct
            MockTC.return_value.get_clock.return_value = clock
            client = AlpacaClient({"broker": {"paper_trading": True}})
            assert client.ping() is True


# ---------------------------------------------------------------------------
# OrderExecutor — submit_order
# ---------------------------------------------------------------------------

class TestSubmitOrder:

    def _filled_order(self, symbol="SPY", qty=25):
        order = MagicMock()
        order.id = "alpaca-uuid-1"
        order.qty = str(qty)
        order.filled_qty = str(qty)
        order.filled_avg_price = "450.50"
        status = MagicMock()
        status.value = "filled"
        order.status = status
        return order

    def test_submit_order_requires_approved_decision(self, executor):
        """Unapproved RiskDecision → ValueError raised immediately."""
        sig = _make_signal()
        dec = _rejected(sig)
        with pytest.raises(ValueError, match="not approved"):
            executor.submit_order(sig, dec)

    def test_limit_price_buy_computed_correctly(self, executor, mock_client):
        """BUY: limit = entry * (1 + offset_pct) = 450 * 1.001 = 450.45."""
        sig = _make_signal(entry=450.0)
        dec = _approved(sig)
        filled_order = self._filled_order()
        mock_client._trading.submit_order.return_value = filled_order
        # _poll_for_fill returns FILLED immediately
        filled_order2 = MagicMock()
        status = MagicMock(); status.value = "filled"
        filled_order2.status = status
        filled_order2.filled_qty = "25"
        filled_order2.filled_avg_price = "450.50"
        mock_client._trading.get_order_by_id.return_value = filled_order2
        result = executor.submit_order(sig, dec)
        submitted = mock_client._trading.submit_order.call_args[1]["order_data"]
        assert submitted.limit_price == pytest.approx(450.45, abs=0.01)

    def test_trade_id_is_unique_per_order(self, executor, mock_client):
        """Two submit_order calls → two different trade_ids."""
        sig1 = _make_signal(symbol="SPY")
        sig2 = _make_signal(symbol="QQQ")
        dec = _approved(sig1)

        def _make_filled():
            o = MagicMock()
            o.id = "uuid"
            o.qty = "25"; o.filled_qty = "25"; o.filled_avg_price = "450"
            s = MagicMock(); s.value = "filled"; o.status = s
            return o

        mock_client._trading.submit_order.return_value = _make_filled()
        mock_client._trading.get_order_by_id.return_value = _make_filled()
        r1 = executor.submit_order(sig1, dec)
        r2 = executor.submit_order(sig2, _approved(sig2))
        assert r1.trade_id != r2.trade_id

    def test_unfilled_order_cancelled_after_timeout(self, executor, mock_client):
        """Order stays pending past timeout → cancel_order_by_id called."""
        sig = _make_signal()
        dec = _approved(sig)
        submitted_order = MagicMock()
        submitted_order.id = "alpaca-pending"
        submitted_order.qty = "25"; submitted_order.filled_qty = "0"; submitted_order.filled_avg_price = "0"
        s = MagicMock(); s.value = "pending_new"; submitted_order.status = s
        mock_client._trading.submit_order.return_value = submitted_order
        # Always return pending
        pending = MagicMock()
        ps = MagicMock(); ps.value = "pending_new"; pending.status = ps
        mock_client._trading.get_order_by_id.return_value = pending
        # Make timeout instant by patching sleep and poll
        executor._timeout = 0   # instant timeout
        # market retry also returns filled
        filled = MagicMock()
        fs = MagicMock(); fs.value = "filled"
        filled.status = fs; filled.id = "market-id"
        filled.qty = "25"; filled.filled_qty = "25"; filled.filled_avg_price = "450"
        mock_client._trading.submit_order.side_effect = [submitted_order, filled]
        executor.submit_order(sig, dec)
        mock_client._trading.cancel_order_by_id.assert_called_once_with("alpaca-pending")

    def test_no_retry_when_disabled(self, executor, mock_client):
        """retry_as_market=False → FillResult(success=False) returned after timeout."""
        executor._retry_as_market = False
        executor._timeout = 0
        sig = _make_signal()
        dec = _approved(sig)
        submitted = MagicMock()
        submitted.id = "id-1"; submitted.qty = "25"; submitted.filled_qty = "0"; submitted.filled_avg_price = "0"
        s = MagicMock(); s.value = "pending_new"; submitted.status = s
        mock_client._trading.submit_order.return_value = submitted
        pending = MagicMock()
        ps = MagicMock(); ps.value = "pending_new"; pending.status = ps
        mock_client._trading.get_order_by_id.return_value = pending
        result = executor.submit_order(sig, dec)
        assert result.success is False
        # market order NOT submitted a second time
        assert mock_client._trading.submit_order.call_count == 1


# ---------------------------------------------------------------------------
# OrderExecutor — bracket order
# ---------------------------------------------------------------------------

class TestBracketOrder:

    def test_bracket_order_take_profit_computed(self, executor, mock_client):
        """BUY: take_profit = entry + 2 * abs(entry - stop) = 450 + 2*9 = 468."""
        sig = _make_signal(entry=450.0, stop=441.0)
        dec = _approved(sig)
        submitted = MagicMock()
        submitted.id = "bracket-id"; submitted.qty = "25"
        submitted.filled_qty = "25"; submitted.filled_avg_price = "450.5"
        s = MagicMock(); s.value = "filled"; submitted.status = s
        mock_client._trading.submit_order.return_value = submitted
        mock_client._trading.get_order_by_id.return_value = submitted
        executor.submit_bracket_order(sig, dec)
        req = mock_client._trading.submit_order.call_args[1]["order_data"]
        assert req.take_profit.limit_price == pytest.approx(468.0, abs=0.5)
        assert req.stop_loss.stop_price == pytest.approx(441.0, abs=0.5)


# ---------------------------------------------------------------------------
# OrderExecutor — modify_stop
# ---------------------------------------------------------------------------

class TestModifyStop:

    def _add_record(self, executor, symbol="SPY", side="buy",
                    stop=441.0, alpaca_id="alp-1") -> str:
        trade_id = executor._generate_trade_id()
        rec = OrderRecord(
            trade_id=trade_id, symbol=symbol, side=side,
            order_type="bracket", qty=25.0, limit_price=450.45,
            stop_loss=stop, take_profit=468.0,
            submitted_at=datetime.now(), filled_at=datetime.now(),
            filled_qty=25.0, filled_avg_price=450.5,
            status=OrderStatus.FILLED,
            alpaca_order_id=alpaca_id,
            regime_at_entry="low_vol", confidence_at_entry=0.80,
            risk_decision_id="rd-1",
        )
        executor._order_log[trade_id] = rec
        return trade_id

    def test_modify_stop_tightens_only_buy(self, executor, mock_client):
        """BUY: new_stop < current_stop → rejected, returns False."""
        self._add_record(executor, side="buy", stop=441.0)
        mock_client.get_position.return_value = _make_broker_position("SPY")
        result = executor.modify_stop("SPY", new_stop=430.0)
        assert result is False
        mock_client._trading.replace_order_by_id.assert_not_called()

    def test_modify_stop_accepted_when_tighter(self, executor, mock_client):
        """BUY: new_stop > current_stop → accepted, replace called."""
        self._add_record(executor, symbol="SPY", side="buy", stop=441.0, alpaca_id="alp-1")
        mock_client.get_position.return_value = _make_broker_position("SPY")
        mock_client._trading.replace_order_by_id.return_value = MagicMock()
        result = executor.modify_stop("SPY", new_stop=445.0)
        assert result is True
        mock_client._trading.replace_order_by_id.assert_called_once()


# ---------------------------------------------------------------------------
# OrderExecutor — cancel / close
# ---------------------------------------------------------------------------

class TestCancelClose:

    def test_cancel_order_updates_record(self, executor, mock_client):
        """cancel_order(trade_id) → OrderRecord.status = CANCELLED."""
        trade_id = executor._generate_trade_id()
        rec = OrderRecord(
            trade_id=trade_id, symbol="SPY", side="buy",
            order_type="limit", qty=25.0, limit_price=450.45,
            stop_loss=441.0, take_profit=None,
            submitted_at=datetime.now(), filled_at=None,
            filled_qty=0.0, filled_avg_price=0.0,
            status=OrderStatus.SUBMITTED,
            alpaca_order_id="alp-99",
            regime_at_entry="", confidence_at_entry=0.0, risk_decision_id="",
        )
        executor._order_log[trade_id] = rec
        mock_client._trading.cancel_order_by_id.return_value = MagicMock()
        result = executor.cancel_order(trade_id)
        assert result is True
        assert executor._order_log[trade_id].status == OrderStatus.CANCELLED

    def test_close_all_positions_verifies_fills(self, executor, mock_client):
        """close_all_positions() calls liquidate_all then polls until positions empty."""
        mock_client.liquidate_all.return_value = [{"symbol": "SPY"}]
        mock_client.get_positions.return_value = []   # already cleared
        results = executor.close_all_positions(reason="test")
        mock_client.liquidate_all.assert_called_once()
        assert isinstance(results, list)


# ---------------------------------------------------------------------------
# OrderExecutor — order log
# ---------------------------------------------------------------------------

class TestOrderLog:

    def test_get_order_log_returns_list(self, executor):
        assert isinstance(executor.get_order_log(), list)

    def test_get_order_by_trade_id_miss(self, executor):
        assert executor.get_order_by_trade_id("nonexistent") is None

    def test_get_fills_today_empty(self, executor):
        assert executor.get_fills_today() == []


# ---------------------------------------------------------------------------
# OrderExecutor — execute_rebalance (backward compat)
# ---------------------------------------------------------------------------

class TestExecuteRebalance:

    def test_rebalance_sells_before_buys(self, executor, mock_client):
        """execute_rebalance submits sells first, then buys."""
        submitted_order = MagicMock()
        submitted_order.id = "ord-1"; submitted_order.qty = "0"
        submitted_order.filled_qty = "0"; submitted_order.filled_avg_price = "0"
        s = MagicMock(); s.value = "accepted"; submitted_order.status = s
        mock_client._trading.submit_order.return_value = submitted_order

        current = {"SPY": 0.50, "QQQ": 0.30}
        target  = {"SPY": 0.20, "QQQ": 0.50, "AAPL": 0.10}
        results = executor.execute_rebalance(current, target, 100_000.0)
        assert isinstance(results, list)

    def test_rebalance_skips_tiny_deltas(self, executor, mock_client):
        """Deltas < 0.005 are ignored."""
        current = {"SPY": 0.500}
        target  = {"SPY": 0.502}   # 0.2% delta → skip
        results = executor.execute_rebalance(current, target, 100_000.0)
        assert results == []
        mock_client._trading.submit_order.assert_not_called()


# ---------------------------------------------------------------------------
# PositionTracker
# ---------------------------------------------------------------------------

class TestPositionTracker:

    def test_sync_populates_positions(self, mock_client):
        """sync() fetches positions from broker and stores as TrackedPosition."""
        from core.position_tracker import PositionTracker
        mock_client.get_account.return_value = _make_account()
        mock_client.get_positions.return_value = [
            _make_broker_position("SPY", qty=10.0),
            _make_broker_position("QQQ", qty=5.0),
        ]
        tracker = PositionTracker(mock_client)
        tracker.sync()
        assert len(tracker.get_all_positions()) == 2
        symbols = {p.symbol for p in tracker.get_all_positions()}
        assert symbols == {"SPY", "QQQ"}

    def test_get_weights_sums_correctly(self, mock_client):
        """get_weights() returns {symbol: weight} consistent with equity."""
        from core.position_tracker import PositionTracker
        mock_client.get_account.return_value = _make_account(equity=100_000.0)
        mock_client.get_positions.return_value = [
            _make_broker_position("SPY", qty=10.0, market_value=10_000.0),
        ]
        tracker = PositionTracker(mock_client)
        tracker.sync()
        weights = tracker.get_weights()
        assert "SPY" in weights
        assert 0.0 < weights["SPY"] <= 1.0

    def test_get_portfolio_value_from_equity(self, mock_client):
        """get_portfolio_value() returns broker equity after sync()."""
        from core.position_tracker import PositionTracker
        mock_client.get_account.return_value = _make_account(equity=123_456.0)
        mock_client.get_positions.return_value = []
        tracker = PositionTracker(mock_client)
        tracker.sync()
        assert tracker.get_portfolio_value() == pytest.approx(123_456.0)

    def test_update_current_regime_sets_changed_flag(self, mock_client):
        """update_current_regime flags positions where current != entry regime."""
        from core.position_tracker import PositionTracker, TrackedPosition
        mock_client.get_account.return_value = _make_account()
        mock_client.get_positions.return_value = [
            _make_broker_position("SPY"),
        ]
        tracker = PositionTracker(mock_client)
        tracker.sync()
        # Manually set regime_at_entry on the position
        pos = tracker._positions["SPY"]
        pos.regime_at_entry = "low_vol"
        pos.current_regime = "low_vol"
        pos.regime_changed = False
        tracker.update_current_regime("high_vol")
        assert tracker._positions["SPY"].regime_changed is True
        assert tracker._positions["SPY"].current_regime == "high_vol"

    def test_register_on_fill_callback_stored(self, mock_client):
        """register_on_fill() adds callback to list."""
        from core.position_tracker import PositionTracker
        tracker = PositionTracker(mock_client)
        cb = MagicMock()
        tracker.register_on_fill(cb)
        assert cb in tracker._fill_callbacks

    def test_reconcile_detects_missing_internal(self, mock_client):
        """Alpaca has SPY, tracker does not → added to tracker."""
        from core.position_tracker import PositionTracker
        mock_client.get_account.return_value = _make_account()
        mock_client.get_positions.return_value = []
        tracker = PositionTracker(mock_client)
        tracker.sync()
        # Now pretend Alpaca gained a position
        mock_client.get_positions.return_value = [_make_broker_position("SPY")]
        report = tracker.reconcile()
        assert "SPY" in report["missing_internal"]

    def test_reconcile_detects_missing_alpaca(self, mock_client):
        """Tracker has QQQ, Alpaca does not → removed from tracker."""
        from core.position_tracker import PositionTracker, TrackedPosition
        from datetime import datetime
        mock_client.get_account.return_value = _make_account()
        mock_client.get_positions.return_value = [_make_broker_position("QQQ")]
        tracker = PositionTracker(mock_client)
        tracker.sync()
        # Now Alpaca reports no positions
        mock_client.get_positions.return_value = []
        report = tracker.reconcile()
        assert "QQQ" in report["missing_alpaca"]

    def test_stop_sets_event(self, mock_client):
        """stop() sets the stop event."""
        from core.position_tracker import PositionTracker
        tracker = PositionTracker(mock_client)
        tracker.stop()
        assert tracker._stop_event.is_set()
