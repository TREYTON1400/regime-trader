"""
tests/test_orders.py
Tests for OrderExecutor and AlpacaClient (Phase 6).
All Alpaca API calls are mocked — no real network requests.
"""
import time
from datetime import datetime, date
from unittest.mock import MagicMock, patch, call, AsyncMock
import pytest

from tests.conftest import (mutation_capabilities,
                            protected_capabilities)
import requests

from core.order_executor import (
    OrderExecutor, OrderStatus, OrderRecord, FillResult,
    OrderSide, OrderType, OrderResult,
)
from core.alpaca_client import AlpacaClient, AccountInfo, BrokerPosition, ConnectionStatus
from core.risk_manager import (
    TradeSignal, RiskDecision, RejectionReason, CircuitBreakerStatus,
)
from tests.conftest import entry_intent

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Fabricated credentials for offline tests. Never real values, never from .env.
# The two-character prefix is semantically meaningful to AlpacaClient's
# key/mode consistency guard: PK = paper, AK = live, anything else = unknown.
PAPER_KEY   = "PKTESTPAPERKEY000000"
LIVE_KEY    = "AKTESTLIVEKEY0000000"
UNKNOWN_KEY = "ZZTESTUNKNOWNKEY0000"
TEST_SECRET = "TESTSECRETNOTREAL000"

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


def _valid_sdk_transport(MockTC):
    """
    Give a mocked `TradingClient` the transport shape production requires.

    F17-5 bounds Alpaca REST calls by installing a timeout-bearing
    `requests.Session` on `TradingClient._session`, and refuses startup if
    that seam is missing or is not a `requests.Session`. A bare `MagicMock`
    auto-creates `_session` as another `MagicMock`, which is exactly what the
    guard is built to reject -- so a double that omits this no longer models
    a valid client, and `AlpacaClient(...)` raises before the test reaches
    its own subject.

    This adds transport FIDELITY only. No request is ever issued: every
    broker method on the double is still mocked, and the session's
    `request()` is never called.
    """
    MockTC.return_value._session = requests.Session()
    return MockTC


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




def _fresh_provenance():
    """
    Truthful, currently-fresh provenance for an exposure-increasing signal
    (R2-A3).

    Derived from the latest completed NYSE session rather than a fixed date,
    so it is self-correcting and can never itself go stale. Without it the
    executor's freshness backstop refuses these entries -- correctly, since a
    signal with no provenance has unknown age -- and these tests would stop
    measuring what they were written for.
    """
    from datetime import datetime, timezone

    import pandas as pd

    from core.trading_calendar import NYSE_TZ, latest_completed_nyse_session

    session = latest_completed_nyse_session(datetime.now(timezone.utc))
    return pd.Timestamp(f"{session} 00:00", tz=NYSE_TZ).tz_convert("UTC")


def _make_signal(symbol="SPY", side="buy", entry=450.0, stop=441.0, weight=0.10) -> TradeSignal:
    _asof = _fresh_provenance()
    return TradeSignal(
        symbol=symbol, side=side,
        entry_price=entry, stop_loss=stop,
        proposed_weight=weight,
        sector="etf", bid=449.5, ask=450.5,
        market_data_asof=_asof, regime_asof=_asof,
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

    # F17-6. SubmissionBoundary records ACKNOWLEDGED only when the broker
    # echoes the client_order_id it stamped, so the double must behave like a
    # venue rather than returning a bare mock whose identity never matches.
    #
    # IT STAMPS `return_value` RATHER THAN BUILDING ITS OWN ORDER, so a test
    # that configures its own submitted order still gets that object back --
    # the echo is venue behaviour added to the double, not a replacement for
    # what a test asked the double to return.
    default_submitted = MagicMock()
    default_submitted.id = "order-1"
    default_submitted.status = "new"
    default_submitted.qty = "10"
    default_submitted.filled_qty = "0"
    default_submitted.filled_avg_price = "0"
    tc.submit_order.return_value = default_submitted

    def _echo_submit(order_data=None, **kwargs):
        submitted = tc.submit_order.return_value
        submitted.client_order_id = getattr(order_data, "client_order_id", None)
        return submitted

    tc.submit_order.side_effect = _echo_submit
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
    # F17-6: the protected initial submit reads the PUBLIC accessor, and a
    # MagicMock(spec=AlpacaClient) answers it with a truthy mock rather than
    # an exact bool -- which the guard refuses, correctly.
    client.is_paper = True
    client._status = ConnectionStatus.CONNECTED
    client.get_connection_status.return_value = ConnectionStatus.CONNECTED
    client.is_market_open.return_value = True
    # _with_retry just calls the function directly in tests
    client._with_retry.side_effect = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    client._mutate_once.side_effect = lambda fn, *args, **kwargs: fn(*args, **kwargs)
    client._rate_limit.return_value = None
    client.get_account.return_value = _make_account()
    client.get_positions.return_value = []
    client.get_position.return_value = None
    client.cancel_all_orders.return_value = 0
    client.liquidate_all.return_value = []

    # F17 SLICE B. The protected cancellation needs two real client
    # surfaces. `cancel_order` relays through `_mutate_once` exactly as the
    # real wrapper does, so the scripted `_trading.cancel_order_by_id`
    # assertions in this file keep observing the same seam. The exact
    # lookup answers from the SAME scripted order state, PEEKING at the
    # next queued read rather than consuming one -- a MagicMock left to
    # itself would return a mock `outcome`, the adapter would read that as
    # INCONCLUSIVE, and the cancellation under test would silently never
    # be attempted.
    client.cancel_order.side_effect = (
        lambda oid: client._mutate_once(
            mock_trading.cancel_order_by_id, oid))

    def _lookup(order_id):
        from core.alpaca_client import (BrokerOrderLookupResult,
                                        OrderLookupOutcome)
        # CONSUMES ONE SCRIPTED READ, and the scripts in this file account
        # for it. The protected path issues THREE broker reads where the
        # raw one issued two -- pre-read, the under-lease exact lookup that
        # decides whether a DELETE may go out, and the post-read -- and a
        # fixture that hid the middle one would be testing a flow the
        # production code does not have.
        try:
            order = mock_trading.get_order_by_id(order_id)
        except Exception as exc:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                broker_order_id=str(order_id),
                exception_type=type(exc).__name__)
        if order is None:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.ABSENT,
                broker_order_id=str(order_id))
        status = getattr(order, "status", None)
        return BrokerOrderLookupResult(
            outcome=OrderLookupOutcome.FOUND,
            broker_order_id=str(order_id),
            order={"id": str(order_id),
                   "status": getattr(status, "value", status)})

    client.lookup_order_by_broker_order_id.side_effect = _lookup
    return client


@pytest.fixture
def executor(mock_client):
    rm = MagicMock()
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    return OrderExecutor(mock_client, rm, config=BASE_BROKER_CONFIG,
                         submission_boundary=boundary,
                         mutation_lease_manager=lease_manager,
                         cancel_boundary=cancel_bnd)


# ---------------------------------------------------------------------------
# AlpacaClient tests
# ---------------------------------------------------------------------------

class TestAlpacaClientInit:

    def test_paper_mode_is_default(self, monkeypatch, tmp_path):
        """No config override → paper=True; no live-confirmation prompt."""
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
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
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.delenv("ALPACA_SECRET_KEY", raising=False)
        with pytest.raises(RuntimeError, match="ALPACA_SECRET_KEY"):
            AlpacaClient({"broker": {"paper_trading": True}})

    def test_health_check_called_on_init(self, monkeypatch):
        """get_account() called during __init__ (health check)."""
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            AlpacaClient({"broker": {"paper_trading": True}})
            MockTC.return_value.get_account.assert_called_once()

    def test_trading_blocked_raises_on_health_check(self, monkeypatch):
        """Account trading_blocked=True → RuntimeError on init."""
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            acct = MagicMock(trading_blocked=True, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            with pytest.raises(RuntimeError, match="trading_blocked"):
                AlpacaClient({"broker": {"paper_trading": True}})

    def test_live_mode_requires_confirmation(self, monkeypatch):
        """paper=False AND ALPACA_PAPER=false → confirmation prompt; wrong input raises."""
        monkeypatch.setenv("ALPACA_API_KEY", LIVE_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with patch("builtins.input", return_value="wrong answer"), \
             patch("core.alpaca_client.TradingClient"), \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin:
            # Live mode now requires an interactive TTY; pytest captures stdin.
            mock_stdin.isatty.return_value = True
            with pytest.raises(RuntimeError, match="not confirmed"):
                AlpacaClient({"broker": {"paper_trading": False}})

    def test_live_confirmation_accepted(self, monkeypatch):
        """Correct confirmation string → client initializes successfully."""
        monkeypatch.setenv("ALPACA_API_KEY", LIVE_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.setenv("ALPACA_PAPER", "false")
        with patch("builtins.input", return_value="YES I UNDERSTAND THE RISKS"), \
             patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin:
            _valid_sdk_transport(MockTC)
            # Live mode now requires an interactive TTY; pytest captures stdin.
            mock_stdin.isatty.return_value = True
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": False}})
            assert client._paper is False


class TestAlpacaClientMethods:

    def test_get_available_margin_capped_at_1_25x(self, monkeypatch):
        """buying_power=400k, equity=100k → available_margin=125k (1.25x cap)."""
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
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
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            acct = MagicMock(trading_blocked=False, account_blocked=False)
            MockTC.return_value.get_account.return_value = acct
            client = AlpacaClient({"broker": {"paper_trading": True}})
            assert client.get_connection_status() == ConnectionStatus.CONNECTED

    def test_ping_returns_true_on_success(self, monkeypatch):
        """ping() → True when get_clock() succeeds."""
        monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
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
            executor.submit_order(sig, dec, intent=entry_intent())

    def test_limit_price_buy_is_the_validated_ask(self, executor, mock_client):
        """
        FLIPPED BY R2-B4. This asserted the bar-derived rule
        `entry * (1 + offset_pct)` = 450 * 1.001 = 450.45.

        The production initial BUY limit is now the B1/B2-validated
        decision-time ask, VERBATIM -- 450.5 from `_make_signal`. Note the
        two differ by 0.05: under the old rule this order would have been
        priced 0.05 BELOW the offer it needed to cross, which is exactly the
        22%-of-cycles defect B4 removes.
        """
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
        result = executor.submit_order(sig, dec, intent=entry_intent())
        submitted = mock_client._trading.submit_order.call_args[1]["order_data"]
        assert submitted.limit_price == sig.ask == 450.5
        assert submitted.limit_price != pytest.approx(450.45, abs=0.001)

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
        r1 = executor.submit_order(sig1, dec, intent=entry_intent())
        r2 = executor.submit_order(sig2, _approved(sig2),
            intent=entry_intent())
        assert r1.trade_id != r2.trade_id

    def test_unfilled_order_cancelled_after_timeout(self, executor, mock_client):
        """Order stays pending past timeout → cancel_order_by_id called."""
        sig = _make_signal()
        dec = _approved(sig)
        submitted_order = MagicMock()
        submitted_order.id = "33333333-4444-4555-8666-777777777777"
        submitted_order.qty = "25"; submitted_order.filled_qty = "0"; submitted_order.filled_avg_price = "0"
        s = MagicMock(); s.value = "pending_new"; submitted_order.status = s
        mock_client._trading.submit_order.return_value = submitted_order
        # R2-B3a reads qty/filled_qty during reconciliation, so the mock has
        # to describe a real order. An unset MagicMock attribute is
        # float()-able and reads as 1.0, which would silently look like a
        # complete fill.
        pending = MagicMock()
        ps = MagicMock(); ps.value = "pending_new"; pending.status = ps
        pending.qty = "25"; pending.filled_qty = "0"
        # F17 RC-1 FIXTURE CORRECTION (review 2b51e330, disposition 4): a
        # read describes THIS order, so it echoes its id -- an unset
        # MagicMock id is now (correctly) not evidence about any order.
        pending.id = submitted_order.id
        # ...and after the cancel request the broker confirms it is dead, so
        # this exercises the ordinary confirmed-cancel retry path.
        cancelled = MagicMock()
        cs = MagicMock(); cs.value = "canceled"; cancelled.status = cs
        cancelled.qty = "25"; cancelled.filled_qty = "0"
        cancelled.filled_avg_price = "0"
        cancelled.id = submitted_order.id
        # THREE READS SINCE F17 SLICE B: the pre-read that decides whether
        # to enter the protected operation, the under-lease exact lookup
        # that authorises the DELETE, and the post-read that confirms what
        # became of the order. The first two must both see it live.
        mock_client._trading.get_order_by_id.side_effect = (
            [pending, pending, cancelled] + [cancelled] * 20)
        # Make timeout instant by patching sleep and poll
        executor._timeout = 0   # instant timeout
        # market retry also returns filled
        filled = MagicMock()
        fs = MagicMock(); fs.value = "filled"
        filled.status = fs; filled.id = "market-id"
        filled.qty = "25"; filled.filled_qty = "25"; filled.filled_avg_price = "450"
        # F17-6: this test scripts its own two successive submissions, so it
        # must also echo the identity the boundary stamped -- otherwise the
        # first send records AMBIGUOUS and the timeout/cancel path it exists
        # to exercise is never reached.
        scripted = [submitted_order, filled]

        def _scripted_submit(order_data=None, **kwargs):
            nxt = scripted.pop(0)
            nxt.client_order_id = getattr(order_data, "client_order_id", None)
            return nxt

        mock_client._trading.submit_order.side_effect = _scripted_submit
        executor.submit_order(sig, dec, intent=entry_intent())
        mock_client._trading.cancel_order_by_id.assert_called_once_with("33333333-4444-4555-8666-777777777777")

    def test_no_retry_when_disabled(self, executor, mock_client):
        """retry_as_market=False → FillResult(success=False) returned after timeout."""
        executor._retry_as_market = False
        executor._timeout = 0
        sig = _make_signal()
        dec = _approved(sig)
        submitted = MagicMock()
        submitted.id = "33333333-4444-4555-8666-777777777777"; submitted.qty = "25"; submitted.filled_qty = "0"; submitted.filled_avg_price = "0"
        s = MagicMock(); s.value = "pending_new"; submitted.status = s
        mock_client._trading.submit_order.return_value = submitted
        # Open at timeout, then CONFIRMED cancelled by the re-read, so the
        # refusal here comes from retry_as_market=False and not from an
        # unconfirmed cancellation (R2-B3a reads these fields now).
        pending = MagicMock()
        ps = MagicMock(); ps.value = "pending_new"; pending.status = ps
        pending.qty = "25"; pending.filled_qty = "0"
        cancelled = MagicMock()
        cs = MagicMock(); cs.value = "canceled"; cancelled.status = cs
        cancelled.qty = "25"; cancelled.filled_qty = "0"
        mock_client._trading.get_order_by_id.side_effect = (
            [pending, cancelled] + [cancelled] * 20)
        result = executor.submit_order(sig, dec, intent=entry_intent())
        assert result.success is False
        # market order NOT submitted a second time
        assert mock_client._trading.submit_order.call_count == 1


# ---------------------------------------------------------------------------
# OrderExecutor — bracket order
# ---------------------------------------------------------------------------

class TestBracketOrder:

    def test_bracket_order_take_profit_computed(self, executor, mock_client):
        """
        INVERTED, NOT DELETED (F17 legacy-submission containment). This
        pinned the bracket's take-profit arithmetic on a raw, unjournalled
        submit that also cancelled raw on timeout. The route is retired:
        no request is built, nothing is submitted, polled or cancelled.
        """
        from core.order_executor import LegacySubmissionRefused
        sig = _make_signal(entry=450.0, stop=441.0)
        dec = _approved(sig)
        submitted = MagicMock()
        submitted.id = "bracket-id"; submitted.qty = "25"
        submitted.filled_qty = "25"; submitted.filled_avg_price = "450.5"
        s = MagicMock(); s.value = "filled"; submitted.status = s
        mock_client._trading.submit_order.return_value = submitted
        mock_client._trading.get_order_by_id.return_value = submitted
        log_before = dict(executor._order_log)
        with pytest.raises(LegacySubmissionRefused, match="retired"):
            executor.submit_bracket_order(sig, dec)
        mock_client._trading.submit_order.assert_not_called()
        mock_client._trading.get_order_by_id.assert_not_called()
        mock_client._trading.cancel_order_by_id.assert_not_called()
        assert executor._order_log == log_before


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
        """
        BUY: new_stop > current_stop → accepted LOCALLY, no broker call.

        INVERTED, NOT DELETED. This used to assert `replace_order_by_id` was
        called once. That PATCH targeted the entry order and was retired, so
        acceptance now means the local record was tightened and nothing was
        sent to the venue.
        """
        tid = self._add_record(executor, symbol="SPY", side="buy", stop=441.0,
                               alpaca_id="alp-1")
        mock_client.get_position.return_value = _make_broker_position("SPY")
        result = executor.modify_stop("SPY", new_stop=445.0)
        assert result is True
        rec = executor._order_log[tid]
        assert rec.stop_loss == 445.0
        assert rec.alpaca_order_id == "alp-1"
        mock_client._trading.replace_order_by_id.assert_not_called()
        mock_client._trading.submit_order.assert_not_called()
        mock_client._trading.cancel_order_by_id.assert_not_called()


# ---------------------------------------------------------------------------
# OrderExecutor — cancel / close
# ---------------------------------------------------------------------------

class TestCancelClose:

    def test_cancel_order_updates_record(self, executor, mock_client):
        """
        INVERTED, NOT DELETED (F17 raw-cancel containment). This was the
        positive control for an unjournalled DELETE that marked the record
        CANCELLED on the absence of an exception. `cancel_order` now refuses
        at entry: no DELETE, and the record is NOT marked cancelled -- a
        local CANCELLED with no broker evidence was exactly the false
        success the retirement removes.
        """
        from core.order_executor import LegacyCancellationRefused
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
        with pytest.raises(LegacyCancellationRefused, match="retired"):
            executor.cancel_order(trade_id)
        assert not mock_client._trading.cancel_order_by_id.called
        assert executor._order_log[trade_id].status == OrderStatus.SUBMITTED

    def test_close_all_positions_single_attempt_no_poll(self, executor,
                                                        mock_client):
        """
        REPLACED BY CIRCUIT-BREAKER L1. close_all_positions used to poll
        positions for up to 60 s on the calling thread and build an
        OrderRecord per close. It is now one `liquidate_all` attempt that
        returns the normalised per-position results: no poll, no sleep, no
        `_order_log` entries.

        RETIRED BY CIRCUIT-BREAKER L2-D2B: the wrapper now refuses before
        any client contact -- no poll, no sleep, no `_order_log` entry, and
        no `liquidate_all`. Bulk liquidation goes only through the protected
        `LiquidationBoundary`.
        """
        from core.order_executor import LegacyLiquidationRefused
        before = dict(executor._order_log)
        with pytest.raises(LegacyLiquidationRefused):
            executor.close_all_positions(reason="test")
        mock_client.liquidate_all.assert_not_called()
        assert executor._order_log == before
        mock_client.get_positions.assert_not_called()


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
        """
        INVERTED, NOT DELETED (F17 legacy-submission containment): the
        retired rebalance route submits neither sells nor buys.
        """
        from core.order_executor import LegacySubmissionRefused
        submitted_order = MagicMock()
        submitted_order.id = "ord-1"; submitted_order.qty = "0"
        submitted_order.filled_qty = "0"; submitted_order.filled_avg_price = "0"
        s = MagicMock(); s.value = "accepted"; submitted_order.status = s
        mock_client._trading.submit_order.return_value = submitted_order

        current = {"SPY": 0.50, "QQQ": 0.30}
        target  = {"SPY": 0.20, "QQQ": 0.50, "AAPL": 0.10}
        with pytest.raises(LegacySubmissionRefused):
            executor.execute_rebalance(current, target, 100_000.0)
        mock_client._trading.submit_order.assert_not_called()

    def test_rebalance_skips_tiny_deltas(self, executor, mock_client):
        """
        REWRITTEN (F17 legacy-submission containment): even a no-op batch is
        refused rather than reported as an empty success -- an empty result
        list would look like a rebalance that ran.
        """
        from core.order_executor import LegacySubmissionRefused
        current = {"SPY": 0.500}
        target  = {"SPY": 0.502}   # 0.2% delta
        with pytest.raises(LegacySubmissionRefused):
            executor.execute_rebalance(current, target, 100_000.0)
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


# ---------------------------------------------------------------------------
# Paper/live boundary: mode resolution, live confirmation, key/mode guard
# ---------------------------------------------------------------------------

class TestTradingModeResolution:
    """
    broker.paper_trading and ALPACA_PAPER are INDEPENDENT safety inputs.

    Previously ALPACA_PAPER was escalate-only: the code tested `== "false"`
    and every other value fell through to the config value, so ALPACA_PAPER=true
    could not force paper and a malformed value silently resolved to whatever
    config said. An explicit disagreement is now a startup refusal.

    Fabricated keys only. TradingClient is always patched — no real client is
    constructed, no network call is made, no order is placed.
    """

    @staticmethod
    def _env(monkeypatch, api_key, env_paper):
        monkeypatch.setenv("ALPACA_API_KEY", api_key)
        monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
        if env_paper is None:
            monkeypatch.delenv("ALPACA_PAPER", raising=False)
        else:
            monkeypatch.setenv("ALPACA_PAPER", env_paper)

    @staticmethod
    def _healthy(MockTC):
        MockTC.return_value.get_account.return_value = MagicMock(
            trading_blocked=False, account_blocked=False
        )

    # -- Agreement and deferral ---------------------------------------------

    @pytest.mark.parametrize("env_paper", ["true", None])
    def test_config_paper_resolves_to_paper(self, monkeypatch, env_paper):
        """config paper + (env paper | env unset) -> PAPER, no prompt."""
        self._env(monkeypatch, PAPER_KEY, env_paper)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("builtins.input") as mock_input:
            _valid_sdk_transport(MockTC)
            self._healthy(MockTC)
            client = AlpacaClient({"broker": {"paper_trading": True}})

            assert client._paper is True
            assert MockTC.call_args.kwargs["paper"] is True
            assert not mock_input.called, "paper mode must never prompt"

    @pytest.mark.parametrize("env_paper", ["false", None])
    def test_config_live_is_a_live_request_requiring_confirmation(
        self, monkeypatch, env_paper
    ):
        """config live + (env live | env unset) -> LIVE, confirmation demanded."""
        self._env(monkeypatch, LIVE_KEY, env_paper)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value="nope") as mock_input:
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            with pytest.raises(RuntimeError, match="not confirmed"):
                AlpacaClient({"broker": {"paper_trading": False}})

            assert mock_input.called, "live mode must demand confirmation"
            MockTC.assert_not_called()

    # -- Conflict detection --------------------------------------------------

    def test_config_paper_env_live_is_a_conflict(self, monkeypatch):
        """An explicit LIVE env must NOT override an explicit PAPER config."""
        self._env(monkeypatch, PAPER_KEY, "false")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("builtins.input") as mock_input:
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="Conflicting trading-mode"):
                AlpacaClient({"broker": {"paper_trading": True}})

            MockTC.assert_not_called()
            assert not mock_input.called

    def test_config_live_env_paper_is_a_conflict(self, monkeypatch):
        """An explicit LIVE config must NOT override an explicit PAPER env."""
        self._env(monkeypatch, LIVE_KEY, "true")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("builtins.input") as mock_input:
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="Conflicting trading-mode"):
                AlpacaClient({"broker": {"paper_trading": False}})

            MockTC.assert_not_called()
            assert not mock_input.called

    # -- Malformed env -------------------------------------------------------

    @pytest.mark.parametrize("bad", ["FLASE", "maybe", "2", "tru", "-1", "None"])
    def test_malformed_env_value_refuses_startup(self, monkeypatch, bad):
        self._env(monkeypatch, PAPER_KEY, bad)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="ALPACA_PAPER"):
                AlpacaClient({"broker": {"paper_trading": True}})
            MockTC.assert_not_called()

    def test_malformed_env_error_does_not_echo_the_value(self, monkeypatch):
        """An operator may have pasted a credential into the wrong variable."""
        secretish = "PKSHOULDNEVERAPPEAR0"
        self._env(monkeypatch, PAPER_KEY, secretish)
        with patch("core.alpaca_client.TradingClient"), \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            with pytest.raises(RuntimeError) as exc:
                AlpacaClient({"broker": {"paper_trading": True}})
        assert secretish not in str(exc.value)

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_env_value_means_no_opinion(self, monkeypatch, blank):
        """Empty/whitespace defers to config rather than failing."""
        self._env(monkeypatch, PAPER_KEY, blank)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            self._healthy(MockTC)
            assert AlpacaClient({"broker": {"paper_trading": True}})._paper is True

    # -- Boolean synonyms ----------------------------------------------------

    @pytest.mark.parametrize("truthy", ["true", "TRUE", " True ", "1", "yes", "on"])
    def test_paper_synonyms_resolve_to_paper(self, monkeypatch, truthy):
        self._env(monkeypatch, PAPER_KEY, truthy)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            self._healthy(MockTC)
            assert AlpacaClient({"broker": {"paper_trading": True}})._paper is True

    @pytest.mark.parametrize("falsy", ["false", "FALSE", " False ", "0", "no", "off"])
    def test_live_synonyms_still_conflict_with_paper_config(self, monkeypatch, falsy):
        """Synonyms must not become a back door around conflict detection."""
        self._env(monkeypatch, PAPER_KEY, falsy)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="Conflicting trading-mode"):
                AlpacaClient({"broker": {"paper_trading": True}})
            MockTC.assert_not_called()

    @pytest.mark.parametrize("truthy", ["true", "1", "yes", "on"])
    def test_paper_synonyms_still_conflict_with_live_config(self, monkeypatch, truthy):
        self._env(monkeypatch, LIVE_KEY, truthy)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="Conflicting trading-mode"):
                AlpacaClient({"broker": {"paper_trading": False}})
            MockTC.assert_not_called()


class TestKeyModeConsistency:
    """
    Diagnostic guard: refuse an obviously mismatched key/mode pairing before
    any client is constructed. Unknown prefixes warn only — the PK/AK
    convention is vendor-specific and may change.
    """

    @staticmethod
    def _env(monkeypatch, api_key, env_paper):
        TestTradingModeResolution._env(monkeypatch, api_key, env_paper)

    def test_paper_mode_rejects_live_key(self, monkeypatch):
        self._env(monkeypatch, LIVE_KEY, "true")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            with pytest.raises(RuntimeError, match="live key"):
                AlpacaClient({"broker": {"paper_trading": True}})
            MockTC.assert_not_called()

    def test_live_mode_rejects_paper_key(self, monkeypatch):
        self._env(monkeypatch, PAPER_KEY, "false")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input") as mock_input:
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            with pytest.raises(RuntimeError, match="paper key"):
                AlpacaClient({"broker": {"paper_trading": False}})
            MockTC.assert_not_called()
            assert not mock_input.called, (
                "the mismatch must be caught before the operator is prompted"
            )

    def test_mismatch_error_never_contains_the_key(self, monkeypatch):
        self._env(monkeypatch, LIVE_KEY, "true")
        with patch("core.alpaca_client.TradingClient"), \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            with pytest.raises(RuntimeError) as exc:
                AlpacaClient({"broker": {"paper_trading": True}})
        message = str(exc.value)
        assert LIVE_KEY not in message
        assert TEST_SECRET not in message

    def test_unknown_prefix_warns_and_proceeds(self, monkeypatch, caplog):
        """Vendor convention may change: unknown must not be a hard failure."""
        import logging
        self._env(monkeypatch, UNKNOWN_KEY, "true")
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"):
            _valid_sdk_transport(MockTC)
            MockTC.return_value.get_account.return_value = MagicMock(
                trading_blocked=False, account_blocked=False
            )
            with caplog.at_level(logging.WARNING, logger="core.alpaca_client"):
                client = AlpacaClient({"broker": {"paper_trading": True}})

        assert client._paper is True
        assert any("recognized Alpaca environment" in r.message for r in caplog.records)


class TestLiveConfirmationHardening:
    """
    Live mode requires an interactive TTY and the exact phrase.

    Refusing on a non-TTY is explicit rather than relying on input() happening
    to raise EOFError: piped or redirected stdin can satisfy input() with
    script-supplied text.
    """

    @staticmethod
    def _live_env(monkeypatch):
        TestTradingModeResolution._env(monkeypatch, LIVE_KEY, "false")

    def test_noninteractive_stdin_refuses_before_client_construction(self, monkeypatch):
        self._live_env(monkeypatch)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input") as mock_input:
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = False
            with pytest.raises(RuntimeError, match="not a TTY"):
                AlpacaClient({"broker": {"paper_trading": False}})

            MockTC.assert_not_called()
            assert not mock_input.called, (
                "must refuse without relying on input() raising"
            )

    @pytest.mark.parametrize("boom", [EOFError, KeyboardInterrupt])
    def test_eof_or_interrupt_still_fails_closed(self, monkeypatch, boom):
        self._live_env(monkeypatch)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", side_effect=boom):
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            with pytest.raises(RuntimeError, match="not confirmed"):
                AlpacaClient({"broker": {"paper_trading": False}})
            MockTC.assert_not_called()

    @pytest.mark.parametrize(
        "answer",
        [
            "",
            "yes",
            "YES",
            "yes i understand the risks",
            "YES I UNDERSTAND THE RISK",
            "YES I UNDERSTAND THE RISKS!",
        ],
    )
    def test_wrong_phrase_refuses(self, monkeypatch, answer):
        """The phrase requirement must not be weakened."""
        self._live_env(monkeypatch)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value=answer):
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            with pytest.raises(RuntimeError, match="not confirmed"):
                AlpacaClient({"broker": {"paper_trading": False}})
            MockTC.assert_not_called()

    def test_surrounding_whitespace_is_tolerated_not_weakened(self, monkeypatch):
        """
        Pre-existing behaviour, unchanged here: the confirmation calls
        input().strip(), so a padded exact phrase is accepted. Surrounding
        whitespace is still the same phrase typed by a human; the phrase
        requirement itself is untouched.
        """
        self._live_env(monkeypatch)
        padded = f"  {AlpacaClient.LIVE_CONFIRMATION}\t"
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value=padded):
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            MockTC.return_value.get_account.return_value = MagicMock(
                trading_blocked=False, account_blocked=False
            )
            assert AlpacaClient({"broker": {"paper_trading": False}})._paper is False

    def test_exact_phrase_permits_live_client_construction(self, monkeypatch):
        """Only the exact phrase may let a (mocked) live client be built."""
        self._live_env(monkeypatch)
        with patch("core.alpaca_client.TradingClient") as MockTC, \
             patch("core.alpaca_client.StockHistoricalDataClient"), \
             patch("sys.stdin") as mock_stdin, \
             patch("builtins.input", return_value=AlpacaClient.LIVE_CONFIRMATION):
            _valid_sdk_transport(MockTC)
            mock_stdin.isatty.return_value = True
            MockTC.return_value.get_account.return_value = MagicMock(
                trading_blocked=False, account_blocked=False
            )
            client = AlpacaClient({"broker": {"paper_trading": False}})

            assert client._paper is False
            assert MockTC.call_args.kwargs["paper"] is False


# ---------------------------------------------------------------------------
# F17 precursor: the public resolved-mode accessor
#
# WHY A DEDICATED CLASS. `TestTradingModeResolution` above owns the POLICY --
# how config and `ALPACA_PAPER` combine into a decision. These tests own the
# SURFACE: that the decision, once made, can be read from outside this class
# without reaching for `_paper`, and that reading it changes nothing. Keeping
# them apart means a policy change breaks the policy tests and an API change
# breaks these, rather than a single failure meaning either.
# ---------------------------------------------------------------------------

def _client(monkeypatch, *, paper: bool, env=None):
    """
    Build an `AlpacaClient` through the established mocked path.

    Mirrors `TestAlpacaClientInit` exactly -- patched SDK clients, a valid
    transport seam, an unblocked account -- so these tests exercise the real
    `__init__` resolution rather than a hand-set attribute. No socket is ever
    opened: every SDK constructor is patched and `get_account` is a mock.
    """
    monkeypatch.setenv("ALPACA_API_KEY", PAPER_KEY if paper else LIVE_KEY)
    monkeypatch.setenv("ALPACA_SECRET_KEY", TEST_SECRET)
    if env is None:
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
    else:
        monkeypatch.setenv("ALPACA_PAPER", env)

    stack = [patch("core.alpaca_client.TradingClient"),
             patch("core.alpaca_client.StockHistoricalDataClient"),
             patch("core.alpaca_client.CryptoHistoricalDataClient")]
    entered = [c.__enter__() for c in stack]
    MockTC = entered[0]
    _valid_sdk_transport(MockTC)
    acct = MagicMock(trading_blocked=False, account_blocked=False)
    MockTC.return_value.get_account.return_value = acct
    try:
        if paper:
            client = AlpacaClient({"broker": {"paper_trading": True}})
        else:
            with patch("builtins.input",
                       return_value=AlpacaClient.LIVE_CONFIRMATION), \
                 patch("sys.stdin") as mock_stdin:
                mock_stdin.isatty.return_value = True
                client = AlpacaClient({"broker": {"paper_trading": False}})
        return client, MockTC
    finally:
        for c in reversed(stack):
            c.__exit__(None, None, None)


class TestResolvedModeAccessor:

    def test_paper_client_reports_true(self, monkeypatch):
        client, _ = _client(monkeypatch, paper=True)
        assert client.is_paper is True

    def test_live_client_reports_false(self, monkeypatch):
        """
        A LIVE-resolved client reports False. Built through the real
        confirmation path with a patched TTY -- never a real live broker,
        and never an interactively satisfied prompt.
        """
        client, _ = _client(monkeypatch, paper=False)
        assert client.is_paper is False

    def test_the_accessor_cannot_drift_from_the_resolution(self, monkeypatch):
        """
        PROVENANCE. The public surface returns the very value `__init__`
        resolved -- not a recomputation that happens to agree today. This is
        the one place a private read is warranted, because the claim IS
        about the private value.
        """
        for paper in (True, False):
            client, _ = _client(monkeypatch, paper=paper)
            assert client.is_paper is client._paper

    def test_the_env_override_is_visible_through_the_accessor(self, monkeypatch):
        """
        `ALPACA_PAPER` and `broker.paper_trading` are INDEPENDENT inputs, so
        the accessor must report the resolution rather than the config key.
        Config says paper and the environment agrees -- the interesting
        disagreement case is refused at construction by
        `_resolve_trading_mode` and is covered by its own tests.
        """
        client, _ = _client(monkeypatch, paper=True, env="true")
        assert client.is_paper is True

    def test_the_return_is_exactly_a_bool(self, monkeypatch):
        """
        EXACT TYPE, NOT TRUTHINESS. The startup bootstrap will use this as a
        structural gate (`is True`), so a truthy string or an int would pass
        a naive check while meaning something else entirely.
        """
        client, _ = _client(monkeypatch, paper=True)
        assert type(client.is_paper) is bool

    def test_it_is_read_only(self, monkeypatch):
        """
        No setter. Assignment must fail rather than silently rebind the
        mode on a live client.
        """
        client, _ = _client(monkeypatch, paper=True)
        assert type(client).is_paper.fset is None
        with pytest.raises(AttributeError):
            client.is_paper = False
        assert client.is_paper is True

    def test_it_does_not_re_resolve(self, monkeypatch):
        """
        LOAD-BEARING. A second derivation would be a second mode policy.
        Both resolution helpers are replaced with detonators AFTER
        construction; reading the property must not reach either.
        """
        client, _ = _client(monkeypatch, paper=True)

        def _boom(*args, **kwargs):
            raise AssertionError("the accessor re-resolved the trading mode")

        monkeypatch.setattr(AlpacaClient, "_parse_env_paper",
                            classmethod(_boom))
        monkeypatch.setattr(AlpacaClient, "_resolve_trading_mode",
                            staticmethod(_boom))
        assert client.is_paper is True

    def test_it_ignores_the_environment_after_construction(self, monkeypatch):
        """
        The resolution is a fact about a moment. Changing `ALPACA_PAPER`
        afterwards must not retroactively change what this client is.
        """
        client, _ = _client(monkeypatch, paper=True)
        monkeypatch.setenv("ALPACA_PAPER", "false")
        assert client.is_paper is True

    def test_it_makes_no_broker_call(self, monkeypatch):
        """
        Reading a retained value must not touch the SDK. The health check's
        own `get_account` happened during construction; the count must not
        move afterwards.
        """
        client, MockTC = _client(monkeypatch, paper=True)
        before = MockTC.return_value.get_account.call_count
        for _ in range(5):
            client.is_paper
        assert MockTC.return_value.get_account.call_count == before
        MockTC.return_value.get_positions.assert_not_called()

    def test_an_unresolved_client_refuses_rather_than_defaulting(self):
        """
        Only reachable on a client whose `__init__` did not complete. Either
        default would be a claim about where orders would go, so it raises --
        matching `account_identity()`, which refuses the same way.
        """
        orphan = AlpacaClient.__new__(AlpacaClient)
        with pytest.raises(RuntimeError, match="trading mode is unavailable"):
            orphan.is_paper

    def test_a_non_bool_mode_is_refused(self, monkeypatch):
        """
        The exact-type guarantee is enforced, not assumed: a truthy string
        must not be reported as paper.
        """
        client, _ = _client(monkeypatch, paper=True)
        monkeypatch.setattr(client, "_paper", "paper", raising=False)
        with pytest.raises(RuntimeError, match="trading mode is unavailable"):
            client.is_paper

    def test_the_accessor_carries_no_authority_semantics(self):
        """
        STRUCTURAL. It reports client mode and nothing else -- no journal,
        no runtime, no authority, no GO-LIVE state.
        """
        import inspect
        src = inspect.getsource(AlpacaClient.is_paper.fget)
        body = src.split('"""')[-1]
        for forbidden in ("MutationRuntime", "MutationAuthority", "JournalMode",
                          "open_journal_session", "allow_create",
                          "provisioning", "OrderExecutor", "GO-LIVE",
                          "environ", "getenv", "config"):
            assert forbidden not in body, forbidden
