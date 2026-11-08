"""
tests/test_time_in_force.py -- F1: time-in-force branched by asset class.

Offline only. In-process fakes; an autouse guard hard-fails any socket.

WHAT F1 CLOSES. Every OrderRequest in `core/order_executor.py` hardcoded
`time_in_force=TimeInForce.DAY`, crypto included. Alpaca does not accept
`day` for crypto: the `TimeInForce` enum docstring shipped with the pinned
alpaca-py 0.43.4 states, at
`.venv/lib/python3.9/site-packages/alpaca/trading/enums.py:235`,

    - Equity trading: day, gtc, opg, cls, ioc, fok.
    - Options trading: day.
    - Crypto trading: gtc, ioc.

`alpaca-py` validates NOTHING about `time_in_force` client-side -- the field
is a bare required enum with no validator -- so the rejection was
server-side, at submission. That is why 2,297 passing tests never caught it,
and why no local dry-run can: dry-run refuses at the executor boundary
before a request is ever built.

WHY GTC AND NOT IOC. Both are accepted for crypto. IOC would make the order
terminal within milliseconds, which turns `_poll_for_fill`'s
`order_timeout_seconds` window into decoration and makes B3b's bounded retry
the normal path rather than the exception. GTC preserves the R2-B3a
cancel-then-confirm design exactly: B3a never relied on venue-side expiry --
it cancels explicitly and confirms by positive terminal read -- so nothing
in that flow changes.

KNOWN OPEN ITEM, recorded rather than fixed here: a GTC crypto order does
not expire at session close and crypto trades 24/7, so an order can rest at
the venue indefinitely if the process dies between submission and
reconciliation. Startup does not sweep working orders.

THE REGRESSION GUARD is `test_no_call_site_hardcodes_day`. It reads the
production source as text and pins that no OrderRequest construction carries
a literal `TimeInForce.DAY`, and that the literal survives in exactly one
place: the helper. A future edit that reintroduces a hardcoded DAY at a call
site fails here even if it never runs against a broker.
"""

import pathlib
import re
import socket
import time
from datetime import datetime, timezone

import pandas as pd
import pytest
from alpaca.trading.enums import TimeInForce

from core.market_data import Quote
from core.order_executor import OrderExecutor
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from tests.conftest import entry_intent, protected_capabilities


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Fixtures -- mirrors tests/test_quantity_policy.py's executor scaffolding
# ---------------------------------------------------------------------------

CRYPTO = ("BTC/USD", "ETH/USD", "SOL/USD")
EQUITY = ("SPY", "QQQ", "AAPL")

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

POLICY = {
    "broker": {"crypto_symbols": list(CRYPTO)},
    "risk": {"equity_max_spread_bps": 100,
             "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                       "SOL/USD": 25},
             "equity_quote_max_age_seconds": 15,
             "crypto_quote_max_age_seconds": 300},
}
EXEC_CFG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": False,
                       "limit_order_offset_pct": 0.001}}

#: Venue minimums measured read-only on 2026-09-08. FIXTURES ONLY -- the
#: production path resolves these from asset metadata (R2-B3c).
MEASURED = {"BTC/USD": 1.2593e-05, "ETH/USD": 4.00272e-04,
            "SOL/USD": 9.594166e-03}


def _quote(symbol="SPY", bid=99.95, ask=100.05, age=1.0):
    mid = (ask + bid) / 2.0
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=ask - bid,
                 spread_pct=float("nan"),
                 quote_asof=pd.Timestamp(NOW) - pd.Timedelta(seconds=age))


class _Order:
    def __init__(self, oid, status, qty):
        self.id = oid
        self.status = status
        self.qty = qty
        self.filled_qty = qty
        self.filled_avg_price = 100.0


class _Trading:
    """Captures every OrderRequest and reports it filled immediately."""

    def __init__(self):
        self.submitted = []

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        order = _Order(f"o{len(self.submitted)}", "filled",
                       getattr(order_data, "qty", 0))
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        self.__dict__.setdefault("orders", {})[order.id] = order
        return order

    def get_order_by_id(self, oid):
        known = self.__dict__.get("orders", {}).get(oid)
        return known if known is not None else _Order(oid, "filled", "1")

    def cancel_order_by_id(self, oid):
        pass


class _Client:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    def __init__(self, trading):
        self._trading = trading
        self._api_key = "PKTESTONLY"
        self._secret_key = "x"

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        # F17-5: broker mutations take the single-attempt path. The fake
        # relays it exactly as it relays `_with_retry`, so these tests keep
        # observing the same seam and assert the same things.
        return fn(*a, **k)

    def _rate_limit(self):
        pass


class _Rules:
    """Resolver returning the measured venue minimum for a crypto pair."""

    def __call__(self, symbol):
        from core.quantity_policy import QuantityRules
        m = MEASURED.get(symbol)
        if m is None:
            return None
        return QuantityRules(symbol=symbol, min_order_size=m,
                             min_trade_increment=1e-09)


def _exec(quote_obj=None):
    trading = _Trading()
    boundary, lease_manager = protected_capabilities()
    ex = OrderExecutor(
        _Client(trading), RiskManager(POLICY), config=EXEC_CFG,
        dry_run=False, now_fn=lambda: NOW,
        quote_fetcher=(lambda s: quote_obj if quote_obj is not None
                       else _quote(s)),
        quantity_rules_resolver=_Rules(),
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager)
    return ex, trading


def _signal(symbol, side="buy", entry=100.0):
    return TradeSignal(
        symbol=symbol, side=side, entry_price=entry,
        stop_loss=entry * 0.9 if side == "buy" else entry * 1.1,
        proposed_weight=0.1,
        bid=entry * 0.9995, ask=entry * 1.0005,
        market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
        regime_asof=FRIDAY, regime_name="lv")


def _decision(qty):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def _read(path):
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# 1-2  THE HELPER
# ===========================================================================

class TestHelper:

    @pytest.mark.parametrize("symbol", CRYPTO)
    def test_crypto_symbols_get_gtc(self, symbol):
        """Alpaca accepts gtc/ioc for crypto; day is rejected server-side."""
        assert OrderExecutor._time_in_force_for(symbol) is TimeInForce.GTC

    @pytest.mark.parametrize("symbol", EQUITY)
    def test_equity_symbols_get_day(self, symbol):
        """Equity behaviour is unchanged by F1."""
        assert OrderExecutor._time_in_force_for(symbol) is TimeInForce.DAY

    def test_classification_uses_the_one_classifier(self):
        """No second slash-test: the helper defers to MarketData._is_crypto."""
        from core.market_data import MarketData
        code = _read("core/order_executor.py")
        helper = code.split("def _time_in_force_for")[1].split("\n    def ")[0]
        assert "MarketData._is_crypto" in helper
        assert '"/" in' not in helper, "must not reimplement the classifier"
        for s in CRYPTO:
            assert MarketData._is_crypto(s) is True
        for s in EQUITY:
            assert MarketData._is_crypto(s) is False

    def test_never_returns_ioc(self):
        """IOC is venue-legal but would defeat the B3a retry design."""
        for s in CRYPTO + EQUITY:
            assert OrderExecutor._time_in_force_for(s) is not TimeInForce.IOC


# ===========================================================================
# 3  STATIC REGRESSION GUARD
# ===========================================================================

class TestNoHardcodedDay:

    def test_no_call_site_hardcodes_day(self):
        """
        The regression guard. No OrderRequest construction may carry a
        literal DAY; the only surviving literal is the helper's own else
        branch.
        """
        code = _read("core/order_executor.py")
        assert "time_in_force=TimeInForce.DAY" not in code, (
            "an OrderRequest hardcodes DAY again -- route it through "
            "self._time_in_force_for(symbol)")
        assert code.count("TimeInForce.DAY") == 1, (
            "TimeInForce.DAY must appear exactly once, inside "
            "_time_in_force_for")

    def test_every_order_request_is_branched(self):
        """Every time_in_force= keyword routes through the helper."""
        code = _read("core/order_executor.py")
        sites = re.findall(r"time_in_force=([^,\n]+)", code)
        assert sites, "no time_in_force keyword found at all"
        for s in sites:
            # F17-6 ADDS A SECOND LEGITIMATE SHAPE, AND IT IS NOT A DECISION.
            # The protected submit describes the ALREADY-BUILT request to the
            # journal, reading the time-in-force back off `order_req` rather
            # than choosing one. Requiring the helper there would be wrong in
            # both directions: it would re-decide a value that is already on
            # the wire, and it would let the record disagree with the request
            # the broker receives. Re-deriving is exactly what the boundary's
            # drift check exists to catch, so the branch is pinned to reading
            # from the request and nothing else.
            if "JournalTimeInForce(" in s:
                continue
            assert "_time_in_force_for(" in s, f"unbranched site: {s!r}"

        # The one journal-description site is pinned to READING the request,
        # so the exemption above cannot become a second decision point.
        assert re.search(
            r"time_in_force=JournalTimeInForce\(\s*"
            r"_request_enum_value\(order_req\.time_in_force\)\)", code), (
            "the journal-description time_in_force must be read back off the "
            "already-built request, not derived again")

    def test_detector_is_not_vacuous(self):
        """The guard must fail on source that reintroduces the bug."""
        bad = "order_req = LimitOrderRequest(time_in_force=TimeInForce.DAY,)"
        assert "time_in_force=TimeInForce.DAY" in bad


# ===========================================================================
# 4-5  END-TO-END THROUGH submit_order
# ===========================================================================

class TestSubmitOrder:

    @pytest.mark.parametrize("pair", CRYPTO)
    def test_submit_order_uses_gtc_for_crypto(self, pair):
        ex, t = _exec(quote_obj=_quote(pair, 99.95, 100.05))
        ex.submit_order(_signal(pair), _decision(MEASURED[pair] * 100),
            intent=entry_intent())
        assert len(t.submitted) == 1, "expected exactly one submission"
        assert t.submitted[0].time_in_force is TimeInForce.GTC

    @pytest.mark.parametrize("symbol", EQUITY)
    def test_submit_order_uses_day_for_equity(self, symbol):
        ex, t = _exec(quote_obj=_quote(symbol, 99.95, 100.05))
        ex.submit_order(_signal(symbol), _decision(10.0),
            intent=entry_intent())
        assert len(t.submitted) == 1, "expected exactly one submission"
        assert t.submitted[0].time_in_force is TimeInForce.DAY

    def test_sell_side_also_branches(self):
        """SELL bypasses the B2 quote gate but still needs a legal TIF."""
        ex, t = _exec(quote_obj=_quote("BTC/USD", 99.95, 100.05))
        ex.submit_order(_signal("BTC/USD", side="sell"), _decision(1.0),
            intent=entry_intent())
        assert len(t.submitted) == 1
        assert t.submitted[0].time_in_force is TimeInForce.GTC

    def test_symbol_on_the_request_matches_the_tif_decision(self):
        """The TIF must be derived from the symbol actually submitted."""
        for pair in CRYPTO:
            ex, t = _exec(quote_obj=_quote(pair, 99.95, 100.05))
            ex.submit_order(_signal(pair), _decision(MEASURED[pair] * 100),
                intent=entry_intent())
            req = t.submitted[0]
            assert req.symbol == pair
            assert req.time_in_force is OrderExecutor._time_in_force_for(
                req.symbol)
