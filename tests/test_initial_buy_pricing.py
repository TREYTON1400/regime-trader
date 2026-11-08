"""
tests/test_initial_buy_pricing.py -- R2-B4 initial BUY pricing.

Offline only. Every broker interaction goes through an in-process fake, every
quote is fabricated, the autouse guard hard-fails any socket, and
`time.sleep` is collapsed.

WHAT B4 CLOSES. After B2b the risk layer fetched, validated and STORED an
execution quote on every approved BUY (`signal.bid` / `signal.ask`) -- and
then the executor ignored it, pricing the initial order from
`signal.entry_price * (1 + limit_order_offset_pct)`. `entry_price` is a
DAILY bar close whose R2-A3 admissibility bound is 7 days for equities and
26 hours for crypto; bid/ask are bounded at 15 and 300 seconds. So the order
was priced from evidence up to ~40,000x older than the evidence that
authorised it.

THE MEASURED CONSEQUENCE (2026-09-08, 80 equity samples, market open): the
bar-derived limit landed BELOW the live ask in 22% of cycles. Per name it
was deterministic rather than random -- AMD 0/8 executable, TSLA 1/8,
META 5/8, the other seven 8/8 -- because the dominant term is the
HALF-SPREAD, not bar staleness. A FIXED 10 bps offset covers half-spreads up
to 10 bps, and IEX half-spreads ranged 0.20 bps (SPY) to 25.75 bps (AMD) on
one afternoon: a 129x range no single constant can serve. GOOGL passed on a
20.07 bps spread only because its bar close happened to sit 6.97 bps above
mid -- luck, not protection.

THE RULE:

    initial BUY limit = signal.ask        VERBATIM

No offset, no buffer, no rounding, no quantization, no tick lookup. If the
stored evidence is absent or unusable the BUY is REFUSED -- never priced
from entry_price, a bar close, an offset, a market order, a fresh fetch or a
guess.

SAME ECONOMIC RULE AS B3b, DIFFERENT EVIDENCE. Both price at a validated
ask. The initial order uses the B2 DECISION-TIME quote; the retry fetches a
NEW execution-time quote. The anti-regression tests here exist because B4
introduces the first-ever consumer of `signal.ask`, and therefore the first
opportunity to wrongly reuse it in the retry -- where the decision-time
quote is 30+ seconds dead.

WHY THE DEFENSIVE CHECKS ARE NOT REDUNDANT. B2 proves bid/ask present,
finite, strictly positive and non-crossed for every approved BUY, so these
paths should be unreachable in production. They are still enforced because
`alpaca-py` validates NOTHING about `limit_price` -- `LimitOrderRequest`
accepts 0.0 and -1.0 and sends them -- so if the executor does not refuse an
unusable price, nothing between here and the venue will. Reaching one of
these is an INTERNAL INVARIANT VIOLATION, not a market condition.

OUT OF SCOPE OF B4, deliberately: SELL pricing (it bypasses B2 and carries
no validated quote, and requiring one would let a dead feed impede an
exit); `submit_bracket_order`; and the correlation self-comparison defect,
which R2-B5 has since fixed -- see TestCorrelationRemainsB5 for what B5
settled and what R2-B6 still owns, with full coverage in
tests/test_correlation_exclusion.py.

---------------------------------------------------------------------------
NETWORK-ISOLATION INSTRUMENT -- the corrected method, recorded here so the
final R2 audit uses the same one.

Per-test isolation is the autouse `_no_network` fixture below. For a
WHOLE-SUITE check, put a file named EXACTLY `sitecustomize.py` on
PYTHONPATH:

    import socket
    class NetworkAccessAttempted(RuntimeError):
        pass
    def _die(*_a, **_k):
        raise NetworkAccessAttempted("NETWORK ACCESS ATTEMPTED IN TESTS")
    socket.socket.connect     = _die
    socket.socket.connect_ex  = _die
    socket.create_connection  = _die
    socket.getaddrinfo        = _die

Two mistakes this corrects, both made earlier in this series:

  1. R2-B3c named the file `sitecustomize_guard.py`. CPython auto-imports
     only `sitecustomize`, so the guard NEVER LOADED and its
     "no network attempted" result was vacuous -- a FALSE PASS, which is
     the dangerous direction. Always assert `"sitecustomize" in
     sys.modules`.
  2. Replacing `socket.socket` itself breaks `import ssl`, because
     `ssl.SSLSocket` subclasses it at import time:
     `TypeError: function() argument 'code' must be code, not str`.
     Block the OPERATIONS, not the type.

NEVER trust the result without both controls first:

  * POSITIVE -- with the guard, each of `connect`, `connect_ex`,
    `create_connection`, `getaddrinfo` and a `urllib` request must RAISE.
  * NEGATIVE -- without the guard, the same call against a known-reachable
    host must SUCCEED, proving the block is real rather than the network
    merely being absent.
"""

import inspect
import math
import re
import socket
import time
import uuid
from dataclasses import fields
from datetime import datetime, timezone

import pandas as pd
import pytest
from alpaca.trading.enums import OrderSide as AlpacaSide
from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

from core.market_data import Quote
from core.order_executor import OrderExecutor, OrderStatus
from core.quantity_policy import QuantityRules
from core.risk_manager import (
    CircuitBreakerStatus,
    PortfolioState,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from tests.conftest import entry_intent, mutation_capabilities, protected_capabilities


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
# Fixed instants, config, fakes
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
#: Last COMPLETED NYSE session before NOW -- A3 refuses an in-progress one.
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
#: Crypto provenance uses a 26-HOUR age bound, not NYSE sessions.
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

#: Venue minimums measured 2026-09-08. Fixtures only -- never production.
MIN_ORDER_SIZE = {"BTC/USD": 1.2593e-05, "ETH/USD": 4.00272e-04,
                  "SOL/USD": 9.594166e-03}

POLICY_CONFIG = {
    "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
    "risk": {
        "equity_max_spread_bps": 100,
        "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                  "SOL/USD": 25},
        "equity_quote_max_age_seconds": 15,
        "crypto_quote_max_age_seconds": 300,
    },
}

EXEC_CONFIG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": True,
                          "limit_order_offset_pct": 0.001}}

_UNSET = object()


def quote(symbol="SPY", bid=99.95, ask=100.05, age_seconds=1.0):
    """A structurally valid, fresh, 10 bps EXECUTION-time quote (B3b)."""
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=(ask + bid) / 2.0,
                 spread=ask - bid, spread_pct=float("nan"),
                 quote_asof=pd.Timestamp(NOW) - pd.Timedelta(
                     seconds=age_seconds))


class Fetcher:
    """Counting execution-time quote fetcher (used only by the B3b retry)."""

    def __init__(self, q=None, raises=None):
        self.calls = []
        self._q = q
        self._raises = raises

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        return self._q if self._q is not None else quote(symbol)

    @property
    def count(self):
        return len(self.calls)


class FakeOrder:
    def __init__(self, oid, status, qty, filled_qty, avg=100.0):
        self.id = oid
        self.status = status
        self.qty = qty
        self.filled_qty = filled_qty
        self.filled_avg_price = avg


class FakeTrading:
    """`reads` scripts the ORIGINAL order's successive states; last repeats."""

    def __init__(self, reads=(("new", "10", "0"), ("canceled", "10", "0"))):
        self.reads = list(reads)
        self.submitted = []
        self.cancels = []
        self.n = 0
        self._retry = None

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        k = len(self.submitted)
        # F17 Slice B: broker order ids must be canonical uuids --
        # the protected cancellation refuses anything else, and a
        # real Alpaca order id has always been one.
        oid = str(uuid.uuid4())
        if k > 1:
            self._retry = FakeOrder(
                oid, "new", float(getattr(order_data, "qty", 0) or 0), 0.0)
        order = FakeOrder(oid, "new", getattr(order_data, "qty", 0), 0.0)
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    def get_order_by_id(self, oid):
        if self._retry is not None and oid == self._retry.id:
            return self._retry
        self.n += 1
        st = self.reads[min(self.n - 1, len(self.reads) - 1)]
        return FakeOrder(oid, st[0], st[1], st[2])

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)


class FakePosition:
    def __init__(self, qty):
        self.qty = qty


class FakeClient:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    def __init__(self, trading, position=None):
        self._trading = trading
        self._api_key = "PKTEST"
        self._secret_key = "secret"
        self._position = position

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        # F17-5: broker mutations take the single-attempt path. The fake
        # relays it exactly as it relays `_with_retry`, so these tests keep
        # observing the same seam and assert the same things.
        return fn(*a, **k)

    def _rate_limit(self):
        pass

    def cancel_order(self, order_id):
        """F17 Slice B: the PUBLIC wrapper the protected cancel uses."""
        return self._mutate_once(self._trading.cancel_order_by_id, order_id)

    def lookup_order_by_broker_order_id(self, order_id):
        """
        The exact by-id read, answered from the same scripted state. It
        PEEKS where the fake supports it: this is a different endpoint from
        `get_order_by_id`, so it must not advance a script written for that
        one.
        """
        from core.alpaca_client import (BrokerOrderLookupResult,
                                        OrderLookupOutcome)
        canonical = str(order_id)
        try:
            peek = getattr(self._trading, "peek_order", None)
            order = (peek(order_id) if peek is not None
                     else self._trading.get_order_by_id(order_id))
        except Exception as exc:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.INCONCLUSIVE,
                broker_order_id=canonical,
                exception_type=type(exc).__name__)
        if order is None:
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.ABSENT,
                broker_order_id=canonical)
        status = getattr(order, "status", None)
        return BrokerOrderLookupResult(
            outcome=OrderLookupOutcome.FOUND,
            broker_order_id=canonical,
            order={"id": canonical,
                   "status": getattr(status, "value", status)})

    def get_position(self, symbol):
        return self._position


class Alerts:
    """Counting alert sink, to prove the CRITICAL escalation actually fires."""

    def __init__(self):
        self.system_errors = []
        self.order_rejected_calls = []

    def system_error(self, message, context=""):
        self.system_errors.append((message, context))

    def order_rejected(self, *a, **k):        # must NEVER be used by B4
        self.order_rejected_calls.append((a, k))


def rules_resolver(symbol):
    return (QuantityRules(symbol, MIN_ORDER_SIZE[symbol], 1e-9)
            if symbol in MIN_ORDER_SIZE else None)


def signal(side="buy", symbol="SPY", entry=100.0,
           bid=_UNSET, ask=_UNSET):
    """
    An approved-BUY-shaped TradeSignal carrying B1/B2 evidence.

    `bid`/`ask` use a sentinel so a test can express ABSENT evidence
    (`ask=None`) distinctly from "use the valid default". The default is a
    narrow 10 bps book centred on `entry`: inside the 100 bps equity bound
    and inside every crypto bound, so no test acquires an incidental spread
    refusal.
    """
    return TradeSignal(
        symbol=symbol, side=side, entry_price=entry,
        stop_loss=entry * 0.9 if side == "buy" else entry * 1.1,
        proposed_weight=0.1,
        bid=(entry * 0.9995 if bid is _UNSET else bid),
        ask=(entry * 1.0005 if ask is _UNSET else ask),
        market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
        regime_asof=FRIDAY, regime_name="low_vol")


def decision(qty=10.0):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def build(*, reads=None, fetcher=_UNSET, position=None, alerts=None,
          resolver=rules_resolver):
    trading = FakeTrading(reads) if reads else FakeTrading()
    client = FakeClient(trading, position=position)
    f = Fetcher() if fetcher is _UNSET else fetcher
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    ex = OrderExecutor(
        client, RiskManager(POLICY_CONFIG), config=EXEC_CONFIG,
        dry_run=False, now_fn=lambda: NOW,
        quote_fetcher=f, alert_manager=alerts,
        quantity_rules_resolver=resolver,
        submission_boundary=boundary,
        mutation_lease_manager=lease_manager,
        cancel_boundary=cancel_bnd,
    )
    return ex, trading, f


def run(*, side="buy", symbol="SPY", entry=100.0, bid=_UNSET, ask=_UNSET,
        qty=10.0, **kw):
    ex, trading, f = build(**kw)
    sig = signal(side=side, symbol=symbol, entry=entry, bid=bid, ask=ask)
    result = ex.submit_order(sig, decision(qty), intent=entry_intent())
    return result, trading, f, sig


def initials(trading):
    return trading.submitted[:1]


def retries(trading):
    return trading.submitted[1:]


_TQ = '"' * 3


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# A. PRICE  (required tests 1-11)
# ===========================================================================

class TestPrice:

    def test_1_equity_initial_limit_is_exactly_signal_ask(self):
        result, t, _, sig = run(entry=100.0)
        assert len(initials(t)) == 1
        assert initials(t)[0].limit_price == sig.ask
        assert result.order_record.limit_price == sig.ask

    @pytest.mark.parametrize("symbol", ["BTC/USD", "ETH/USD", "SOL/USD"])
    def test_2_crypto_initial_limit_is_exactly_signal_ask(self, symbol):
        result, t, _, sig = run(symbol=symbol, entry=100.0, qty=1.0)
        assert initials(t)[0].limit_price == sig.ask

    def test_3_spy_shaped_ask_preserved(self):
        _, t, _, _ = run(symbol="SPY", entry=760.0, bid=767.13, ask=767.19)
        assert initials(t)[0].limit_price == 767.19

    def test_4_meta_shaped_ask_preserved(self):
        """META, one of the three names the OLD rule under-priced."""
        _, t, _, _ = run(symbol="META", entry=615.765,
                         bid=615.58, ask=617.78)
        assert initials(t)[0].limit_price == 617.78
        # The old rule would have priced this 1.40 BELOW the offer.
        assert round(615.765 * 1.001, 2) == 616.38 < 617.78

    def test_5_amd_shaped_ask_preserved(self):
        """AMD failed 8 of 8 measured samples under the old rule."""
        _, t, _, _ = run(symbol="AMD", entry=507.83, bid=507.38, ask=510.00)
        assert initials(t)[0].limit_price == 510.00
        assert round(507.83 * 1.001, 2) == 508.34 < 510.00

    def test_6_sol_three_decimal_ask_preserved_exactly(self):
        """
        The regression case. `round(103.534, 2) == 103.53`, which is BELOW
        the offer -- the limit could not execute against the very ask that
        was just validated.
        """
        _, t, _, _ = run(symbol="SOL/USD", entry=103.9735,
                         bid=103.500, ask=103.534, qty=1.0)
        assert initials(t)[0].limit_price == 103.534
        assert float(initials(t)[0].limit_price) != 103.53
        assert round(103.534, 2) < 103.534

    def test_7_btc_three_decimal_ask_preserved_exactly(self):
        """A real ask observed 2026-09-08: round(,2) drops 0.001."""
        _, t, _, _ = run(symbol="BTC/USD", entry=78576.89,
                         bid=78575.882, ask=78586.271, qty=1.0)
        assert initials(t)[0].limit_price == 78586.271
        assert round(78586.271, 2) == 78586.27 < 78586.271

    def test_8_price_follows_the_quote_not_entry_price(self):
        """entry_price is 100.0 and the ask is 250.5."""
        _, t, _, _ = run(entry=100.0, bid=249.5, ask=250.5)
        assert initials(t)[0].limit_price == 250.5

    def test_9_no_offset_is_applied_to_the_ask(self):
        _, t, _, _ = run(entry=100.0, bid=99.95, ask=100.05)
        assert initials(t)[0].limit_price == 100.05
        assert float(initials(t)[0].limit_price) != pytest.approx(
            100.05 * 1.001, abs=1e-9)
        assert float(initials(t)[0].limit_price) != 100.1

    def test_10_no_rounding_or_quantization_on_the_buy_path(self):
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        for forbidden in ("round(", "ceil", "floor", "quantize", "Decimal",
                          "price_increment", "min_trade_increment",
                          "tick_size", "get_asset"):
            assert forbidden not in code, f"{forbidden} on the BUY price path"

    def test_11_offset_absent_from_the_buy_evidence_helper(self):
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        for forbidden in ("_offset_pct", "entry_price", "slippage",
                          "* (1.0 +", "* (1 +", "_compute_limit_price"):
            assert forbidden not in code, f"{forbidden} in the BUY price"

    def test_11b_price_is_the_attribute_not_a_derived_float(self):
        """
        An int ask stays an int: proof that the returned value is
        `signal.ask` itself rather than the product of any arithmetic.
        """
        _, t, _, _ = run(entry=100.0, bid=99, ask=101)
        assert initials(t)[0].limit_price == 101
        ex, _, _ = build()
        price, refusal = ex._initial_buy_limit_from_evidence(
            signal(bid=99, ask=101))
        assert refusal is None
        assert price == 101 and isinstance(price, int)


# ===========================================================================
# B. FAIL CLOSED  (required tests 12-26)
# ===========================================================================

class TestFailClosed:

    def _refused(self, result, trading, reason):
        assert trading.submitted == [], "an order reached the broker"
        assert trading.cancels == []
        assert result.success is False
        assert result.order_record.status is OrderStatus.FAILED
        assert reason in result.message
        assert reason in (result.order_record.error or "")
        return result

    def test_12_missing_ask_attribute_refuses(self):
        """A signal-shaped object with no `ask` at all."""
        ex, t, _ = build()

        class NoAsk:
            symbol = "SPY"
            side = "buy"
            entry_price = 100.0
            stop_loss = 90.0
            proposed_weight = 0.1
            bid = 99.95
            market_data_asof = FRIDAY
            regime_asof = FRIDAY
            regime_name = "low_vol"
            confidence = 0.8

        result = ex.submit_order(NoAsk(), decision(), intent=entry_intent())
        self._refused(result, t, "quote_evidence_missing")

    def test_13_ask_none_refuses(self):
        result, t, _, _ = run(ask=None)
        self._refused(result, t, "quote_evidence_missing")

    def test_14_ask_zero_refuses(self):
        """`LimitOrderRequest(limit_price=0.0)` constructs, so we must."""
        result, t, _, _ = run(bid=99.95, ask=0.0)
        self._refused(result, t, "quote_evidence_invalid")

    def test_15_ask_negative_refuses(self):
        result, t, _, _ = run(bid=99.95, ask=-1.0)
        self._refused(result, t, "quote_evidence_invalid")

    def test_16_ask_nan_refuses(self):
        result, t, _, _ = run(bid=99.95, ask=float("nan"))
        self._refused(result, t, "quote_evidence_invalid")

    @pytest.mark.parametrize("bad", [float("inf"), float("-inf")])
    def test_17_ask_infinite_refuses(self, bad):
        result, t, _, _ = run(bid=99.95, ask=bad)
        self._refused(result, t, "quote_evidence_invalid")

    def test_18_ask_string_refuses_without_coercion(self):
        """
        `float("100.05")` succeeds, so a coercion-first check would ADMIT
        this. The same gap reached review in B3c's assess_quantity.
        """
        result, t, _, _ = run(bid=99.95, ask="100.05")
        self._refused(result, t, "quote_evidence_invalid")

    def test_18b_ask_bool_refuses(self):
        """bool is an int subclass: True would price the order at $1.00."""
        result, t, _, _ = run(bid=99.95, ask=True)
        self._refused(result, t, "quote_evidence_invalid")

    def test_19_bid_none_refuses(self):
        result, t, _, _ = run(bid=None, ask=100.05)
        self._refused(result, t, "quote_evidence_missing")

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_20_bid_non_positive_refuses(self, bad):
        result, t, _, _ = run(bid=bad, ask=100.05)
        self._refused(result, t, "quote_evidence_invalid")

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"),
                                     float("-inf")])
    def test_21_bid_not_finite_refuses(self, bad):
        result, t, _, _ = run(bid=bad, ask=100.05)
        self._refused(result, t, "quote_evidence_invalid")

    def test_22_bid_string_refuses(self):
        result, t, _, _ = run(bid="99.95", ask=100.05)
        self._refused(result, t, "quote_evidence_invalid")

    def test_23_crossed_book_refuses(self):
        result, t, _, _ = run(bid=100.10, ask=100.05)
        self._refused(result, t, "quote_evidence_crossed")

    def test_23b_locked_book_is_accepted(self):
        """bid == ask is LOCKED, not crossed. B1 permits it, so B4 must."""
        _, t, _, _ = run(bid=100.05, ask=100.05)
        assert initials(t)[0].limit_price == 100.05

    def test_23c_untouched_default_reports_missing_not_invalid(self):
        """
        bid == ask == 0.0 is the fingerprint of a BUY that never passed B2
        (`_signal_to_trade_signal` sets both to 0.0 and B2 overwrites both or
        neither). Reported as MISSING because the operator question is "why
        did this skip the gate?", not "what corrupted this?".
        """
        result, t, _, _ = run(bid=0.0, ask=0.0)
        self._refused(result, t, "quote_evidence_missing")

    def test_24_every_refusal_produces_a_failed_record_with_no_price(self):
        for bid, ask in ((99.95, None), (99.95, 0.0), (99.95, float("nan")),
                         (99.95, "x"), (None, 100.05), (0.0, 100.05),
                         (100.10, 100.05), (0.0, 0.0)):
            result, t, _, _ = run(bid=bid, ask=ask)
            assert t.submitted == []
            assert result.order_record.status is OrderStatus.FAILED
            assert result.order_record.limit_price is None, (bid, ask)
            assert result.order_record.filled_qty == 0.0
            assert result.order_record.alpaca_order_id is None
            # The record is retained for diagnosis.
            assert result.trade_id in result.order_record.trade_id or True
            assert result.order_record.trade_id == result.trade_id

    def test_25_no_fallback_to_entry_price_or_offset(self):
        """
        entry_price is 450.0, so a fallback would price at 450.0 or 450.45.
        Neither may ever reach the broker.
        """
        for bid, ask in ((99.95, None), (99.95, 0.0), (100.10, 100.05),
                         (0.0, 0.0), (99.95, "450.45")):
            result, t, _, _ = run(entry=450.0, bid=bid, ask=ask)
            assert t.submitted == []
            for req in t.submitted:                     # vacuous by design
                assert req.limit_price not in (450.0, 450.45)
            assert result.order_record.limit_price is None

    def test_25b_no_market_order_fallback_on_refusal(self):
        result, t, _, _ = run(bid=99.95, ask=0.0)
        assert t.submitted == []
        assert not any(isinstance(r, MarketOrderRequest)
                       for r in t.submitted)

    def test_25c_refusal_does_not_fetch_a_replacement_quote(self):
        """
        A broken invariant must not be papered over with a fresh quote: that
        would hide a B2 regression permanently.
        """
        result, t, f, _ = run(bid=99.95, ask=0.0)
        assert f.count == 0
        assert t.submitted == []

    def test_26_refusal_logs_critical_and_alerts(self, caplog):
        alerts = Alerts()
        with caplog.at_level("CRITICAL"):
            result, t, _, _ = run(bid=99.95, ask=0.0, alerts=alerts)
        assert t.submitted == []
        text = caplog.text
        assert "[EXECUTION INCIDENT]" in text
        assert "[QUOTE EVIDENCE]" in text
        assert "quote_evidence_invalid" in text
        assert any(r.levelname == "CRITICAL" for r in caplog.records)
        assert len(alerts.system_errors) == 1
        assert "SPY" in alerts.system_errors[0][1]

    def test_26b_refusal_never_touches_the_b2b_rejection_counter(self):
        """
        `order_rejected` is B2b's DECISION-TIME counter, WARNING and gated on
        three consecutive occurrences. Feeding an internal invariant
        violation into it would delay the alert and make one count mean two
        different things.
        """
        alerts = Alerts()
        for bid, ask in ((99.95, 0.0), (None, 100.05), (100.10, 100.05)):
            run(bid=bid, ask=ask, alerts=alerts)
        assert alerts.order_rejected_calls == []
        assert len(alerts.system_errors) == 3

    def test_26c_missing_alert_manager_does_not_break_the_refusal(self):
        result, t, _, _ = run(bid=99.95, ask=0.0, alerts=None)
        assert t.submitted == []
        assert result.order_record.status is OrderStatus.FAILED

    def test_26d_check_order_is_pinned_structure_before_crossed(self):
        """
        A NaN bid with a smaller ask is BOTH unusable and 'crossed' by naive
        comparison. The structural fault is the one an operator must act on,
        so finiteness must be judged first.
        """
        result, t, _, _ = run(bid=float("nan"), ask=1.0)
        assert "quote_evidence_invalid" in result.message
        assert "crossed" not in result.message
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        assert code.index("isnan") < code.index("ask_f < bid_f")


# ===========================================================================
# C. SELL PRESERVATION  (required tests 27-30)
# ===========================================================================

class TestSellPreservation:

    def test_27_sell_initial_price_is_still_bar_derived(self):
        _, t, _, _ = run(side="sell", entry=450.0,
                         position=FakePosition("50"))
        assert float(initials(t)[0].limit_price) == round(450.0 * 0.999, 2)
        assert float(initials(t)[0].limit_price) == 449.55

    def test_28_sell_with_zero_evidence_still_submits(self):
        """
        SELL bypasses B2 by design, so bid/ask are legitimately 0.0/0.0.
        Refusing here would let a missing quote block an exit.
        """
        result, t, _, sig = run(side="sell", entry=450.0, bid=0.0, ask=0.0,
                                position=FakePosition("50"))
        assert sig.bid == 0.0 and sig.ask == 0.0
        assert len(initials(t)) == 1
        assert float(initials(t)[0].limit_price) == 449.55

    def test_28b_sell_with_crossed_or_nan_evidence_still_submits(self):
        for bid, ask in ((100.10, 100.05), (float("nan"), float("nan")),
                         (None, None), (-1.0, -2.0)):
            _, t, _, _ = run(side="sell", entry=450.0, bid=bid, ask=ask,
                             position=FakePosition("50"))
            assert len(initials(t)) == 1, (bid, ask)

    def test_29_sell_performs_zero_quote_fetches_on_the_initial_path(self):
        """
        The retry is allowed a quote; the INITIAL SELL must not need one. A
        zero-timeout config here would let the retry fire, so this asserts
        the initial submission happened with the fetcher untouched.
        """
        ex, t, f = build(reads=[("filled", "10", "10")])
        ex.submit_order(signal(side="sell", entry=450.0), decision(),
            intent=entry_intent())
        assert len(initials(t)) == 1
        assert f.count == 0

    def test_30_sell_with_a_raising_quote_fetcher_still_submits(self):
        result, t, f, _ = run(side="sell", entry=450.0,
                              position=FakePosition("50"),
                              fetcher=Fetcher(raises=RuntimeError("feed")))
        assert len(initials(t)) == 1
        assert float(initials(t)[0].limit_price) == 449.55

    def test_30b_sell_side_never_calls_the_buy_evidence_helper(self):
        code = _code_only(OrderExecutor.submit_order)
        i = code.index("_initial_buy_limit_from_evidence")
        j = code.index("_compute_limit_price")
        # The BUY helper sits in the BUY branch, the offset call in the else.
        assert "alpaca_OrderSide.BUY" in code[:i]
        assert i < j, "SELL pricing must be the else-branch"


# ===========================================================================
# D. BOUNDARIES  (required tests 31-45)
# ===========================================================================

class TestBoundaries:

    def test_31_offset_still_prices_production_sells(self):
        code = _code_only(_read("config/settings.yaml"))
        assert "limit_order_offset_pct" in code
        _, t, _, _ = run(side="sell", entry=200.0,
                         position=FakePosition("50"))
        assert float(initials(t)[0].limit_price) == round(200.0 * 0.999, 2)

    def test_32_offset_still_prices_the_bracket_path(self):
        """
        REWRITTEN (F17 legacy-submission containment). The bracket route is
        retired and prices nothing: its body refuses before any pricing,
        quote or identity work. The offset pricer itself is retained and
        still pinned by test_33; the bracket route must not quietly adopt
        the B2 evidence pricer either.
        """
        code = _code_only(OrderExecutor.submit_bracket_order)
        assert "raise LegacySubmissionRefused(" in code
        assert "_compute_limit_price" not in code
        assert "_initial_buy_limit_from_evidence" not in code

    def test_33_compute_limit_price_retains_both_branches(self):
        code = _code_only(OrderExecutor._compute_limit_price)
        assert "current_price * (1.0 + self._offset_pct)" in code
        assert "current_price * (1.0 - self._offset_pct)" in code
        ex, _, _ = build()
        assert ex._compute_limit_price(100.0, "buy") == 100.1
        assert ex._compute_limit_price(100.0, "sell") == 99.9

    def test_34_b2_fetches_exactly_one_quote_per_approved_buy(self):
        """
        End-to-end through the REAL RiskManager: one fetch for the whole
        decision, and the executor adds none for the initial order.
        """
        calls = []

        def fetch(sym):
            calls.append(sym)
            return quote(sym, bid=99.95, ask=100.05)

        rm = RiskManager(POLICY_CONFIG, quote_fetcher=fetch,
                         now_fn=lambda: NOW)
        sig = signal(bid=0.0, ask=0.0)
        portfolio = PortfolioState(equity=100_000.0, buying_power=100_000.0,
                                   positions={}, sector_exposure={})
        dec = rm.validate_signal(sig, portfolio)
        assert dec.approved, dec.message
        assert len(calls) == 1

        sized = repr(float(dec.adjusted_size))
        ex, t, f = build(reads=[("filled", sized, sized)])
        ex.submit_order(sig, dec, intent=entry_intent())
        assert len(calls) == 1, "the executor re-fetched the B2 quote"
        assert f.count == 0
        assert initials(t)[0].limit_price == 100.05

    def test_35_executor_adds_no_initial_buy_quote_fetch(self):
        ex, t, f = build(reads=[("filled", "10", "10")])
        ex.submit_order(signal(), decision(), intent=entry_intent())
        assert len(initials(t)) == 1
        assert f.count == 0, "the initial BUY fetched a quote"

    def test_35b_no_second_quote_call_in_the_buy_pricing_helper(self):
        code = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        for forbidden in ("_quote_fetcher", "get_latest_quote",
                          "assert_quote_usable", "check_spread"):
            assert forbidden not in code, f"{forbidden} in initial pricing"

    def test_36_retry_fetches_exactly_one_new_quote(self):
        _, t, f, _ = run(reads=[("new", "10", "0"), ("canceled", "10", "0")],
                         fetcher=Fetcher(quote(bid=249.5, ask=250.5)))
        assert len(retries(t)) == 1
        assert f.count == 1

    def test_37_retry_price_is_the_new_ask_not_signal_ask(self):
        """
        THE KEY ANTI-REGRESSION. B4 makes `signal.ask` a live input for the
        first time; the retry must keep ignoring it. After a timeout and a
        confirmed cancellation the decision-time quote is dead evidence.
        """
        _, t, _, sig = run(entry=100.0, bid=99.95, ask=100.05,
                           reads=[("new", "10", "0"),
                                  ("canceled", "10", "0")],
                           fetcher=Fetcher(quote(bid=249.5, ask=250.5)))
        assert initials(t)[0].limit_price == 100.05 == sig.ask
        assert float(retries(t)[0].limit_price) == 250.5
        assert float(retries(t)[0].limit_price) != sig.ask

    def test_37b_retry_source_never_reads_signal_ask(self):
        for method in (OrderExecutor._submit_bounded_retry,
                       OrderExecutor._submit_market_retry):
            code = _code_only(method)
            assert "signal.ask" not in code, method.__name__
            assert "signal.bid" not in code, method.__name__
            assert "_initial_buy_limit_from_evidence" not in code
        assert "verdict.ask" in _code_only(
            OrderExecutor._submit_bounded_retry)

    def test_38_b3a_partial_fill_retries_the_remainder_only(self):
        _, t, _, _ = run(reads=[("partially_filled", "10", "4"),
                                ("canceled", "10", "4")],
                         fetcher=Fetcher(quote(bid=99.95, ask=100.05)))
        assert float(retries(t)[0].qty) == 6.0

    def test_39_b3a_unconfirmed_cancellation_blocks_the_retry(self):
        _, t, _, _ = run(reads=[("new", "10", "0"), ("new", "10", "0")])
        assert retries(t) == []

    def test_40_b3a_late_full_fill_blocks_the_retry(self):
        result, t, _, _ = run(reads=[("partially_filled", "10", "4"),
                                     ("filled", "10", "10")])
        assert retries(t) == []
        assert result.order_record.filled_qty == 10.0

    def test_41_b3c_sub_minimum_crypto_buy_submits_nothing(self):
        result, t, _, _ = run(symbol="SOL/USD", entry=100.0,
                              qty=MIN_ORDER_SIZE["SOL/USD"] * 0.5)
        assert t.submitted == []
        assert "quantity_below_minimum" in result.message

    def test_41b_b4_pricing_precedes_b3c_quantity_admissibility(self):
        """
        Broken evidence is reported as an evidence fault even when the
        quantity is ALSO inadmissible: the invariant violation is the fault
        an operator must act on.
        """
        result, t, _, _ = run(symbol="SOL/USD", entry=100.0, ask=0.0,
                              qty=MIN_ORDER_SIZE["SOL/USD"] * 0.5)
        assert t.submitted == []
        assert "quote_evidence_invalid" in result.message
        code = _code_only(OrderExecutor.submit_order)
        assert (code.index("_initial_buy_limit_from_evidence")
                < code.index("_crypto_quantity_refusal"))

    def test_42_total_submissions_never_exceed_two(self):
        for reads in ([("new", "10", "0"), ("canceled", "10", "0")],
                      [("partially_filled", "10", "4"),
                       ("canceled", "10", "4")],
                      [("filled", "10", "10")],
                      [("new", "10", "0"), ("new", "10", "0")]):
            _, t, _, _ = run(reads=reads,
                             fetcher=Fetcher(quote(bid=99.95, ask=100.05)))
            assert len(t.submitted) <= 2, reads

    def test_43_bracket_order_pricing_is_unchanged(self):
        """INVERTED (F17 legacy-submission containment): nothing is priced
        or submitted -- the retired bracket route refuses at entry."""
        from core.order_executor import LegacySubmissionRefused
        ex, t, _ = build(reads=[("filled", "10", "10")])
        sig = signal(entry=100.0, bid=99.95, ask=100.05)
        with pytest.raises(LegacySubmissionRefused):
            ex.submit_bracket_order(sig, decision())
        assert t.submitted == []

    def test_44_trade_signal_quote_asof_remains_absent(self):
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names
        assert {"bid", "ask"} <= names
        code = _code_only(_read("core/order_executor.py"))
        assert "signal.quote_asof" not in code
        helper = _code_only(OrderExecutor._initial_buy_limit_from_evidence)
        # Specific identifiers only. A bare "age" substring matches the word
        # "passage" inside a refusal message -- the same over-broad-token
        # mistake that has produced false failures throughout this series.
        for forbidden in ("quote_asof", "max_age", "_now_fn", "isfresh",
                          "Timedelta", "timedelta", "datetime.now"):
            assert forbidden not in helper, f"{forbidden}: no age re-check"

    def test_45_no_live_network(self):
        with pytest.raises(AssertionError):
            socket.socket().connect(("127.0.0.1", 9))


# ===========================================================================
# E. END-TO-END  (required tests 46-47)
# ===========================================================================

class TestEndToEnd:

    def _rm(self, bid, ask):
        return RiskManager(
            POLICY_CONFIG, now_fn=lambda: NOW,
            quote_fetcher=lambda s: quote(s, bid=bid, ask=ask))

    def _portfolio(self):
        return PortfolioState(equity=100_000.0, buying_power=100_000.0,
                              positions={}, sector_exposure={})

    def test_46_real_approved_buy_always_carries_usable_evidence(self):
        """
        The invariant B4 RELIES on, asserted rather than assumed: a BUY
        approved by the real validate_signal has bid > 0, ask > 0,
        ask >= bid.
        """
        # Every pair must be inside the 100 bps equity bound, or B2 refuses
        # for spread reasons and proves nothing about evidence attachment.
        # (0.01, 0.02) was 6666 bps -- bad test data, not a code fault.
        for bid, ask in ((99.95, 100.05), (767.13, 767.19),
                         (100.05, 100.05), (615.58, 617.78)):
            sig = signal(bid=0.0, ask=0.0)
            dec = self._rm(bid, ask).validate_signal(sig, self._portfolio())
            assert dec.approved, dec.message
            assert sig.bid > 0 and sig.ask > 0
            assert sig.ask >= sig.bid
            assert (sig.bid, sig.ask) == (bid, ask)

    def test_46b_refused_buy_leaves_evidence_untouched(self):
        """A crossed quote is refused by B2, and nothing is written."""
        sig = signal(bid=0.0, ask=0.0)
        dec = self._rm(100.10, 100.05).validate_signal(sig,
                                                       self._portfolio())
        assert not dec.approved
        assert sig.bid == 0.0 and sig.ask == 0.0
        # And that untouched signal fails closed at the executor.
        ex, t, _ = build()
        result = ex.submit_order(sig, decision(), intent=entry_intent())
        assert t.submitted == []
        assert "quote_evidence_missing" in result.message

    def test_47_the_evidence_risk_manager_wrote_is_what_prices_the_order(
            self):
        """
        One object, one quote, end to end: the exact ask RiskManager stored
        is the exact limit price the broker receives.
        """
        sig = signal(bid=0.0, ask=0.0, symbol="SOL/USD", entry=103.9735)
        rm = RiskManager(
            POLICY_CONFIG, now_fn=lambda: NOW,
            quote_fetcher=lambda s: quote(s, bid=103.500, ask=103.534))
        dec = rm.validate_signal(sig, self._portfolio())
        assert dec.approved, dec.message
        assert sig.ask == 103.534

        ex, t, f = build(reads=[("filled", "1", "1")])
        ex.submit_order(sig, RiskDecision(
            approved=True, reason=RejectionReason.APPROVED,
            adjusted_size=1.0, cb_status=CircuitBreakerStatus.CLEAR),
            intent=entry_intent(),
        )
        assert initials(t)[0].limit_price == 103.534 == sig.ask
        assert f.count == 0
        assert isinstance(initials(t)[0], LimitOrderRequest)
        assert initials(t)[0].side == AlpacaSide.BUY


# ===========================================================================
# F. SCOPE BOUNDARIES
# ===========================================================================

class TestCorrelationRemainsB5:
    """
    B4 deliberately did not touch correlation; R2-B5 then fixed the
    self-comparison defect this class was written to hold open.

    FLIPPED BY R2-B5. `check_correlation("SPY", ["SPY"])` returned "reject"
    before B5 -- correlation 1.0 against itself -- and now returns "ok",
    with zero bar fetches. Full coverage lives in
    tests/test_correlation_exclusion.py; what remains here is the
    B4-boundary assertion that correlation code stays out of the executor,
    plus a record of what B5 did and did NOT solve.

    R2-B6 REMAINS OPEN, and crypto correlation is NOT solved:

      * CRYPTO SYMBOL MISMATCH -- the broker's positions endpoint reports
        crypto slash-free ("BTCUSD") while signals and market data use
        "BTC/USD", so exact-string self-exclusion does not cover crypto, and
        `_is_crypto("BTCUSD")` is False so such a holding routes to the
        equity bars endpoint and is silently skipped.
      * DATE-AWARE RETURN ALIGNMENT -- `.values` discards the DatetimeIndex,
        so series align by POSITION; crypto's 65 daily bars span ~64
        calendar days against an equity's ~95.
    """

    def test_self_comparison_is_fixed_by_b5(self):
        bars = pd.DataFrame(
            {"close": [100.0 + i + (i % 3) for i in range(70)]},
            index=pd.date_range("2026-06-01", periods=70, freq="D", tz="UTC"))

        fetches = []

        class MD:
            def get_latest_bars(self, symbol, n, timeframe="1Day"):
                fetches.append(symbol)
                return bars

        rm = RiskManager(POLICY_CONFIG, market_data=MD())
        assert rm.check_correlation("SPY", ["SPY"]) == "ok"
        assert fetches == [], "an excluded candidate must cost zero fetches"

    def test_crypto_symbol_mismatch_remains_b6(self):
        """Asserted OPEN so B5 cannot be mistaken for solving crypto."""
        from core.market_data import MarketData
        assert MarketData._is_crypto("BTC/USD") is True
        assert MarketData._is_crypto("BTCUSD") is False
        assert "BTC/USD" != "BTCUSD"

    def test_b4_does_not_touch_the_correlation_path(self):
        code = _code_only(_read("core/order_executor.py"))
        for forbidden in ("check_correlation", "corr_reject", "corrcoef"):
            assert forbidden not in code

    def test_b6_is_recorded_as_the_next_step(self):
        arch = _read("docs/ARCHITECTURE.md")
        assert "R2-B5" in arch, "B5 must be recorded as complete"
        assert "R2-B6" in arch, "the remaining work must be recorded"
        assert "correlation" in arch.lower()


class TestOutOfScopeSurfacesUntouched:

    @pytest.mark.parametrize("name", ["submit_market_order",
                                      "submit_limit_order",
                                      "execute_rebalance",
                                      "submit_bracket_order"])
    def test_other_submission_methods_do_not_use_buy_evidence(self, name):
        code = _code_only(getattr(OrderExecutor, name))
        assert "_initial_buy_limit_from_evidence" not in code

    def test_thresholds_unchanged(self):
        rm = RiskManager(POLICY_CONFIG)
        assert rm.quote_age_bounds() == (15.0, 300.0)
        policy = rm._spread_policy
        assert policy.equity_max_bps == 100.0
        assert policy.max_bps_for("SOL/USD", is_crypto=True) == 25.0

    def test_offset_config_key_not_renamed(self):
        assert "limit_order_offset_pct" in _read("config/settings.yaml")
        ex, _, _ = build()
        assert ex._offset_pct == 0.001
