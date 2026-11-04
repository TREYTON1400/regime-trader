"""
tests/test_bounded_retry.py -- R2-B3b bounded BUY retry.

Offline only. Every broker interaction goes through an in-process fake and
every quote is fabricated; the autouse guard hard-fails any socket, and
`time.sleep` is collapsed.

WHAT B3b CLOSES. After R2-B3a, a timed-out BUY was retried with the CORRECT
quantity but still as an UNPRICED MarketOrderRequest -- it crossed the book
at whatever price it found, and the decision-time quote R2-B2 had validated
was by then superseded with nothing in its place. B3b replaces that with:

    reconciled remaining quantity
      -> ONE fresh execution-time quote
      -> R2-B1 structural + freshness validation
      -> R2-B2 spread assessment (via RiskManager)
      -> LimitOrderRequest at the validated ask, VERBATIM

SELL is untouched: still an unpriced market retry, because it reduces
exposure and failing to exit is worse than slippage.

THE PRICE RULE, and why this file pins it so hard. `retry_limit = ask` with
no rounding is not laziness. The precision audit measured that
`round(ask, 2)` moves 34 of 165 observed crypto asks BELOW the ask -- worst
case SOL 103.534 -> 103.53, 0.39 bps short -- which would leave the limit
unable to execute against the very offer that was just validated. Alpaca
reports a 1e-09 crypto price increment and equity quotes were never observed
beyond 2 decimals, so the venue's own ask is already a valid price. The
regression cases below are real asks observed on 2026-09-08.

STILL DEFERRED: crypto `min_order_size`. See
TestDeferredCryptoMinimumOrderSize -- it asserts the gap EXISTS, so it
cannot be mistaken for enforcement.
"""

import inspect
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

from core.data_freshness import StaleMarketDataError
from core.market_data import Quote
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderRecord,
    OrderStatus,
)
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    RiskManager,
    TradeSignal,
)
from core.order_intent import IntentKind
from tests.conftest import entry_intent, mutation_capabilities, protected_capabilities, retry_intent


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
# Fixed instants and fakes
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
#: Last COMPLETED NYSE session before NOW -- A3 refuses an in-progress one.
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")
#: Crypto provenance is judged by a 26-HOUR age bound rather than NYSE
#: sessions, so Friday's equity close is stale for a crypto signal. A3 would
#: refuse it before the retry ever reached a quote.
CRYPTO_BAR = pd.Timestamp(NOW) - pd.Timedelta(hours=1)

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


def quote(symbol="SPY", bid=99.95, ask=100.05, age_seconds=1.0,
          asof=_UNSET):
    """
    A structurally valid, fresh, 10 bps execution-time Quote.

    `asof` uses a sentinel rather than None so a test can express ABSENT
    provenance (`asof=None`) distinctly from "use the default age".
    """
    if asof is _UNSET:
        asof = pd.Timestamp(NOW) - pd.Timedelta(seconds=age_seconds)
    try:
        mid = (ask + bid) / 2.0
        spread = ask - bid
    except TypeError:
        mid = spread = float("nan")
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=spread,
                 spread_pct=float("nan"), quote_asof=asof)


class Fetcher:
    """Counting execution-time quote fetcher."""

    def __init__(self, q=None, raises=None, returns_none=False):
        self.calls = []
        self._q = q
        self._raises = raises
        self._none = returns_none

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        if self._none:
            return None
        if callable(self._q):
            return self._q(symbol)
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

    def __init__(self, reads=(("new", "10", "0"), ("canceled", "10", "0")),
                 *, submit_raises_on=None, retry_status="new"):
        self.reads = list(reads)
        self.submit_raises_on = submit_raises_on
        self.retry_status = retry_status
        self.submitted = []
        self.cancels = []
        self.n = 0
        self._retry = None

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        k = len(self.submitted)
        if self.submit_raises_on == k:
            raise RuntimeError("broker rejected the order")
        # F17 Slice B: broker order ids must be canonical uuids --
        # the protected cancellation refuses anything else, and a
        # real Alpaca order id has always been one.
        oid = str(uuid.uuid4())
        if k > 1:
            q = float(getattr(order_data, "qty", 0) or 0)
            self._retry = FakeOrder(
                oid, self.retry_status, q,
                q if self.retry_status == "filled" else 0.0)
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
        self._api_key = "PKTESTONLY"
        self._secret_key = "not-real"
        self._position = position
        self.position_calls = 0

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _mutate_once(self, fn, *a, **k):
        # F17-5: broker mutations take the single-attempt path. The fake
        # relays it exactly as it relays `_with_retry`, so these tests keep
        # observing the same seam and assert the same things.
        return fn(*a, **k)

    def _rate_limit(self):
        pass
    # ------------------------------------------------------------------
    # F17 Slice B. The two client surfaces the protected cancellation uses.
    # ------------------------------------------------------------------
    def cancel_order(self, order_id):
        """The PUBLIC wrapper, relaying exactly as the real client does."""
        return self._mutate_once(self._trading.cancel_order_by_id, order_id)

    def lookup_order_by_broker_order_id(self, order_id):
        """
        The exact by-id read, answered from the same scripted broker state
        the rest of this fake serves. Built here rather than stubbed so the
        adapter under test does real work: a real outcome enum, a real
        shaped dict, and the canonical id the read was ISSUED for.
        """
        from core.alpaca_client import (BrokerOrderLookupResult,
                                        OrderLookupOutcome)
        canonical = str(order_id)
        try:
            # PEEK, NOT CONSUME. This is a different endpoint from the one
            # `_read_order` uses, so it must not advance a script written
            # for that one -- otherwise the protected path's extra read
            # would silently shift every scripted state by one.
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
        self.position_calls += 1
        return self._position


class FakeAlerts:
    def __init__(self):
        self.calls = []

    def system_error(self, error, context="", traceback_str=""):
        self.calls.append(str(error))


#: Venue minimums measured read-only on 2026-09-08. FIXTURES ONLY -- the
#: production rule is always metadata-derived (see core/quantity_policy.py).
MEASURED_MINIMUMS = {"BTC/USD": 1.2593e-05, "ETH/USD": 4.00272e-04,
                     "SOL/USD": 9.594166e-03}


class RulesResolver:
    """Counting venue quantity-rules resolver (R2-B3c)."""

    def __init__(self, minimums=None, raises=None, returns_none=False):
        self.calls = []
        self._min = MEASURED_MINIMUMS if minimums is None else minimums
        self._raises = raises
        self._none = returns_none

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        if self._none:
            return None
        m = self._min.get(symbol)
        if m is None:
            return None
        from core.quantity_policy import QuantityRules
        return QuantityRules(symbol=symbol, min_order_size=m,
                             min_trade_increment=1e-09)

    @property
    def count(self):
        return len(self.calls)


_MISSING = object()


def executor(trading=None, *, fetcher=_MISSING, risk_manager=_MISSING,
             position=None, dry_run=False, alerts=None,
             retry_as_market=True, now=NOW, rules=_MISSING):
    trading = trading if trading is not None else FakeTrading()
    client = FakeClient(trading, position=position)
    if fetcher is _MISSING:
        fetcher = Fetcher()
    if risk_manager is _MISSING:
        risk_manager = RiskManager(POLICY_CONFIG)
    if rules is _MISSING:
        # R2-B3c: a crypto BUY now needs venue quantity rules. Defaults to a
        # working resolver so B3b's price and policy tests still exercise a
        # real retry.
        rules = RulesResolver()
    cfg = {"broker": dict(EXEC_CONFIG["broker"],
                          retry_as_market=retry_as_market)}
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    ex = OrderExecutor(client, risk_manager, config=cfg, dry_run=dry_run,
                       now_fn=lambda: now,
                       alert_manager=alerts if alerts is not None
                       else FakeAlerts(),
                       quote_fetcher=fetcher,
                       quantity_rules_resolver=rules,
                       submission_boundary=boundary,
                       mutation_lease_manager=lease_manager,
                       cancel_boundary=cancel_bnd)
    ex._test_rules = rules
    return ex, trading, client, fetcher


def signal(side="buy", symbol="SPY", entry=100.0, bid=None, ask=None):
    # market_data_asof follows the symbol's asset class; regime_asof is
    # ALWAYS an equity daily observation, even for crypto, because the
    # regime comes from the equity HMM.
    return TradeSignal(
        symbol=symbol, side=side, entry_price=entry,
        stop_loss=entry * 0.9 if side == "buy" else entry * 1.1,
        proposed_weight=0.1,
        bid=bid if bid is not None else entry * 0.9995,
        ask=ask if ask is not None else entry * 1.0005,
        market_data_asof=(CRYPTO_BAR if "/" in symbol else FRIDAY),
        regime_asof=FRIDAY, regime_name="low_vol")


def decision(qty=10.0):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def run(**kw):
    side = kw.pop("side", "buy")
    symbol = kw.pop("symbol", "SPY")
    entry = kw.pop("entry", 100.0)
    qty = kw.pop("qty", 10.0)
    ex, t, c, f = executor(**kw)
    result = ex.submit_order(signal(side=side, symbol=symbol, entry=entry),
                             decision(qty),
        intent=entry_intent(),
    )
    return result, t, c, f


def retries(t):
    return t.submitted[1:]


_TQ = '"""'


def _code_only(src):
    src = (src if isinstance(src, str) else inspect.getsource(src))
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


def _record(order_type="limit"):
    return OrderRecord(
        trade_id="t1", symbol="SPY", side="buy", order_type=order_type,
        qty=10.0, limit_price=100.1, stop_loss=90.0, take_profit=None,
        submitted_at=NOW, filled_at=None, filled_qty=0.0,
        filled_avg_price=0.0, status=OrderStatus.SUBMITTED,
        alpaca_order_id="11111111-2222-4333-8444-555555555555", regime_at_entry="low_vol",
        confidence_at_entry=0.9, risk_decision_id="rd1")


# ===========================================================================
# A. ORDER TYPE  (1-4)
# ===========================================================================

class TestOrderType:

    def test_01_buy_retry_submits_a_limit_order(self):
        _, t, _, _ = run()
        assert len(retries(t)) == 1
        assert isinstance(retries(t)[0], LimitOrderRequest)
        assert retries(t)[0].limit_price is not None

    def test_02_buy_retry_never_submits_a_market_order(self):
        """The whole point of B3b. Checked across every retry-reachable
        outcome, not just the happy path."""
        for reads in (
            [("new", "10", "0"), ("canceled", "10", "0")],
            [("partially_filled", "10", "4"), ("canceled", "10", "4")],
            [("new", "10", "0"), ("expired", "10", "0")],
        ):
            _, t, _, _ = run(trading=FakeTrading(reads))
            for req in retries(t):
                assert not isinstance(req, MarketOrderRequest), reads

    def test_03_market_retry_refuses_a_buy_side(self):
        """A future caller must not be able to route new exposure through an
        unpriced order."""
        ex, t, _, _ = executor()
        res = ex._submit_market_retry(signal(), _record(), 10.0,
                                      AlpacaSide.BUY, "t1",
            intent=retry_intent("t1", IntentKind.MARKET_RETRY),
        )
        assert res.success is False
        assert "SELL-only" in res.message
        assert t.submitted == [], "no order reached the broker"

    def test_04_sell_retry_still_submits_a_market_order(self):
        _, t, _, _ = run(side="sell", position=FakePosition("10"))
        assert len(retries(t)) == 1
        assert isinstance(retries(t)[0], MarketOrderRequest)
        assert getattr(retries(t)[0], "limit_price", None) is None


# ===========================================================================
# B. QUOTE FETCH  (5-8)
# ===========================================================================

class TestQuoteFetch:

    def test_05_bounded_retry_fetches_exactly_one_quote(self):
        _, t, _, f = run()
        assert f.count == 1
        assert f.calls == ["SPY"]

    def test_06_sell_retry_fetches_zero_quotes(self):
        _, t, _, f = run(side="sell", position=FakePosition("10"))
        assert f.count == 0, "a reduction must not touch the quote feed"
        assert len(retries(t)) == 1

    def test_07_fetch_happens_only_after_reconciliation_succeeds(self):
        """
        Ordering: quantity and cancellation are settled BEFORE a market-data
        call is spent. A doomed retry must never fetch.
        """
        bounded = _code_only(OrderExecutor.submit_order)
        assert bounded.index("_reconcile_for_retry") < \
            bounded.index("_submit_bounded_retry")

    @pytest.mark.parametrize("reads,label", [
        ([("filled", "10", "10")], "already filled"),
        ([("new", "10", "0")] * 3, "cancel unconfirmed"),
        ([("partially_filled", "10", "10"), ("filled", "10", "10")],
         "late full fill"),
    ])
    def test_08_no_quote_fetch_when_no_retry_is_owed(self, reads, label):
        _, t, _, f = run(trading=FakeTrading(reads))
        assert retries(t) == [], label
        assert f.count == 0, f"{label} must not spend a quote fetch"


# ===========================================================================
# C. VALIDATION  (9-18)
# ===========================================================================

class TestValidation:

    def test_09_valid_fresh_narrow_quote_permits_the_retry(self):
        result, t, _, _ = run()
        assert len(retries(t)) == 1
        assert float(retries(t)[0].limit_price) == 100.05

    @pytest.mark.parametrize("kw,label", [
        (dict(fetcher=Fetcher(raises=RuntimeError("feed down"))), "raises"),
        (dict(fetcher=Fetcher(raises=ConnectionError("socket"))), "conn"),
        (dict(fetcher=Fetcher(returns_none=True)), "None"),
        (dict(fetcher=None), "no fetcher injected"),
    ])
    def test_10_11_unavailable_quote_refuses(self, kw, label):
        result, t, _, _ = run(**kw)
        assert retries(t) == [], label
        assert "quote_unavailable" in result.message

    @pytest.mark.parametrize("bid,ask,label", [
        (0.0, 100.05, "zero bid"),
        (99.95, 0.0, "zero ask"),
        (float("nan"), 100.05, "nan"),
        (99.95, float("inf"), "inf"),
        (-1.0, 100.05, "negative"),
    ])
    def test_12_invalid_quote_refuses(self, bid, ask, label):
        result, t, _, _ = run(fetcher=Fetcher(quote(bid=bid, ask=ask)))
        assert retries(t) == [], label
        assert "quote_invalid" in result.message

    def test_13_crossed_quote_refuses(self):
        result, t, _, _ = run(fetcher=Fetcher(quote(bid=101.0, ask=100.0)))
        assert retries(t) == []
        assert "quote_invalid" in result.message

    @pytest.mark.parametrize("asof", [
        None, pd.NaT,
        pd.Timestamp("2026-09-14 17:29:59"),                 # naive
        pd.Timestamp(NOW) + pd.Timedelta(minutes=10),        # future
    ])
    def test_13b_bad_provenance_refuses(self, asof):
        result, t, _, _ = run(fetcher=Fetcher(quote(asof=asof)))
        assert retries(t) == []
        assert "quote_invalid" in result.message

    def test_14_stale_quote_refuses(self):
        result, t, _, _ = run(fetcher=Fetcher(quote(age_seconds=30.0)))
        assert retries(t) == []
        assert "quote_stale" in result.message

    def test_15_wide_quote_refuses(self):
        result, t, _, _ = run(fetcher=Fetcher(quote(bid=90.0, ask=110.0)))
        assert retries(t) == []
        assert "spread_too_wide" in result.message

    def test_16_missing_threshold_refuses(self):
        result, t, _, _ = run(risk_manager=RiskManager({"risk": {}}))
        assert retries(t) == []
        assert "spread_threshold_missing" in result.message

    def test_16b_absent_risk_manager_refuses(self):
        result, t, _, _ = run(risk_manager=None)
        assert retries(t) == []
        assert "spread_threshold_missing" in result.message

    def test_17_crossed_and_wide_reports_the_structural_failure(self):
        """Structure before width -- a crossed book has a NEGATIVE spread and
        `negative <= bound` is True."""
        result, t, _, _ = run(fetcher=Fetcher(quote(bid=110.0, ask=90.0)))
        assert retries(t) == []
        assert "quote_invalid" in result.message
        assert "spread_too_wide" not in result.message

    def test_18_stale_and_wide_reports_the_stale_failure(self):
        result, t, _, _ = run(
            fetcher=Fetcher(quote(bid=90.0, ask=110.0, age_seconds=30.0)))
        assert retries(t) == []
        assert "quote_stale" in result.message

    def test_18b_every_refusal_logs_a_critical_incident(self):
        for kw in (dict(fetcher=Fetcher(returns_none=True)),
                   dict(fetcher=Fetcher(quote(bid=0.0, ask=0.0))),
                   dict(fetcher=Fetcher(quote(age_seconds=30.0))),
                   dict(fetcher=Fetcher(quote(bid=90.0, ask=110.0)))):
            alerts = FakeAlerts()
            run(alerts=alerts, **kw)
            assert alerts.calls, kw


# ===========================================================================
# D. PRICE  (19-30)
#
# The regression cases are REAL asks observed on 2026-09-08.
# ===========================================================================

class TestPrice:

    def test_19_retry_limit_equals_the_validated_ask_exactly(self):
        _, t, _, _ = run(fetcher=Fetcher(quote(bid=99.95, ask=100.05)))
        assert float(retries(t)[0].limit_price) == 100.05

    @pytest.mark.parametrize("symbol,bid,ask,label", [
        ("SOL/USD", 103.400, 103.477, "SOL 3dp (rounds UP under round(,2))"),
        ("SOL/USD", 103.500, 103.534, "SOL 3dp (rounds DOWN under round(,2))"),
        ("BTC/USD", 78440.000, 78458.668, "BTC 3dp"),
        ("ETH/USD", 2482.900, 2483.185, "ETH 3dp (rounds DOWN)"),
        ("SPY", 767.86, 767.89, "equity 2dp"),
        ("META", 617.40, 618.56, "equity 2dp wide-ish"),
        ("MSFT", 493.00, 493.18, "equity mixed dp"),
        ("TSLA", 366.90, 367.00, "equity 0dp ask"),
    ])
    def test_20_24_exact_ask_preserved(self, symbol, bid, ask, label):
        mid = (bid + ask) / 2.0
        _, t, _, _ = run(symbol=symbol, entry=mid,
                         fetcher=Fetcher(quote(symbol=symbol, bid=bid,
                                               ask=ask)))
        assert len(retries(t)) == 1, label
        got = float(retries(t)[0].limit_price)
        assert got == ask, f"{label}: {got} != {ask}"
        assert got >= ask, "a BUY limit must never land below the ask"

    def test_21b_the_measured_regression_would_have_broken_this(self):
        """
        Explicit statement of the precision finding: `round(ask, 2)` moves
        these BELOW the ask, which would make the limit unable to execute
        against the offer that was just validated.
        """
        for ask in (103.534, 2483.185, 78481.242):
            assert round(ask, 2) < ask, f"{ask} is a genuine down-rounder"
        _, t, _, _ = run(symbol="SOL/USD", entry=103.5,
                         fetcher=Fetcher(quote(symbol="SOL/USD", bid=103.50,
                                               ask=103.534)))
        assert float(retries(t)[0].limit_price) == 103.534
        assert float(retries(t)[0].limit_price) != 103.53

    def test_25_26_no_quantization_in_the_retry_path(self):
        """
        No rounding of the PRICE. The method does contain a `%.2f`, but it
        formats the spread for a log line -- so this asserts on the price
        derivation itself rather than on the whole method, which would flag
        that log and pass for the wrong reason.
        """
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "limit_price = verdict.ask" in code
        for forbidden in ("round(", "floor", "ceil", "quantize", "Decimal"):
            assert forbidden not in code, (
                f"{forbidden} in the bounded retry"
            )
        # Between derivation and submission the price is only validated and
        # passed through -- never recomputed. (It is also recorded on the
        # order record, which is storage, not derivation.)
        between = code.split("limit_price = verdict.ask", 1)[1]
        between = between.split("LimitOrderRequest(", 1)[0]
        for forbidden in ("limit_price *", "limit_price +", "limit_price -",
                          "limit_price /", "limit_price = round",
                          "limit_price = verdict"):
            assert forbidden not in between, (
                f"the derived price is modified ({forbidden})"
            )
        # ...and the request receives that exact local.
        assert "limit_price=limit_price" in code

    def test_27_no_price_increment_metadata_dependency(self):
        code = _code_only(_read("core/order_executor.py"))
        for forbidden in ("price_increment", "min_trade_increment",
                          "tick_size", "get_asset", "get_all_assets",
                          "GetAssetsRequest"):
            assert forbidden not in code, f"{forbidden} in the executor"

    def test_28_no_retry_slippage_buffer(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        for forbidden in ("slippage", "_offset_pct", "* (1.0 +", "* (1 +"):
            assert forbidden not in code, f"{forbidden} in the retry price"
        # ...and behaviourally: the limit is the ask, not ask*(1+x).
        _, t, _, _ = run(fetcher=Fetcher(quote(bid=99.95, ask=100.05)))
        assert float(retries(t)[0].limit_price) == 100.05

    def test_29_retry_price_does_not_use_signal_entry_price(self):
        """entry_price is 100.0 and the ask is 250.5 -- the limit must follow
        the QUOTE."""
        _, t, _, _ = run(entry=100.0,
                         fetcher=Fetcher(quote(bid=249.5, ask=250.5)))
        assert float(retries(t)[0].limit_price) == 250.5

    def test_30_retry_price_does_not_reuse_the_original_limit(self):
        """
        FLIPPED BY R2-B4. The initial limit used to be bar-derived (100.1 =
        entry * 1.001); it is now the B2 decision-time ask (100.05). The
        POINT of the test is unchanged and is now sharper: initial and retry
        must price from DIFFERENT evidence. Both are validated asks, but the
        initial one is the DECISION-TIME quote and the retry one is a NEW
        execution-time quote, so a retry that reused signal.ask would return
        100.05 here instead of 250.5.
        """
        _, t, _, _ = run(entry=100.0,
                         fetcher=Fetcher(quote(bid=249.5, ask=250.5)))
        initial = float(t.submitted[0].limit_price)
        assert initial == 100.05, "initial limit is the B2 decision-time ask"
        assert float(retries(t)[0].limit_price) == 250.5
        assert float(retries(t)[0].limit_price) != initial

    def test_30b_derived_price_is_defensively_validated(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "math.isfinite(limit_price)" in code
        assert "limit_price <= 0.0" in code


# ===========================================================================
# E. POLICY  (31-36)
# ===========================================================================

class TestPolicy:

    def test_31_equity_uses_15s_and_100bps(self):
        # 15.0s exactly -> accepted; 15.001 -> stale.
        _, t, _, _ = run(fetcher=Fetcher(quote(age_seconds=15.0)))
        assert len(retries(t)) == 1
        r, t2, _, _ = run(fetcher=Fetcher(quote(age_seconds=15.001)))
        assert retries(t2) == [] and "quote_stale" in r.message
        # exactly 100 bps -> accepted; one step over -> refused.
        _, t3, _, _ = run(fetcher=Fetcher(quote(bid=99.5, ask=100.5)))
        assert len(retries(t3)) == 1
        import math as _m
        r4, t4, _, _ = run(fetcher=Fetcher(
            quote(bid=99.5, ask=_m.nextafter(100.5, _m.inf))))
        assert retries(t4) == [] and "spread_too_wide" in r4.message

    @pytest.mark.parametrize("pair,bound_bid,bound_ask", [
        ("BTC/USD", 999.25, 1000.75),     # exactly 15 bps
        ("ETH/USD", 999.25, 1000.75),     # exactly 15 bps
        ("SOL/USD", 99.875, 100.125),     # exactly 25 bps
    ])
    def test_32_34_crypto_uses_300s_and_its_own_bps(self, pair, bound_bid,
                                                    bound_ask):
        mid = (bound_bid + bound_ask) / 2.0
        # exactly at the bound -> accepted
        _, t, _, _ = run(symbol=pair, entry=mid,
                         fetcher=Fetcher(quote(symbol=pair, bid=bound_bid,
                                               ask=bound_ask)))
        assert len(retries(t)) == 1
        # one representable step over -> refused
        import math as _m
        r, t2, _, _ = run(symbol=pair, entry=mid, fetcher=Fetcher(
            quote(symbol=pair, bid=bound_bid,
                  ask=_m.nextafter(bound_ask, _m.inf))))
        assert retries(t2) == [] and "spread_too_wide" in r.message
        # 30s is stale as equity but fresh as crypto (300s bound)
        _, t3, _, _ = run(symbol=pair, entry=mid, fetcher=Fetcher(
            quote(symbol=pair, bid=bound_bid, ask=bound_ask,
                  age_seconds=30.0)))
        assert len(retries(t3)) == 1

    def test_34b_per_symbol_distinction_is_real_at_retry_time(self):
        """One identical 20 bps book: inside SOL's 25, outside BTC's 15."""
        bid, ask = 499.5, 500.5
        _, sol, _, _ = run(symbol="SOL/USD", entry=500.0,
                           fetcher=Fetcher(quote("SOL/USD", bid, ask)))
        r, btc, _, _ = run(symbol="BTC/USD", entry=500.0,
                           fetcher=Fetcher(quote("BTC/USD", bid, ask)))
        assert len(retries(sol)) == 1
        assert retries(btc) == [] and "spread_too_wide" in r.message

    def test_35_unknown_crypto_pair_refuses(self):
        cfg = {"broker": {"crypto_symbols": ["BTC/USD"]},
               "risk": {"equity_max_spread_bps": 100,
                        "crypto_max_spread_bps": {"BTC/USD": 15},
                        "equity_quote_max_age_seconds": 15,
                        "crypto_quote_max_age_seconds": 300}}
        # DOGE gets known QUANTITY rules so the refusal exercised here is
        # the missing SPREAD threshold, not R2-B3c's admissibility check.
        result, t, _, _ = run(
            symbol="DOGE/USD", entry=0.1,
            risk_manager=RiskManager(cfg),
            rules=RulesResolver({**MEASURED_MINIMUMS, "DOGE/USD": 1.0}),
            fetcher=Fetcher(quote("DOGE/USD", 0.1000, 0.1001)))
        assert retries(t) == []
        assert "spread_threshold_missing" in result.message

    def test_35b_unknown_crypto_pair_also_refuses_on_quantity_rules(self):
        """The other half: no quantity rules for the pair refuses too."""
        result, t, _, _ = run(
            symbol="DOGE/USD", entry=0.1,
            rules=RulesResolver(),          # knows nothing about DOGE
            fetcher=Fetcher(quote("DOGE/USD", 0.1000, 0.1001)))
        assert retries(t) == []
        assert "quantity_rules_unavailable" in result.message

    def test_36_one_quote_drives_freshness_spread_and_price(self):
        """
        A fetcher that would return a DIFFERENT quote on a second call. One
        fetch means the wide first quote decides -- a second fetch could
        launder it.
        """
        seq = [quote(bid=90.0, ask=110.0),          # wide
               quote(bid=99.95, ask=100.05)]        # narrow
        f = Fetcher(q=lambda _s: seq.pop(0))
        result, t, _, _ = run(fetcher=f)
        assert f.count == 1
        assert retries(t) == [] and "spread_too_wide" in result.message
        assert seq, "the second quote must never have been requested"

    def test_36b_the_priced_ask_is_from_the_validated_verdict(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "verdict = assert_quote_usable(" in code
        assert "assessment = risk_manager.check_spread(verdict)" in code
        assert "limit_price = verdict.ask" in code

    def test_36c_policy_is_reused_not_duplicated(self):
        rm = RiskManager(POLICY_CONFIG)
        calls = {"n": 0}
        real = rm.check_spread

        def counting(verdict):
            calls["n"] += 1
            return real(verdict)

        rm.check_spread = counting
        ex, t, _, _ = executor(risk_manager=rm)
        ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        assert calls["n"] == 1, "the retry consults RiskManager exactly once"


# ===========================================================================
# F. RETRY CAP / B3a PRESERVATION  (37-45)
# ===========================================================================

class TestRetryCapAndB3a:

    def test_37_total_submissions_never_exceed_two(self):
        for reads in ([("new", "10", "0"), ("canceled", "10", "0")],
                      [("partially_filled", "10", "4"), ("canceled", "10", "4")],
                      [("new", "10", "0"), ("new", "10", "0")],
                      [("filled", "10", "10")]):
            _, t, _, _ = run(trading=FakeTrading(reads))
            assert len(t.submitted) <= 2, reads

    def test_38_bounded_retry_never_retries(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "self._submit_bounded_retry(" not in code
        assert "self._submit_market_retry(" not in code
        assert "self._reconcile_for_retry(" not in code

    def test_38b_one_retry_cap_is_guarded(self):
        ex, t, _, _ = executor()
        res = ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        rec = res.order_record
        assert rec.order_type == "limit_retry"
        again = ex._submit_bounded_retry(signal(), rec, 10.0, rec.trade_id,
            intent=retry_intent(rec.trade_id, IntentKind.BOUNDED_BUY_RETRY))
        assert again.success is False
        assert "one retry per trade already used" in again.message
        assert len(t.submitted) == 2

    def test_39_partial_initial_fill_retries_only_the_remainder(self):
        _, t, _, _ = run(trading=FakeTrading(
            [("partially_filled", "10", "4"), ("canceled", "10", "4")]))
        assert float(retries(t)[0].qty) == 6.0

    def test_40_late_full_fill_produces_no_bounded_retry(self):
        result, t, _, f = run(trading=FakeTrading(
            [("partially_filled", "10", "4"), ("filled", "10", "10")]))
        assert retries(t) == [] and f.count == 0
        assert result.order_record.filled_qty == 10.0

    def test_41_unconfirmed_cancellation_produces_no_bounded_retry(self):
        result, t, _, f = run(trading=FakeTrading(
            [("new", "10", "0"), ("pending_cancel", "10", "0")]))
        assert retries(t) == [] and f.count == 0
        assert "cancel_unconfirmed_open" in result.message

    def test_42_sell_clamp_remains_intact(self):
        _, t, _, f = run(side="sell", position=FakePosition("5"),
                         trading=FakeTrading(
                             [("partially_filled", "10", "4"),
                              ("canceled", "10", "4")]))
        assert float(retries(t)[0].qty) == 5.0
        assert f.count == 0

    def test_43_record_filled_qty_correct_across_a_bounded_retry_fill(self,
                                                                      monkeypatch):
        """4 on the limit plus 6 on the bounded retry must report 10."""
        t = FakeTrading([("partially_filled", "10", "4"),
                         ("canceled", "10", "4")], retry_status="filled")
        ex, t, _, _ = executor(t)
        calls = {"n": 0}

        def _poll(oid, timeout):
            calls["n"] += 1
            return (OrderStatus.PENDING if calls["n"] == 1
                    else OrderStatus.FILLED)

        monkeypatch.setattr(ex, "_poll_for_fill", _poll)
        res = ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        assert float(retries(t)[0].qty) == 6.0
        assert res.order_record.filled_qty == 10.0

    def test_44_bounded_retry_timeout_stops(self):
        result, t, _, _ = run()
        assert len(t.submitted) == 2
        assert result.success is False
        assert "bounded limit retry not filled" in result.message

    def test_45_bounded_retry_broker_rejection_stops(self):
        result, t, _, _ = run(trading=FakeTrading(submit_raises_on=2))
        assert len(t.submitted) == 2
        assert result.success is False
        assert result.order_record.status is OrderStatus.FAILED


# ===========================================================================
# G. PRESERVATION  (46-54)
# ===========================================================================

class TestPreservation:

    def test_46_b2_decision_gate_unchanged(self):
        import subprocess, pathlib
        root = str(pathlib.Path(__file__).resolve().parent.parent)
        for path in ("core/spread_policy.py", "core/data_freshness.py"):
            out = subprocess.run(
                ["git", "diff", "--name-only", "HEAD", "--", path],
                capture_output=True, text=True, cwd=root)
            assert out.stdout.strip() == "", f"{path} changed in B3b"
        gate = _code_only(RiskManager._quote_and_spread_gate)
        assert "assert_quote_usable" in gate and "check_spread" in gate

    def test_47_a3_still_applies_to_the_buy_retry(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert "_refuse_if_stale_for_new_exposure" in code
        # ...and behaviourally, before any fetch.
        f = Fetcher()
        ex, t, _, _ = executor(fetcher=f)
        stale = signal()
        stale.market_data_asof = pd.Timestamp("2020-01-02 21:00:00+00:00")
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(stale, decision(10.0), intent=entry_intent())
        assert t.submitted == [] and f.count == 0

    def test_47b_a3_precedes_the_quote_fetch(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert code.index("_refuse_if_stale_for_new_exposure") < \
            code.index("self._quote_fetcher(")

    def test_48_compute_limit_price_arithmetic_unchanged(self):
        """
        FLIPPED BY R2-B4, in one half only.

        `_compute_limit_price` itself is UNCHANGED and must stay that way --
        it still prices production SELLs and both sides of the bracket path,
        so both branches and their exact arithmetic are still pinned here.

        What changed is who calls it: the production initial BUY no longer
        does. So the behavioural assertion inverts from "the initial BUY
        limit is entry * 1.001" (100.1) to "the initial BUY limit is the
        validated decision-time ask" (100.05).
        """
        code = _code_only(OrderExecutor._compute_limit_price)
        assert "current_price * (1.0 + self._offset_pct)" in code
        assert "current_price * (1.0 - self._offset_pct)" in code
        for token in ("bid", "ask", "mid", "quote"):
            assert token not in code
        _, t, _, _ = run()
        assert float(t.submitted[0].limit_price) == 100.05

    def test_49_trade_signal_quote_asof_remains_absent(self):
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names
        code = _code_only(_read("core/order_executor.py"))
        assert "signal.quote_asof" not in code
        # The retry quote's own provenance is logged, which is permitted.
        assert "verdict.quote_asof" in code

    def test_50_52_exit_paths_unchanged(self):
        code = _code_only(_read("core/order_executor.py"))
        for name in ("def close_position", "def close_all_positions",
                     "def modify_stop"):
            assert name in code
        for meth in (OrderExecutor.close_position,
                     OrderExecutor.close_all_positions,
                     OrderExecutor.modify_stop):
            src = _code_only(meth)
            assert "_submit_bounded_retry" not in src
            assert "assert_quote_usable" not in src
            assert "check_spread" not in src

    def test_53_evidence_is_injected_never_constructed(self):
        code = _code_only(_read("core/order_executor.py"))
        assert "_quote_fetcher" in code
        for forbidden in ("MarketData(", "AlpacaClient(", "TradingClient",
                          "HistoricalDataClient", "get_latest_quote",
                          "get_stock_latest_quote", "get_crypto_latest_quote",
                          "SpreadPolicy(", "spread_bounds_from_config",
                          "assess_spread"):
            assert forbidden not in code, f"{forbidden} in the executor"
        orc = _code_only(_read("core/orchestrator.py"))
        assert orc.count("quote_fetcher=self.market_data.get_latest_quote") == 2

    def test_54_dry_run_refuses_before_any_broker_contact(self):
        ex, t, _, f = executor(dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex._submit_bounded_retry(signal(), _record(), 10.0, "t1",
                intent=retry_intent("t1", IntentKind.BOUNDED_BUY_RETRY))
        assert t.submitted == [] and t.cancels == [] and f.count == 0

    def test_54b_dry_run_precedes_the_quote_fetch_in_source(self):
        code = _code_only(OrderExecutor._submit_bounded_retry)
        assert code.index("_refuse_if_dry_run") < \
            code.index("self._quote_fetcher(")


# ===========================================================================
# DEFERRED GAP -- crypto minimum order size
#
# NOT enforced. These tests assert the gap EXISTS so it cannot be mistaken
# for completed validation, and so removing the gap forces this file to be
# revisited deliberately.
# ===========================================================================

class TestCryptoMinimumOrderSizeEnforced:
    """
    Was TestDeferredCryptoMinimumOrderSize, which asserted the gap was OPEN.
    R2-B3c closes it: a crypto BUY below the venue minimum is refused before
    submission.

    Venue minimums measured read-only on 2026-09-08 --

        BTC/USD  ~1.2593e-05
        ETH/USD  ~4.00272e-04
        SOL/USD  ~9.594166e-03

    -- appear here and in documentation ONLY. The production rule is always
    resolved from broker metadata; a hardcoded table would diverge from the
    venue the first time a listing changed.

    min_trade_increment remains UNENFORCED. See
    tests/test_quantity_policy.py for why, and for the float trap that makes
    the obvious implementation wrong.
    """

    def test_sub_minimum_sol_remainder_is_now_refused(self):
        """
        The motivating case, inverted. A 0.005 SOL remainder is below the
        ~0.0096 minimum and is now refused before the broker sees it, where
        B3a/B3b would have submitted it.
        """
        remainder = 0.005
        assert remainder < MEASURED_MINIMUMS["SOL/USD"]
        t = FakeTrading([("partially_filled", "0.105", "0.1"),
                         ("canceled", "0.105", "0.1")])
        result, t, _, _ = run(symbol="SOL/USD", entry=100.0, qty=0.105,
                              trading=t,
                              fetcher=Fetcher(quote("SOL/USD", 99.95, 100.05)))
        assert retries(t) == [], "the sub-minimum remainder must not be sent"
        assert "quantity_below_minimum" in result.message

    def test_enforcement_is_metadata_derived_not_hardcoded(self):
        """No production constant may carry a venue minimum."""
        for path in ("core/quantity_policy.py", "core/order_executor.py",
                     "core/orchestrator.py", "core/alpaca_client.py"):
            code = _code_only(_read(path))
            for measured in ("1.2593e-05", "0.000400272", "4.00272e-04",
                             "0.009594166", "9.594166e-03"):
                assert measured not in code, (
                    f"{measured} is hardcoded in {path}; the runtime rule "
                    f"must come from broker metadata"
                )
        # ...and the enforcement really is wired.
        ex = _code_only(_read("core/order_executor.py"))
        assert "_crypto_quantity_refusal" in ex
        assert "assess_quantity" in ex

    def test_min_trade_increment_is_still_not_enforced(self):
        """
        B3c enforces min_order_size only. An increment check would be
        non-binding at 1e-09 and, implemented with floats, would refuse the
        exact broker minimum for BTC and SOL.
        """
        for path in ("core/order_executor.py", "core/quantity_policy.py"):
            code = _code_only(_read(path))
            for forbidden in ("% incr", "% increment", "is_integer()",
                              "min_trade_increment ==", "/ increment"):
                assert forbidden not in code, (
                    f"{forbidden} in {path}: increment enforcement is not "
                    f"part of B3c and must be decimal-safe if ever added"
                )

    def test_the_float_trap_is_recorded(self):
        """
        The reason no increment check exists. Both are exact integers in
        decimal; float disagrees for two of three pairs.
        """
        from decimal import Decimal
        for pair, m in MEASURED_MINIMUMS.items():
            assert (Decimal(str(m)) / Decimal("1e-9")) % 1 == 0, pair
        assert not (1.2593e-05 / 1e-09).is_integer(), "BTC float trap"
        assert not (9.594166e-03 / 1e-09).is_integer(), "SOL float trap"
        assert "float trap" in _read("core/quantity_policy.py").lower()


# ===========================================================================
# POSITIVE CONTROLS
# ===========================================================================

class TestPositiveControls:

    def test_a_clean_fill_needs_no_retry_and_no_quote(self):
        result, t, _, f = run(trading=FakeTrading([("filled", "10", "10")]))
        assert result.success is True
        assert retries(t) == [] and f.count == 0 and t.cancels == []

    def test_the_bounded_retry_is_genuinely_reachable(self):
        _, t, _, f = run()
        assert len(retries(t)) == 1 and f.count == 1

    def test_real_observed_books_all_permit_a_retry(self):
        """Live measurements from 2026-09-08 -- every one is legitimate
        market data and must not be refused."""
        cases = [
            ("SPY", 767.86, 767.89), ("QQQ", 720.28, 720.32),
            ("NVDA", 226.53, 226.55), ("AAPL", 316.12, 316.16),
            ("BTC/USD", 78436.694, 78449.100),
            ("ETH/USD", 2481.172, 2482.000),
            ("SOL/USD", 103.400, 103.477),
        ]
        for sym, bid, ask in cases:
            mid = (bid + ask) / 2.0
            _, t, _, _ = run(symbol=sym, entry=mid,
                             fetcher=Fetcher(quote(sym, bid, ask)))
            assert len(retries(t)) == 1, f"{sym} refused"
            assert float(retries(t)[0].limit_price) == ask


# ===========================================================================
# F17 RC-1: THE BOUNDED RETRY'S UNPROVEN EXITS (B-0..B-6; R3 §5, §8.2.6)
# ===========================================================================

from core.mutation_authority import MutationAuthorityState  # noqa: E402

_SAME = object()


class _RetryVenue:
    """
    An echoing venue for ONE bounded retry, scripting what reads return.

    The retry is ACKNOWLEDGED (id and client order id echoed). Every later
    read -- poll or the single diagnostic read -- is answered by `answer`,
    a callable `(venue, oid) -> order` that may raise, or by a matching
    working order by default.
    """

    def __init__(self, answer=None):
        self.submitted = []
        self.cancels = []
        self.reads = []
        self.cid = None
        self.oid = None
        self.answer = answer

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        self.cid = getattr(order_data, "client_order_id", None)
        self.oid = str(uuid.uuid4())
        order = FakeOrder(self.oid, "new", getattr(order_data, "qty", 0), 0.0)
        order.client_order_id = self.cid
        return order

    def get_order_by_id(self, oid):
        self.reads.append(oid)
        if self.answer is None:
            return self.order()
        return self.answer(self, oid)

    def order(self, status="new", qty="10", filled="0", avg="0", *,
              oid=_SAME, cid=_SAME, **extra):
        order = FakeOrder(self.oid if oid is _SAME else oid, status, qty,
                          filled, avg)
        order.client_order_id = self.cid if cid is _SAME else cid
        for name, value in extra.items():
            setattr(order, name, value)
        return order

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)


class _TradeLog:
    """Counts every call the executor makes on its trade logger."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)


class TestBoundedRetryUnprovenExit:
    """
    EVERY BOUNDED-RETRY RESULT OTHER THAN FILLED IS UNPROVEN.

    PENDING on a timeout, CANCELLED for ANY `_CANCELLED_STATUSES` member --
    including the live `pending_cancel`, `pending_replace`, `replaced`,
    `done_for_day`, `stopped` and `suspended` -- or a value the poll has
    never returned: each revokes mutation authority FIRST (T-3/T-5), then
    makes at most ONE identity-checked diagnostic read whose facts are TEXT
    only, then sets the record PENDING and alerts. Nothing is cancelled,
    resent or finalized; `filled_qty` keeps the prior order's fill; the
    journal intent stays ACKNOWLEDGED. FILLED (a matching read) is the only
    exit unchanged (B-0).
    """

    TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"

    @pytest.fixture
    def rt(self, tmp_path):
        from core.mutation_journal import JournalMode
        from core.mutation_journal_session import open_journal_session
        from core.mutation_runtime import MutationRuntime
        path = tmp_path / "mj" / "paper" / "journal.jsonl"
        session = open_journal_session(
            mode=JournalMode.PAPER, account_id="acct-test-0001",
            base=str(tmp_path), path=str(path), allow_create=True)
        runtime = MutationRuntime(session=session)
        try:
            yield runtime, path
        finally:
            runtime.close()

    def _ex(self, rt, venue, *, alerts=None):
        runtime, _ = rt
        ex = OrderExecutor(
            FakeClient(venue), RiskManager(POLICY_CONFIG),
            config={"broker": dict(EXEC_CONFIG["broker"])},
            now_fn=lambda: NOW,
            alert_manager=alerts if alerts is not None else FakeAlerts(),
            quote_fetcher=Fetcher(),
            quantity_rules_resolver=RulesResolver(),
            submission_boundary=runtime.submission_boundary,
            mutation_lease_manager=runtime.mutation_lease_manager,
            cancel_boundary=runtime.cancel_boundary)
        ex._logger = _TradeLog()
        return ex

    def _retry(self, ex, record=None):
        from core.order_intent import OrderIntent
        return ex._submit_bounded_retry(
            signal(), record if record is not None else _record(), 10.0,
            self.TRADE,
            intent=OrderIntent(self.TRADE, IntentKind.BOUNDED_BUY_RETRY, 1))

    @staticmethod
    def _authority(ex):
        return ex._mutation_lease_manager.authority

    @staticmethod
    def _spy_finalize(ex):
        calls = []
        ex._finalize_fill = lambda *a, **k: calls.append(a)
        return calls

    def _assert_unproven(self, ex, venue, result, record=None):
        from core.order_executor import REVOKE_REASON_RETRY_UNPROVEN
        snap = self._authority(ex).snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_RETRY_UNPROVEN
        assert snap.client_order_id == venue.cid
        assert result.success is False
        assert result.order_record.status is OrderStatus.PENDING
        assert "retry_not_filled:" in result.message
        assert "mutation authority revoked" in result.message
        assert "the order may still be working or filling" in (
            result.message)

    # -- B-1..B-3: every non-filled value ------------------------------------

    @pytest.mark.parametrize("venue_status", [
        None, "canceled", "expired", "rejected", "pending_cancel",
        "pending_replace", "replaced", "done_for_day", "stopped",
        "suspended", "unknown"])
    def test_every_non_filled_poll_value_revokes(self, rt, venue_status):
        alerts = FakeAlerts()
        if venue_status in (None, "unknown"):
            venue = _RetryVenue()
            ex = self._ex(rt, venue, alerts=alerts)
            if venue_status == "unknown":
                sentinel = object()
                ex._poll_for_fill = lambda *a, **k: sentinel
            token = ("retry_not_filled:pending" if venue_status is None
                     else "retry_not_filled:unrecognised")
        else:
            venue = _RetryVenue(lambda v, oid: v.order(status=venue_status))
            ex = self._ex(rt, venue, alerts=alerts)
            ex._timeout = 5
            token = "retry_not_filled:cancelled"

        result = self._retry(ex)

        self._assert_unproven(ex, venue, result)
        assert token in result.message
        assert alerts.calls, "an unproven exit must alert"

    @pytest.mark.parametrize("status", ["canceled", "expired", "rejected"])
    def test_status_is_pending_never_cancelled(self, rt, status):
        venue = _RetryVenue(lambda v, oid: v.order(status=status))
        ex = self._ex(rt, venue)
        ex._timeout = 5
        result = self._retry(ex)
        assert result.order_record.status is OrderStatus.PENDING, status
        assert result.order_record.status not in (
            OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.FAILED)

    def test_diagnostic_read_runs_after_revocation(self, rt):
        states = []

        def answer(venue, oid):
            states.append(self._authority(ex).state)
            return venue.order()
        venue = _RetryVenue(answer)
        ex = self._ex(rt, venue)

        self._retry(ex)

        assert states == [MutationAuthorityState.REVOKED], (
            "the diagnostic read ran before authority was revoked")

    def test_concurrent_submit_during_diagnostic_read_is_refused(self, rt):
        import threading

        from core.mutation_authority import MutationHaltError
        outcome = {}

        def other_thread():
            try:
                ex.submit_order(signal(), decision(), intent=entry_intent())
                outcome["result"] = "sent"
            except MutationHaltError:
                outcome["result"] = "halted"

        def answer(venue, oid):
            outcome["state"] = self._authority(ex).state
            worker = threading.Thread(target=other_thread, daemon=True)
            worker.start()
            worker.join(10)
            outcome["finished"] = not worker.is_alive()
            return venue.order()

        venue = _RetryVenue(answer)
        ex = self._ex(rt, venue)

        self._retry(ex)

        assert outcome["state"] is MutationAuthorityState.REVOKED
        assert outcome["finished"] and outcome["result"] == "halted"
        assert len(venue.submitted) == 1, "a second order reached the venue"

    def test_admitted_lease_completes_across_revocation(self, rt):
        import threading

        from core.mutation_authority import MutationHaltError
        venue = _RetryVenue()
        ex = self._ex(rt, venue)
        manager = ex._mutation_lease_manager
        admitted, go, sent = threading.Event(), threading.Event(), []

        def holder():
            with manager.acquire():
                admitted.set()
                go.wait(10)
                sent.append("holder-send")

        worker = threading.Thread(target=holder, daemon=True)
        real_poll = ex._poll_for_fill

        def poll(oid, timeout):
            worker.start()
            assert admitted.wait(10)
            return real_poll(oid, 0)
        ex._poll_for_fill = poll

        def answer(v, oid):
            assert self._authority(ex).state is (
                MutationAuthorityState.REVOKED)
            go.set()
            worker.join(10)
            return v.order()
        venue.answer = answer

        self._retry(ex)

        assert sent == ["holder-send"], "an admitted lease was undone"
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pass

    # -- the diagnostic read --------------------------------------------------

    def test_diagnostic_identity_mismatch_is_reported_as_class_only(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="filled", filled="10", avg="123.45",
            oid=str(uuid.uuid4())))
        ex = self._ex(rt, venue)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read identity_ID_MISMATCH" in result.message
        for leaked in ("venue reported", "123.45", "filled_qty 10"):
            assert leaked not in result.message, leaked

    def test_diagnostic_cid_mismatch_is_reported_as_class_only(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="filled", filled="10", avg="123.45", cid="someone-else"))
        ex = self._ex(rt, venue)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read identity_CID_MISMATCH" in result.message
        assert "venue reported" not in result.message
        assert "123.45" not in result.message

    def test_partial_snapshot_preserved_in_text_not_accounting(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="partially_filled", qty="10", filled="4", avg="100.02"))
        ex = self._ex(rt, venue)
        finalized = self._spy_finalize(ex)
        record = _record()
        record.filled_qty = 3.0

        result = self._retry(ex, record)

        self._assert_unproven(ex, venue, result)
        assert record.filled_qty == 3.0, "the snapshot wrote accounting"
        assert "retry order reported filled_qty 4 of 10" in result.message
        assert "prior fill 3" in result.message
        assert "venue reported partially_filled" in result.message
        assert finalized == [] and "log_trade" not in ex._logger.calls

    def test_dead_partial_snapshot_never_labelled_cancelled(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="canceled", qty="10", filled="4"))
        ex = self._ex(rt, venue)
        finalized = self._spy_finalize(ex)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert result.order_record.status is OrderStatus.PENDING
        assert "filled_qty 4 of 10" in result.message
        assert "venue reported canceled" in result.message
        assert finalized == []

    def test_late_fill_snapshot_is_text_only_no_finalize(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="filled", qty="10", filled="10", avg="100.05"))
        ex = self._ex(rt, venue)
        finalized = self._spy_finalize(ex)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert "venue reported filled" in result.message
        assert "not accounted" in result.message
        assert finalized == [] and "log_trade" not in ex._logger.calls
        assert result.order_record.filled_qty == 0.0

    def test_one_diagnostic_read_and_no_finalize_or_log_trade(self, rt):
        venue = _RetryVenue()
        ex = self._ex(rt, venue)
        finalized = self._spy_finalize(ex)
        self._retry(ex)
        assert venue.reads == [venue.oid], "exactly one diagnostic read"
        assert finalized == [] and "log_trade" not in ex._logger.calls

    def test_malformed_quantities_reported_unparseable(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="partially_filled", qty=None, filled="abc", avg="nan"))
        ex = self._ex(rt, venue)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert "filled_qty unparseable of not reported" in result.message
        assert "filled_avg_price unparseable" in result.message
        assert "filled_qty 0" not in result.message

    def test_diagnostic_read_exception_reported_class_only(self, rt):
        def answer(v, oid):
            raise RuntimeError("SECRET broker body 0xdeadbeef")
        venue = _RetryVenue(answer)
        ex = self._ex(rt, venue)
        result = self._retry(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read UNREADABLE (RuntimeError)" in result.message
        assert "SECRET" not in result.message

    def test_interrupt_in_diagnostic_read_propagates_after_revocation(
            self, rt):
        interrupt = KeyboardInterrupt()

        def answer(v, oid):
            raise interrupt
        venue = _RetryVenue(answer)
        ex = self._ex(rt, venue)
        record = _record()
        with pytest.raises(KeyboardInterrupt) as raised:
            self._retry(ex, record)
        assert raised.value is interrupt
        assert self._authority(ex).state is MutationAuthorityState.REVOKED
        assert record.status is OrderStatus.SUBMITTED, (
            "no reassuring outcome was recorded on an interrupt")

    # -- one mutation, no resend ---------------------------------------------

    def test_no_cancel_no_resend_one_retry_cap(self, rt):
        from core.mutation_authority import MutationHaltError
        venue = _RetryVenue()
        ex = self._ex(rt, venue)
        cancels = []
        ex._protected_cancel = lambda **k: cancels.append(k)
        record = _record()

        self._retry(ex, record)

        assert venue.cancels == [] and cancels == []
        assert len(venue.submitted) == 1
        assert record.order_type == "limit_retry"
        # A second attempt on the same record is refused -- by the existing
        # one-retry cap (a failed result, before any lease) or, failing
        # that, by the revoked authority. Either way nothing is sent.
        try:
            again = self._retry(ex, record)
        except MutationHaltError:
            again = None
        assert again is None or again.success is False
        assert len(venue.submitted) == 1, "the retry was retried"

    def test_journal_state_stays_acknowledged(self, rt):
        import json
        import pathlib
        _, path = rt
        venue = _RetryVenue()
        ex = self._ex(rt, venue)
        self._retry(ex)
        states = []
        for line in pathlib.Path(path).read_text().splitlines():
            payload = json.loads(line)["payload"]
            if payload.get("record_type") == "prepared":
                states.append("prepared")
            elif payload.get("record_type") == "transition":
                states.append(payload["state"])
        assert states == ["prepared", "acknowledged"]

    def test_filled_poll_unchanged_control(self, rt):
        venue = _RetryVenue(lambda v, oid: v.order(
            status="filled", qty="10", filled="10", avg="100.05"))
        ex = self._ex(rt, venue)
        ex._timeout = 5
        result = self._retry(ex)
        assert result.success is True
        assert result.order_record.status is OrderStatus.FILLED
        assert self._authority(ex).state is MutationAuthorityState.ALLOWED

    # -- R3 test 19: an interrupt in the retry poll (not enumerated in §8.2.6) --

    def test_interrupt_in_retry_poll_revokes_then_propagates(self, rt):
        from core.order_executor import REVOKE_REASON_RETRY_UNPROVEN
        venue = _RetryVenue()
        ex = self._ex(rt, venue)
        interrupt = KeyboardInterrupt()

        def poll(*_a, **_k):
            raise interrupt
        ex._poll_for_fill = poll

        with pytest.raises(KeyboardInterrupt) as raised:
            self._retry(ex)
        assert raised.value is interrupt
        snap = self._authority(ex).snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_RETRY_UNPROVEN
        assert venue.reads == [], "no diagnostics on an interrupt"
