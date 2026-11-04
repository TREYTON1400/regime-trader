"""
tests/test_retry_reconciliation.py -- R2-B3a retry quantity and order state.

Offline only. Every broker interaction goes through a fake trading client
built in-process; no Alpaca client, no socket (the autouse guard enforces
it), and `time.sleep` is collapsed so the 30s poll loop costs nothing.

WHAT B3a FIXES. Before it, `submit_order`'s timeout path did this:

    cancel_order_by_id(id)      # exception swallowed
    record.status = CANCELLED   # asserted, never confirmed
    retry(original_shares)      # the quantity we ASKED for, not what is owed

Three double-fill paths followed, all reproduced in the B3 audit:

  * partial fill retried in full   -- 4 of 10 filled, retry asks 10 -> 14
  * late fill between poll and cancel -- filled 10, retry asks 10   -> 20
  * any cancel exception at all    -- retry proceeded regardless

B3a replaces that with positive reconciliation: the broker's state after a
confirming re-read is the only authority for both "can this order still
fill?" and "how much is still owed?".

WHAT B3a DOES NOT FIX, and this file pins it explicitly rather than letting
it hide: the BUY retry is still an UNPRICED MarketOrderRequest. Quantity is
now correct; price is not bounded. That is R2-B3b. `TestB3bBoundaryStillOpen`
exists so the remaining exposure is visible in the suite instead of only in
a docstring.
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

from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderStatus,
    _TERMINAL_DEAD_STATUSES,
)
from core.risk_manager import (
    CircuitBreakerStatus,
    RejectionReason,
    RiskDecision,
    TradeSignal,
)
from core.order_intent import IntentKind
from core.mutation_authority import MutationAuthorityState, MutationHaltError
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
    # The poll loop sleeps 5s between reads; nothing here depends on real time.
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
#: Last COMPLETED NYSE session before NOW. The A3 backstop refuses an
#: in-progress session, so provenance must name Friday's close.
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")


class FakeOrder:
    def __init__(self, oid, status, qty, filled_qty, avg=100.0):
        self.id = oid
        self.status = status          # plain lowercase string
        self.qty = qty
        self.filled_qty = filled_qty
        self.filled_avg_price = avg


class FakeTrading:
    """
    Scriptable broker. `reads` is the sequence of states returned by
    successive get_order_by_id calls for the ORIGINAL order; the last entry
    repeats. `cancel_raises` and `cancel_effect` model the race.
    """

    def __init__(self, *, reads, cancel_raises=None, cancel_effect=None,
                 read_fails_after=None, submit_raises_on=None):
        self.reads = list(reads)
        self.cancel_raises = cancel_raises
        self.cancel_effect = cancel_effect
        self.read_fails_after = read_fails_after
        self.submit_raises_on = submit_raises_on
        self.submitted = []
        self.cancels = []
        self.read_count = 0
        self._retry_state = None

    # -- submission ----------------------------------------------------
    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        n = len(self.submitted)
        if self.submit_raises_on == n:
            raise RuntimeError("broker rejected the order")
        # F17 Slice B: broker order ids must be canonical uuids --
        # the protected cancellation refuses anything else, and a
        # real Alpaca order id has always been one.
        oid = str(uuid.uuid4())
        if n == 1:
            self.original_id = oid
        else:
            # The retry: unfilled unless a test says otherwise.
            rstatus = getattr(self, "retry_status", "new")
            rqty = float(getattr(order_data, "qty", 0) or 0)
            self._retry_state = FakeOrder(
                oid, rstatus, rqty,
                rqty if rstatus == "filled" else 0.0)
        order = FakeOrder(oid, "new", getattr(order_data, "qty", 0), 0.0)
        # F17-6: a real broker echoes the submitted client_order_id, and
        # SubmissionBoundary requires that echo to record ACKNOWLEDGED.
        order.client_order_id = getattr(order_data, "client_order_id", None)
        return order

    # -- reads ---------------------------------------------------------
    def get_order_by_id(self, oid):
        if self._retry_state is not None and oid == self._retry_state.id:
            return self._retry_state
        self.read_count += 1
        if (self.read_fails_after is not None
                and self.read_count > self.read_fails_after):
            raise RuntimeError("broker unreachable")
        idx = min(self.read_count - 1, len(self.reads) - 1)
        state = self.reads[idx]
        return FakeOrder(oid, state[0], state[1], state[2])

    # -- cancel --------------------------------------------------------
    def peek_order(self, oid):
        """Current scripted state WITHOUT advancing the read counter."""
        # The state the LAST get_order_by_id returned -- the lookup happens
        # immediately after the pre-read, so it observes the same state.
        i = min(max(self.read_count - 1, 0), len(self.reads) - 1)
        st = self.reads[i]
        return FakeOrder(oid, st[0], st[1], st[2])

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)
        if self.cancel_effect is not None:
            # Mutate the scripted tail, modelling a fill that lands during
            # the cancellation attempt.
            self.reads = self.reads[:self.read_count] + [self.cancel_effect]
        if self.cancel_raises is not None:
            raise self.cancel_raises


class FakePosition:
    def __init__(self, qty):
        self.qty = qty


class FakeClient:
    #: F17-6. The protected initial submit refuses unless the client
    #: resolved to PAPER. These suites are offline and paper by
    #: construction, so the fake answers the public accessor directly.
    is_paper = True

    def __init__(self, trading, *, position=None, position_raises=None):
        self._trading = trading
        self._api_key = "PKTESTONLY"
        self._secret_key = "not-real"
        self._position = position
        self._position_raises = position_raises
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
        if self._position_raises is not None:
            raise self._position_raises
        return self._position


class FakeAlerts:
    def __init__(self):
        self.calls = []

    def system_error(self, error, context="", traceback_str=""):
        self.calls.append((str(error), context))


class FakeRiskManager:
    """
    Supplies exactly what the bounded BUY retry needs from RiskManager
    (R2-B3b): the resolved quote-age bounds and the B2 spread policy. Backed
    by the REAL RiskManager so no policy is duplicated in the fake.
    """

    def __init__(self):
        from core.risk_manager import RiskManager
        self._rm = RiskManager({
            "broker": {"crypto_symbols": ["BTC/USD", "ETH/USD", "SOL/USD"]},
            "risk": {"equity_max_spread_bps": 100,
                     "crypto_max_spread_bps": {"BTC/USD": 15, "ETH/USD": 15,
                                               "SOL/USD": 25},
                     "equity_quote_max_age_seconds": 15,
                     "crypto_quote_max_age_seconds": 300},
        })
        self.spread_calls = 0

    def quote_age_bounds(self):
        return self._rm.quote_age_bounds()

    def check_spread(self, verdict):
        self.spread_calls += 1
        return self._rm.check_spread(verdict)


class QuoteFetcher:
    """Counting execution-time quote fetcher for the bounded BUY retry."""

    def __init__(self, quote=None, raises=None, returns_none=False):
        self.calls = []
        self._quote = quote
        self._raises = raises
        self._none = returns_none

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self._raises is not None:
            raise self._raises
        if self._none:
            return None
        if callable(self._quote):
            return self._quote(symbol)
        return self._quote if self._quote is not None else make_quote(symbol)

    @property
    def count(self):
        return len(self.calls)


def make_quote(symbol="SPY", bid=99.95, ask=100.05, age_seconds=1.0):
    """
    A structurally valid, fresh, NARROW execution-time Quote.

    10 bps on a $100 mid -- inside every configured bound (equity 100,
    BTC/ETH 15, SOL 25) so the default never sits near a boundary. An
    earlier default of 99.0/100.0 was 100.5 bps and tripped the equity
    bound, silently turning every B3a retry test into a spread refusal.
    """
    from core.market_data import Quote
    mid = (ask + bid) / 2.0
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=mid, spread=ask - bid,
                 spread_pct=(ask - bid) / mid if mid > 0 else float("nan"),
                 quote_asof=pd.Timestamp(NOW) - pd.Timedelta(
                     seconds=age_seconds))


#: order_timeout_seconds=0 makes `_poll_for_fill` return PENDING without
#: performing a single read, so the scripted `reads` sequence below belongs
#: entirely to reconciliation. With a non-zero timeout the poll loop consumes
#: the script first (sleep is patched, so it spins), and reconciliation would
#: see only the tail state -- which silently skips the cancel step.
CONFIG = {"broker": {"order_timeout_seconds": 0, "retry_as_market": True,
                     "limit_order_offset_pct": 0.001}}


_SENTINEL = object()


def executor(trading, *, position=None, position_raises=None,
             retry_as_market=True, dry_run=False, alerts=None,
             fetcher=_SENTINEL, risk_manager=_SENTINEL):
    """
    R2-B3b: a BUY retry now needs an execution-time quote fetcher and the
    RiskManager that owns the B1/B2 bounds. Both default to working fakes so
    B3a's quantity/order-state tests still exercise a real retry.
    """
    client = FakeClient(trading, position=position,
                        position_raises=position_raises)
    cfg = {"broker": dict(CONFIG["broker"],
                          retry_as_market=retry_as_market)}
    if fetcher is _SENTINEL:
        fetcher = QuoteFetcher()
    if risk_manager is _SENTINEL:
        risk_manager = FakeRiskManager()
    boundary, lease_manager, cancel_bnd = mutation_capabilities()
    ex = OrderExecutor(client, risk_manager, config=cfg, dry_run=dry_run,
                       now_fn=lambda: NOW,
                       alert_manager=alerts if alerts is not None
                       else FakeAlerts(),
                       quote_fetcher=fetcher,
                       submission_boundary=boundary,
                       mutation_lease_manager=lease_manager,
                       cancel_boundary=cancel_bnd)
    ex._test_fetcher = fetcher
    return ex, client


def signal(side="buy", symbol="SPY"):
    return TradeSignal(
        symbol=symbol, side=side, entry_price=100.0,
        stop_loss=90.0 if side == "buy" else 110.0, proposed_weight=0.1,
        bid=99.95, ask=100.05,
        market_data_asof=FRIDAY, regime_asof=FRIDAY, regime_name="low_vol")


def decision(qty=10.0):
    return RiskDecision(approved=True, reason=RejectionReason.APPROVED,
                        adjusted_size=qty,
                        cb_status=CircuitBreakerStatus.CLEAR)


def run(trading, *, side="buy", qty=10.0, **kw):
    ex, client = executor(trading, **kw)
    result = ex.submit_order(signal(side=side), decision(qty),
        intent=entry_intent())
    return result, trading, client


def run_ex(trading, *, side="buy", qty=10.0, **kw):
    """Like `run` but also returns the executor, for fetch-count assertions."""
    ex, client = executor(trading, **kw)
    result = ex.submit_order(signal(side=side), decision(qty),
        intent=entry_intent())
    return result, trading, client, ex


def retries(trading):
    """Every submission after the first."""
    return trading.submitted[1:]


_TQ = '"""'


def _code_only(src):
    src = re.sub(_TQ + ".*?" + _TQ, "", src, flags=re.S)
    src = re.sub("'''.*?'''", "", src, flags=re.S)
    return "\n".join(
        l for l in src.splitlines() if not l.strip().startswith("#"))


def _read(path):
    import pathlib
    return (pathlib.Path(__file__).resolve().parent.parent / path).read_text()


# ===========================================================================
# 1-3  REMAINING QUANTITY
# ===========================================================================

class TestRemainingQuantity:

    def test_01_no_fill_confirmed_cancel_retries_full_remaining(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        result, t, _ = run(t)
        assert len(retries(t)) == 1
        assert float(retries(t)[0].qty) == 10.0
        assert t.cancels, "an open order must be cancelled before retrying"

    def test_02_partial_fill_retries_only_the_remainder(self):
        """
        THE headline B3a fix. Requested 10, filled 4, confirmed cancelled ->
        retry 6. Pre-B3a this asked for 10, producing 14 of an intended 10.
        """
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        result, t, _ = run(t)
        assert len(retries(t)) == 1
        assert float(retries(t)[0].qty) == 6.0, (
            "retry must ask for the remainder, never the original quantity"
        )
        assert result.order_record.filled_qty == 4.0

    def test_03_full_late_fill_submits_no_retry(self):
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("filled", "10", "10")])
        result, t, _ = run(t)
        assert retries(t) == [], "nothing is owed, so nothing may be sent"
        assert result.success is True
        assert result.order_record.filled_qty == 10.0

    def test_12_retry_quantity_ignores_the_captured_local_shares(self):
        """
        The broker is authoritative. Here it reports a smaller order than the
        RiskDecision asked for; the retry must follow the broker, and the
        local `shares` value must not leak into the quantity.
        """
        t = FakeTrading(reads=[("new", "8", "3"), ("canceled", "8", "3")])
        result, t, _ = run(t, qty=8.0)
        assert float(retries(t)[0].qty) == 5.0

    def test_13_fractional_quantities_are_preserved(self):
        """Crypto and fractional equity: no integer rounding anywhere."""
        t = FakeTrading(reads=[("partially_filled", "0.75", "0.25"),
                               ("canceled", "0.75", "0.25")])
        result, t, _ = run(t, qty=0.75)
        assert float(retries(t)[0].qty) == pytest.approx(0.5)
        code = _code_only(inspect.getsource(OrderExecutor._plan_from_remaining))
        assert "int(" not in code and "round(" not in code


# ===========================================================================
# 4-9  ORDER-STATE RECONCILIATION AND THE CANCEL RACE
# ===========================================================================

class TestReconciliation:

    def test_04_cancel_raises_but_broker_says_filled_no_retry(self):
        """
        The late-fill race. Alpaca 422s an already-filled order; that
        exception is NOT proof of failure, and the re-read supersedes it.
        Pre-B3a this produced 20 against an intended 10.
        """
        t = FakeTrading(reads=[("new", "10", "0")],
                        cancel_raises=RuntimeError("422 order already filled"),
                        cancel_effect=("filled", "10", "10"))
        result, t, _ = run(t)
        assert retries(t) == []
        assert result.success is True
        assert result.order_record.filled_qty == 10.0

    def test_05_cancel_raises_and_order_still_open_refuses_and_alerts(self):
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("new", "10", "0")],
                        cancel_raises=RuntimeError("500 server error"))
        result, t, _ = run(t, alerts=alerts)
        assert retries(t) == []
        assert result.success is False
        # F17 SLICE B SHARPENED THIS REASON. A DELETE that raised with no
        # recognisable status is AMBIGUOUS -- the venue may or may not have
        # applied it -- which is strictly more than "still open": mutation
        # authority is revoked too. The refusal is unchanged and the alert
        # is unchanged; only the recorded reason is more specific.
        assert "cancel_ambiguous" in result.message
        assert alerts.calls, "unconfirmed cancellation must alert"
        assert result.order_record.status is not OrderStatus.CANCELLED, (
            "the record must not claim a cancellation that did not happen"
        )

    def test_06_cancel_returns_ok_but_order_still_open_refuses(self):
        """A successful API return is not proof the order cannot fill."""
        t = FakeTrading(reads=[("new", "10", "0"), ("new", "10", "0")])
        result, t, _ = run(t)
        assert retries(t) == []
        assert "cancel_unconfirmed_open" in result.message

    @pytest.mark.parametrize("status", ["pending_cancel", "pending_replace",
                                        "replaced", "suspended", "accepted",
                                        "partially_filled", "stopped",
                                        "done_for_day"])
    def test_06b_non_terminal_statuses_are_not_treated_as_cancelled(self,
                                                                    status):
        """
        `_CANCELLED_STATUSES` (used to stop polling) includes pending_cancel,
        pending_replace, replaced, suspended, stopped and done_for_day --
        none of which mean the order cannot still fill. Treating them as
        terminal is exactly how a retry double-fills.
        """
        assert status not in _TERMINAL_DEAD_STATUSES
        t = FakeTrading(reads=[("new", "10", "0"), (status, "10", "0")])
        result, t, _ = run(t)
        assert retries(t) == [], f"{status} must not authorise a retry"

    def test_07_broker_unreadable_refuses(self):
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("new", "10", "0")], read_fails_after=0)
        result, t, _ = run(t, alerts=alerts)
        assert retries(t) == []
        assert "order_unreadable" in result.message
        assert alerts.calls

    def test_07b_unreadable_after_cancel_refuses(self):
        t = FakeTrading(reads=[("new", "10", "0")], read_fails_after=1)
        result, t, _ = run(t)
        assert retries(t) == []
        assert "cancel_unconfirmed_unreadable" in result.message
        assert t.cancels, "the abandoned order was still cancelled"

    def test_08_filled_exceeding_qty_refuses_and_alerts(self):
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("partially_filled", "10", "12"),
                               ("canceled", "10", "12")])
        result, t, _ = run(t, alerts=alerts)
        assert retries(t) == []
        assert "filled_exceeds_qty" in result.message
        assert alerts.calls
        assert result.order_record.filled_qty == 12.0, (
            "the impossible value is still recorded, not silently dropped"
        )

    @pytest.mark.parametrize("qty,filled", [
        (None, "0"), ("10", None), ("abc", "0"), ("10", "xyz"),
        ("nan", "0"), ("inf", "0"), ("-5", "0"), ("0", "0"), ("10", "-1"),
    ])
    def test_09_malformed_quantities_refuse(self, qty, filled):
        t = FakeTrading(reads=[("new", qty, filled), ("canceled", qty, filled)])
        result, t, _ = run(t)
        assert retries(t) == [], f"qty={qty!r} filled={filled!r} must refuse"

    def test_09b_unusable_quantities_still_cancel_the_open_order(self):
        """
        Cancellation happens BEFORE quantity validation, because abandoning an
        order we have stopped waiting for is unconditionally risk-reducing.
        An unreadable quantity must not leave a live order behind.
        """
        t = FakeTrading(reads=[("new", "abc", "0"), ("canceled", "abc", "0")])
        run(t)
        assert t.cancels, "an abandoned open order must be cancelled"


# ===========================================================================
# 10-11  RECORD ACCURACY
# ===========================================================================

class TestRecordAccuracy:

    def test_10_record_reflects_a_partial_fill(self):
        """
        The partial fill survives into the record. Status is asserted with
        retry DISABLED, because one OrderRecord deliberately represents the
        whole logical trade -- once a retry is submitted, `status` describes
        the retry, not the original order it superseded.
        """
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        result, t, _ = run(t, retry_as_market=False)
        rec = result.order_record
        assert rec.filled_qty == 4.0
        assert rec.status is OrderStatus.CANCELLED, (
            "CANCELLED + filled_qty=4 represents 'terminally cancelled after "
            "a partial fill' exactly; PARTIALLY_FILLED would lose the fact "
            "that it is now dead, which is the safety-relevant half"
        )

    def test_10b_partial_fill_survives_a_retry_in_the_record(self, monkeypatch):
        """
        The retry must ADD to the original partial, not overwrite it.
        Otherwise 4 filled on the limit plus 6 filled on the retry is logged
        as 6, and the trade log under-reports total exposure for the trade.

        `_poll_for_fill` is stubbed to report the retry FILLED: this is about
        the carry-over arithmetic, and at order_timeout_seconds=0 the poll
        performs no reads at all, so the fake cannot otherwise express a
        filled retry.
        """
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        ex, _ = executor(t)
        calls = {"n": 0}

        def _poll(alpaca_id, timeout_seconds):
            calls["n"] += 1
            # First call is the initial limit (times out); second is the retry.
            return (OrderStatus.PENDING if calls["n"] == 1
                    else OrderStatus.FILLED)

        monkeypatch.setattr(ex, "_poll_for_fill", _poll)
        # The retry order reads back as fully filled for its own quantity.
        t.retry_status = "filled"
        result = ex.submit_order(signal(), decision(10.0),
            intent=entry_intent())

        assert float(retries(t)[0].qty) == 6.0
        assert result.order_record.filled_qty == 10.0, (
            "4 on the original plus 6 on the retry is 10, not 6"
        )

    def test_10c_finalize_fill_carries_a_prior_partial(self):
        """Unit-level statement of the same invariant."""
        t = FakeTrading(reads=[("filled", "6", "6")])
        ex, _ = executor(t)
        rec = _dummy_record()
        rec.filled_qty = 4.0
        ex._finalize_fill(rec, "order-1", success=True, message="m",
                          prior_filled=4.0)
        assert rec.filled_qty == 10.0
        # ...and with no prior, it is unchanged behaviour.
        rec2 = _dummy_record()
        ex._finalize_fill(rec2, "order-1", success=True, message="m")
        assert rec2.filled_qty == 6.0

    def test_11_record_reflects_a_late_full_fill(self):
        t = FakeTrading(reads=[("new", "10", "0")],
                        cancel_raises=RuntimeError("422 already filled"),
                        cancel_effect=("filled", "10", "10"))
        result, t, _ = run(t)
        assert result.order_record.filled_qty == 10.0, (
            "pre-B3a this stayed 0.0 and the order log under-reported real "
            "exposure"
        )

    def test_11b_record_never_claims_cancelled_without_confirmation(self):
        for reads in ([("new", "10", "0"), ("new", "10", "0")],
                      [("new", "10", "0"), ("pending_cancel", "10", "0")]):
            t = FakeTrading(reads=reads)
            result, t, _ = run(t)
            assert result.order_record.status is not OrderStatus.CANCELLED

    def test_11c_no_orderstatus_member_was_added(self):
        """The existing enum represented the reality, so it was not widened."""
        assert {s.name for s in OrderStatus} == {
            "PENDING", "SUBMITTED", "PARTIALLY_FILLED", "FILLED",
            "CANCELLED", "EXPIRED", "FAILED"}


# ===========================================================================
# 14-17  SELL OVERSHOOT PROTECTION
# ===========================================================================

class TestSellOvershoot:

    def test_14_sell_retry_clamped_to_the_current_long_position(self):
        """Remaining 6, but only 5 held -> retry 5. Selling 6 would cross
        through zero into a short."""
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        result, t, client = run(t, side="sell", position=FakePosition("5"))
        assert len(retries(t)) == 1
        assert float(retries(t)[0].qty) == 5.0
        # TWO READS SINCE F17-7, AND THE SECOND ONE IS THE SAFETY PROPERTY.
        # The first clamp runs before the retry queues for the mutation lease;
        # the second runs AFTER admission, inside the lease, immediately
        # before the request is built and PREPARED is written. A single read
        # would mean the quantity that gets journaled and sent was decided
        # against a position that another thread may have changed while this
        # retry waited. The clamped value is unchanged -- still 5 -- because
        # the position did not move in this test; what is pinned here is that
        # the revalidation actually happens.
        assert client.position_calls == 2

    def test_14b_sell_retry_uses_remaining_when_position_is_larger(self):
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        result, t, _ = run(t, side="sell", position=FakePosition("100"))
        assert float(retries(t)[0].qty) == 6.0

    @pytest.mark.parametrize("held", ["0", "-3", None, "abc"])
    def test_15_no_sell_retry_without_a_usable_long(self, held):
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        pos = None if held is None else FakePosition(held)
        result, t, _ = run(t, side="sell", position=pos, alerts=alerts)
        assert retries(t) == []
        assert alerts.calls

    def test_16_no_sell_retry_when_position_cannot_be_established(self):
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        result, t, _ = run(t, side="sell", alerts=alerts,
                           position_raises=RuntimeError("API down"))
        assert retries(t) == []
        assert "SELL retry refused" in result.message
        assert alerts.calls

    def test_17_sell_retry_can_never_exceed_the_position(self):
        """Exhaustive over the modelled state: retry qty <= held, always."""
        for order_qty, filled, held in (("10", "0", "10"), ("10", "4", "6"),
                                        ("10", "4", "5"), ("10", "9", "0.5"),
                                        ("1", "0", "0.25")):
            t = FakeTrading(reads=[("partially_filled", order_qty, filled),
                                   ("canceled", order_qty, filled)])
            _, t, _ = run(t, side="sell", position=FakePosition(held))
            if retries(t):
                assert float(retries(t)[0].qty) <= float(held) + 1e-12

    def test_17b_buy_never_consults_the_position(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, client = run(t, side="buy", position=FakePosition("5"))
        assert client.position_calls == 0, (
            "a BUY has no oversell hazard; the clamp is SELL-only"
        )
        assert float(retries(t)[0].qty) == 10.0


# ===========================================================================
# 18-23  RETRY SUBMISSION, CAP, AND FAILURE HANDLING
# ===========================================================================

class TestRetrySubmission:

    def test_18_buy_reaches_a_bounded_limit_retry(self):
        """
        FLIPPED BY R2-B3b. This previously asserted the BUY retry was still
        an unpriced MarketOrderRequest -- it existed to keep that exposure
        visible in the suite. B3b closes it: BUY now submits a
        LimitOrderRequest priced at the validated ask.
        """
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, _ = run(t, side="buy")
        retry = retries(t)[0]
        assert isinstance(retry, LimitOrderRequest)
        assert not isinstance(retry, MarketOrderRequest)
        assert float(retry.limit_price) == 100.05, "the validated ask"

    def test_19_sell_reaches_a_market_order_after_reconciliation(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, _ = run(t, side="sell", position=FakePosition("10"))
        assert isinstance(retries(t)[0], MarketOrderRequest)

    def test_20_total_submissions_never_exceed_two(self):
        for reads in ([("new", "10", "0"), ("canceled", "10", "0")],
                      [("partially_filled", "10", "4"), ("canceled", "10", "4")],
                      [("new", "10", "0"), ("new", "10", "0")],
                      [("filled", "10", "10")]):
            t = FakeTrading(reads=reads)
            _, t, _ = run(t)
            assert len(t.submitted) <= 2, reads

    def test_21_the_retry_never_retries(self):
        """No recursion and no loop: the retry path submits once and stops."""
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        t.retry_status = "new"          # retry also never fills
        _, t, _ = run(t)
        assert len(t.submitted) == 2
        assert len(t.cancels) == 1, "only the original order is cancelled"
        code = _code_only(inspect.getsource(OrderExecutor._submit_market_retry))
        # The `def` line names the method, so check for a CALL, not a mention.
        assert "self._submit_market_retry(" not in code, "no self-recursion"
        assert "self._reconcile_for_retry(" not in code, (
            "no second reconciliation from inside the retry"
        )

    def test_21b_one_retry_cap_is_explicitly_guarded(self):
        """Belt-and-braces: a direct second call on a converted record is
        refused rather than relying on call-site shape."""
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        ex, _ = executor(t)
        result = ex.submit_order(signal(), decision(10.0),
            intent=entry_intent())
        rec = result.order_record
        assert rec.order_type == "limit_retry", (
            "a BUY retry is now a bounded limit order"
        )
        # A direct second bounded retry is refused by the cap...
        again = ex._submit_bounded_retry(signal(), rec, 10.0, rec.trade_id,
            intent=retry_intent(rec.trade_id, IntentKind.BOUNDED_BUY_RETRY))
        assert again.success is False
        assert "one retry per trade already used" in again.message
        # ...and the unpriced market path refuses a BUY outright.
        market = ex._submit_market_retry(signal(), rec, 10.0,
                                         AlpacaSide.BUY, rec.trade_id,
            intent=retry_intent(rec.trade_id, IntentKind.MARKET_RETRY),
        )
        assert market.success is False
        assert "SELL-only" in market.message
        assert len(t.submitted) == 2, "no third submission"

    def test_22_retry_timeout_stops(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        t.retry_status = "new"
        result, t, _ = run(t)
        assert len(t.submitted) == 2
        assert result.success is False

    def test_23_retry_broker_rejection_stops(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")],
                        submit_raises_on=2)
        result, t, _ = run(t)
        assert len(t.submitted) == 2, "attempted once, then stopped"
        assert result.success is False
        assert result.order_record.status is OrderStatus.FAILED

    def test_23b_partial_remainder_abandoned_alerts(self):
        """Exposure differs from intent, so a human must reconcile."""
        alerts = FakeAlerts()
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("new", "10", "4")])   # cancel unconfirmed
        result, t, _ = run(t, alerts=alerts)
        assert retries(t) == []
        assert len(alerts.calls) >= 1
        assert any("partial fill" in c[0] for c in alerts.calls)

    def test_23c_retry_disabled_still_reconciles_and_does_not_retry(self):
        t = FakeTrading(reads=[("partially_filled", "10", "4"),
                               ("canceled", "10", "4")])
        result, t, _ = run(t, retry_as_market=False)
        assert retries(t) == []
        assert result.order_record.filled_qty == 4.0
        assert "market retry disabled" in result.message


# ===========================================================================
# 24  DRY RUN
# ===========================================================================

class TestDryRun:

    def test_24_reconciliation_is_a_gated_mutation_boundary(self):
        """It requests a cancellation, so it carries the dry-run gate."""
        t = FakeTrading(reads=[("new", "10", "0")])
        ex, _ = executor(t, dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex._reconcile_for_retry("order-1", _dummy_record(), 10.0)
        assert t.cancels == []
        assert t.submitted == []

    def test_24b_dry_run_submit_order_reaches_no_broker_call(self):
        t = FakeTrading(reads=[("new", "10", "0")])
        ex, _ = executor(t, dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex.submit_order(signal(), decision(), intent=entry_intent())
        assert t.submitted == [] and t.cancels == [] and t.read_count == 0


def _dummy_record():
    from core.order_executor import OrderRecord
    return OrderRecord(
        trade_id="t1", symbol="SPY", side="buy", order_type="limit", qty=10.0,
        limit_price=100.0, stop_loss=90.0, take_profit=None,
        submitted_at=datetime.now(timezone.utc), filled_at=None,
        filled_qty=0.0, filled_avg_price=0.0, status=OrderStatus.SUBMITTED,
        alpaca_order_id="order-1", regime_at_entry="low_vol",
        confidence_at_entry=0.9, risk_decision_id="rd1")


# ===========================================================================
# 25-30  PRESERVATION
# ===========================================================================

class TestPreservation:

    def test_25_b2_decision_gate_unchanged(self):
        """
        R2-B3b adds ONE narrow read accessor to RiskManager
        (`quote_age_bounds`) so the executor can reuse the bounds it already
        resolved. No policy moved, and spread_policy/data_freshness stay
        byte-identical.
        """
        import subprocess, pathlib
        root = str(pathlib.Path(__file__).resolve().parent.parent)
        for path in ("core/spread_policy.py", "core/data_freshness.py"):
            out = subprocess.run(
                ["git", "diff", "--name-only", "HEAD", "--", path],
                capture_output=True, text=True, cwd=root)
            assert out.stdout.strip() == "", f"{path} changed in B3b"

        from core.risk_manager import RiskManager
        import inspect
        # The decision-time gate itself is untouched...
        gate = _code_only(inspect.getsource(
            RiskManager._quote_and_spread_gate))
        assert "assert_quote_usable" in gate and "check_spread" in gate
        # ...and the addition exposes only the two age bounds.
        acc = _code_only(inspect.getsource(RiskManager.quote_age_bounds))
        assert "_equity_quote_max_age" in acc
        assert "_spread_policy" not in acc, (
            "the accessor must not expose the whole risk configuration"
        )

    def test_26_a3_retry_time_provenance_check_moved_with_the_buy_path(self):
        """
        A3 gates exposure-INCREASING mutations. B3b moved the BUY retry to
        `_submit_bounded_retry`, so the check moved with it; leaving a
        BUY-only branch in the now SELL-only market retry would have been
        dead safety code that looked active.
        """
        bounded = _code_only(
            inspect.getsource(OrderExecutor._submit_bounded_retry))
        assert "_refuse_if_stale_for_new_exposure" in bounded
        market = _code_only(
            inspect.getsource(OrderExecutor._submit_market_retry))
        assert "_refuse_if_stale_for_new_exposure" not in market
        assert "alpaca_OrderSide.SELL" in market, "market retry is SELL-only"

    def test_26b_a3_backstop_still_fires_at_retry_time(self):
        """A stale decision must not reach the retry even now."""
        from core.data_freshness import StaleMarketDataError
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        ex, _ = executor(t)
        stale = signal()
        stale.market_data_asof = pd.Timestamp("2020-01-02 21:00:00+00:00")
        with pytest.raises(StaleMarketDataError):
            ex.submit_order(stale, decision(), intent=entry_intent())
        assert t.submitted == []

    def test_27_compute_limit_price_arithmetic_unchanged(self):
        """
        FLIPPED BY R2-B4 -- see test_48 in tests/test_bounded_retry.py.
        `_compute_limit_price` is untouched and still pinned; the production
        initial BUY simply no longer calls it, so 100.1 becomes 100.05 (the
        validated decision-time ask).
        """
        code = _code_only(inspect.getsource(OrderExecutor._compute_limit_price))
        assert "current_price * (1.0 + self._offset_pct)" in code
        assert "current_price * (1.0 - self._offset_pct)" in code
        for token in ("bid", "ask", "mid", "quote"):
            assert token not in code
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, _ = run(t)
        assert float(t.submitted[0].limit_price) == 100.05   # signal.ask

    def test_28_quote_evidence_is_injected_never_constructed(self):
        """
        B3b gives the executor an execution-time quote -- through an injected
        callable. It must still never build a MarketData, a data client, or a
        second spread policy, and must not name get_latest_quote (the
        Orchestrator does that when injecting).
        """
        code = _code_only(_read("core/order_executor.py"))
        assert "_quote_fetcher" in code
        assert "assert_quote_usable" in code
        for forbidden in ("MarketData(", "AlpacaClient(", "TradingClient",
                          "HistoricalDataClient", "get_latest_quote",
                          "get_stock_latest_quote", "get_crypto_latest_quote",
                          "get_asset", "get_all_assets",
                          "spread_bounds_from_config", "assess_spread",
                          "SpreadPolicy("):
            assert forbidden not in code, f"{forbidden} in the executor"
        # Spread policy is reused as BEHAVIOUR, via RiskManager.
        assert "check_spread(verdict)" in code

    def test_29_trade_signal_quote_asof_still_absent(self):
        names = {f.name for f in fields(TradeSignal)}
        assert "quote_asof" not in names
        assert {"market_data_asof", "regime_asof", "bid", "ask"} <= names

    def test_30_exit_paths_unchanged(self):
        code = _code_only(_read("core/order_executor.py"))
        for name in ("def close_position", "def close_all_positions",
                     "def modify_stop"):
            assert name in code
        # F17 CLOSE-POSITION CONTAINMENT: INVERTED, not deleted.
        # `close_position` was POSITION-based (it read `get_position`); it is
        # now retired and refuses before any read or send, so it can neither
        # oversell nor sell at all. A restored position read or raw send
        # fails here.
        cp = _code_only(inspect.getsource(OrderExecutor.close_position))
        assert "LegacySubmissionRefused" in cp
        assert "get_position" not in cp
        assert "_mutate_once" not in cp
        assert "submit_order(" not in cp
        assert "_reconcile_for_retry" not in cp
        cap = _code_only(inspect.getsource(OrderExecutor.close_all_positions))
        # L2-D2B: retired -- it refuses, and names no broker call at all.
        assert "LegacyLiquidationRefused" in cap
        assert "liquidate_all" not in cap
        assert "_reconcile_for_retry" not in cap
        ms = _code_only(inspect.getsource(OrderExecutor.modify_stop))
        assert "_reconcile_for_retry" not in ms

    def test_30b_execute_rebalance_sell_leg_preservation_intact(self):
        """
        INVERTED (F17 legacy-submission containment): the rebalance route is
        retired and refuses unconditionally; it keeps no leg at all.
        """
        code = _code_only(inspect.getsource(OrderExecutor.execute_rebalance))
        assert "raise LegacySubmissionRefused(" in code
        assert "buys_allowed" not in code and "buys = []" not in code


# ===========================================================================
# B3b BOUNDARY -- STILL OPEN, DELIBERATELY VISIBLE
# ===========================================================================

class TestB3bBoundaryClosed:
    """
    Was TestB3bBoundaryStillOpen. B3b closed it: the BUY retry is now priced.
    These pin the closure so it cannot silently regress to an unpriced order.
    """

    def test_buy_retry_is_priced(self):
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, _ = run(t)
        retry = retries(t)[0]
        assert isinstance(retry, LimitOrderRequest)
        assert retry.limit_price is not None
        assert float(retry.limit_price) > 0

    def test_no_unpriced_buy_path_remains(self):
        src = _read("core/order_executor.py")
        assert "STILL OPEN -- OWNED BY R2-B3b" not in src, (
            "the boundary is closed; the stale marker must be gone"
        )
        market = _code_only(
            inspect.getsource(OrderExecutor._submit_market_retry))
        assert "alpaca_OrderSide.SELL" in market

    def test_equity_quote_bound_is_still_shorter_than_the_timeout(self):
        """
        Still true, and now load-bearing in the other direction: the bounded
        retry RE-FETCHES, so the 15s bound is what forces a fresh quote
        rather than a reused stale one.
        """
        import yaml
        cfg = yaml.safe_load(_read("config/settings.yaml"))
        assert (cfg["risk"]["equity_quote_max_age_seconds"]
                < cfg["broker"]["order_timeout_seconds"])


# ===========================================================================
# POSITIVE CONTROLS
# ===========================================================================

class TestPositiveControls:

    def test_a_clean_fill_needs_no_reconciliation(self):
        t = FakeTrading(reads=[("filled", "10", "10")])
        result, t, _ = run(t)
        assert result.success is True
        assert t.cancels == [] and retries(t) == []

    def test_reconciliation_can_actually_authorise_a_retry(self):
        """Mirror control: the refusals above are not the only outcome."""
        t = FakeTrading(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        _, t, _ = run(t)
        assert len(retries(t)) == 1

    @pytest.mark.parametrize("status", sorted(_TERMINAL_DEAD_STATUSES))
    def test_every_terminal_status_authorises_a_retry(self, status):
        t = FakeTrading(reads=[("new", "10", "0"), (status, "10", "0")])
        _, t, _ = run(t)
        assert len(retries(t)) == 1, f"{status} should permit a retry"

    @pytest.mark.parametrize("status", ["canceled", "expired", "rejected"])
    def test_each_documented_dead_status_authorises_a_retry(self, status):
        """
        FIXED LITERALS. The node above is parametrized over the production
        set and would silently lose a case if one were dropped from it.
        """
        t = FakeTrading(reads=[("new", "10", "0"), (status, "10", "0")])
        _, t, _ = run(t)
        assert len(retries(t)) == 1, f"{status} should permit a retry"


# ===========================================================================
# `stopped` and `done_for_day` are NOT dead
# ===========================================================================

class TestStoppedAndDoneForDayRefuseTheReplacement:
    """
    Alpaca: `stopped` is guaranteed a trade that has not yet occurred;
    `done_for_day` resumes on the next trading day. The timed-out original
    reads the status at the pre-read, the exact lookup and the post-read,
    so it can still execute. The whole submit path must cancel it, refuse
    the replacement, and leave the next cycle unable to submit.
    """

    @pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                             ids=["stopped", "done_for_day"])
    def test_cancel_attempted_and_no_replacement(self, status):
        t = FakeTrading(reads=[(status, "10", "0")])
        result, t, client, ex = run_ex(t)
        assert t.cancels == [t.original_id], "exactly one protected DELETE"
        assert retries(t) == [], f"{status} must not authorise a retry"
        assert "cancel_unconfirmed_open" in result.message
        assert result.order_record.status is not OrderStatus.CANCELLED
        assert (ex._mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    @pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                             ids=["stopped", "done_for_day"])
    def test_the_next_cycle_cannot_submit(self, status):
        """The unresolved target blocks FUTURE mutation, not only this retry."""
        t = FakeTrading(reads=[(status, "10", "0")])
        _, t, _, ex = run_ex(t)
        sent = len(t.submitted)
        with pytest.raises(MutationHaltError):
            ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        assert len(t.submitted) == sent, "no broker submission after revoke"


# ===========================================================================
# F17 RC-1: THE INITIAL POST-ACKNOWLEDGEMENT REGION (R3 §2, §5, §8.2.5)
# and RD-10(a): THE CANCEL PATH REVOKES BEFORE IT REPORTS
# ===========================================================================

class TestInitialRegionContainment:
    """
    ONCE THE INITIAL ORDER IS ACKNOWLEDGED, AN UNFINISHED ASSESSMENT IS AN
    UNPROVEN ORDER.

    Any exception escaping the poll, reconciliation or the FILLED
    finalizations revokes mutation authority through the single-call helper
    and re-raises the ORIGINAL exception unchanged (T-6/T-7, RD-8 a). Reads
    are identity-checked: another order's "filled" can neither end the poll
    nor be finalized (RD-9). A poll value reconciliation does not recognise
    is handed to reconciliation, never treated as FILLED.

    RD-10(a). The four pre-existing cancel-unproven exits -- unreadable
    post-read, unusable quantities, filled > qty, still open -- now revoke
    BEFORE their incident log, whose alert can be synchronous network I/O.
    Every incident those exits report is therefore reported with authority
    already REVOKED.
    """

    class _Clock:
        """`time` for the executor only: monotonic advances on sleep."""

        def __init__(self):
            self.now = 0.0
            self.sleeps = 0

        def monotonic(self):
            return self.now

        def sleep(self, seconds):
            self.sleeps += 1
            self.now += seconds

    @staticmethod
    def _authority(ex):
        return ex._mutation_lease_manager.authority

    @staticmethod
    def _incident_states(ex):
        seen = []
        real = ex._log_execution_incident
        authority = ex._mutation_lease_manager.authority

        def _spy(symbol, detail, *, alert):
            seen.append(authority.state)
            return real(symbol, detail, alert=alert)
        ex._log_execution_incident = _spy
        return seen

    # -- T-6/T-7 -------------------------------------------------------------

    def test_interrupt_in_initial_poll_revokes_then_propagates(self):
        from core.order_executor import REVOKE_REASON_SUBMISSION_UNPROVEN
        exc_type = KeyboardInterrupt
        t = FakeTrading(reads=[("new", "10", "0")])
        ex, _ = executor(t)
        boom = exc_type("operator")

        def _poll(*_a, **_k):
            raise boom
        ex._poll_for_fill = _poll

        with pytest.raises(exc_type) as raised:
            ex.submit_order(signal(), decision(10.0), intent=entry_intent())

        assert raised.value is boom
        snap = self._authority(ex).snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_SUBMISSION_UNPROVEN
        assert snap.client_order_id == t.submitted[0].client_order_id
        assert len(t.submitted) == 1 and t.cancels == []

    def test_systemexit_in_initial_poll_revokes_then_propagates(self):
        t = FakeTrading(reads=[("new", "10", "0")])
        ex, _ = executor(t)
        stop = SystemExit(3)

        def _poll(*_a, **_k):
            raise stop
        ex._poll_for_fill = _poll

        with pytest.raises(SystemExit) as raised:
            ex.submit_order(signal(), decision(10.0), intent=entry_intent())
        assert raised.value is stop
        assert self._authority(ex).state is MutationAuthorityState.REVOKED
        assert len(t.submitted) == 1 and t.cancels == []

    # -- identity on the initial path ------------------------------------------

    def test_post_cancel_read_mismatch_takes_unreadable_branch(self):
        from core.order_executor import REVOKE_REASON_CANCEL_TARGET_UNRESOLVED

        class _Swapped(FakeTrading):
            def get_order_by_id(self, oid):
                order = FakeTrading.get_order_by_id(self, oid)
                if self.read_count >= 2:
                    order.id = str(uuid.uuid4())     # another order
                return order

        t = _Swapped(reads=[("new", "10", "0"), ("canceled", "10", "0")])
        result, t, _, ex = run_ex(t)

        assert t.cancels, "the abandoned order was still cancelled"
        assert "cancel_unconfirmed_unreadable" in result.message
        assert retries(t) == [], "a foreign 'canceled' authorised a retry"
        snap = self._authority(ex).snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_CANCEL_TARGET_UNRESOLVED

    def test_poll_mismatched_filled_never_finalizes(self, monkeypatch):
        import core.order_executor as module

        class _Foreign(FakeTrading):
            def get_order_by_id(self, oid):
                self.read_count += 1
                return FakeOrder(str(uuid.uuid4()), "filled", "10", "10")

        clock = self._Clock()
        monkeypatch.setattr(module, "time", clock)
        t = _Foreign(reads=[("new", "10", "0")])
        ex, _ = executor(t)
        ex._timeout = 5
        finalized = []
        ex._finalize_fill = lambda *a, **k: finalized.append(a)

        result = ex.submit_order(signal(), decision(10.0),
                                 intent=entry_intent())

        assert finalized == [], "another order's fill was finalized"
        assert result.success is False
        assert "identity_ID_MISMATCH" in result.message
        assert result.order_record.filled_qty == 0.0
        assert result.order_record.status is OrderStatus.PENDING
        assert clock.sleeps == 1, "the foreign 'filled' ended the poll"
        assert self._authority(ex).state is MutationAuthorityState.REVOKED
        assert retries(t) == [] and t.cancels == []

    def test_unrecognised_poll_value_is_handled_by_reconcile(self):
        t = FakeTrading(reads=[("filled", "10", "10")])
        ex, _ = executor(t)
        sentinel = object()
        ex._poll_for_fill = lambda *a, **k: sentinel
        reconciled = []
        real = ex._reconcile_for_retry

        def _spy(*a, **k):
            reconciled.append(a[0])
            return real(*a, **k)
        ex._reconcile_for_retry = _spy

        result = ex.submit_order(signal(), decision(10.0),
                                 intent=entry_intent())

        assert len(reconciled) == 1, "an unknown value skipped reconcile"
        assert result.success is True, "the matching read proved the fill"
        assert self._authority(ex).state is MutationAuthorityState.ALLOWED

    # -- RD-10(a): revoke before the incident on the cancel path ----------------

    def _cancel_exit(self, **kw):
        t = FakeTrading(**kw)
        ex, _ = executor(t)
        states = self._incident_states(ex)
        result = ex.submit_order(signal(), decision(10.0),
                                 intent=entry_intent())
        return result, t, ex, states

    def _assert_revoked_before_every_incident(self, result, t, ex, states,
                                              token):
        from core.order_executor import REVOKE_REASON_CANCEL_TARGET_UNRESOLVED
        assert token in result.message
        assert t.cancels, "a cancellation was attempted"
        assert states, "the exit reported an incident"
        assert set(states) == {MutationAuthorityState.REVOKED}, states
        assert self._authority(ex).snapshot().reason == (
            REVOKE_REASON_CANCEL_TARGET_UNRESOLVED)
        assert retries(t) == []

    def test_rd10_unreadable_post_read_revokes_before_incident(self):
        self._assert_revoked_before_every_incident(
            *self._cancel_exit(reads=[("new", "10", "0")],
                               read_fails_after=1),
            "cancel_unconfirmed_unreadable")

    def test_rd10_unusable_quantities_revoke_before_incident(self):
        self._assert_revoked_before_every_incident(
            *self._cancel_exit(reads=[("new", "10", "0"),
                                      ("new", "bad", "0")]),
            "unusable_quantities")

    def test_rd10_filled_exceeds_qty_revokes_before_incident(self):
        self._assert_revoked_before_every_incident(
            *self._cancel_exit(reads=[("new", "10", "0"),
                                      ("new", "10", "11")]),
            "filled_exceeds_qty")

    def test_rd10_still_open_revokes_before_incident(self):
        self._assert_revoked_before_every_incident(
            *self._cancel_exit(reads=[("new", "10", "0"),
                                      ("new", "10", "0")]),
            "cancel_unconfirmed_open")

    def test_rd10_revocation_is_structurally_first(self):
        import ast
        import pathlib
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        recon = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                     and f.name == "_reconcile_for_retry")
        firsts = []
        for node in ast.walk(recon):
            if not isinstance(node, ast.If):
                continue
            if not any(isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute)
                       and n.func.attr == "_revoke_for_unresolved_cancel_target"
                       for n in ast.walk(node)):
                continue
            logs = [n for n in ast.walk(node) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "_log_execution_incident"]
            if not logs or isinstance(node.body[0], ast.Raise):
                continue
            first = node.body[0]
            if (isinstance(first, ast.If)
                    and "target_unproven" in ast.unparse(first.test)
                    and "_revoke_for_unresolved_cancel_target"
                    in ast.unparse(first.body[0])):
                firsts.append(ast.unparse(node.test))
        # The four cancel-unproven exits that both report and revoke.
        assert len(firsts) == 4, firsts
