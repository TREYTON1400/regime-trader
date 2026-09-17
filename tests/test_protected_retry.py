"""
tests/test_protected_retry.py

The two protected PAPER retry submissions (audit F17-7).

WHAT THIS SUITE IS ABOUT. `OrderExecutor.submit_order` could always perform a
SECOND broker mutation after its initial entry send timed out -- a bounded BUY
limit retry or an unpriced market SELL retry -- and until F17-7 that send went
through no boundary, wrote no journal record, held no lease and consulted no
mutation authority. Both now route through the SAME `_protected_submit` core
the initial entry send has used since F17-6, so all three sends share one copy
of the write-before-submit, one-attempt, revoke-on-doubt policy.

REAL PRIMITIVES, REAL JOURNAL, REAL LOCK. Every test here builds an actual
`MutationRuntime` over an actual temporary journal, so the boundary, the permit
registry, the lease manager and the authority are the same objects production
uses. Only the broker, the quote feed, the venue rules and the position read
are doubled -- none of those is a safety primitive for F17, and each is needed
to reach the retry at all.

THE ONE THING THAT IS GENUINELY NEW, not merely moved: the market SELL retry
revalidates its position AFTER it is admitted to the mutation lease and BEFORE
anything durable is written. Its quantity was clamped against a position read
that happened before it queued for that lease, and equity and crypto bars
arrive on separate threads, so the pre-lease number can be arbitrarily stale by
the time the send actually happens. `TestMarketRetryRevalidation` and
`TestLeaseWaitTOCTOU` are the tests that matter most in this file.

WHAT IS STILL NOT PROTECTED. The RECONCILIATION CANCEL inside
`_reconcile_for_retry` remains a direct, unjournaled, unleased broker mutation.
One public `submit_order` can therefore still perform an unprotected cancel
alongside its two protected submits. `TestReconciliationCancelScope` pins that
as explicit debt, and `test_protected_submit.py::test_ps22c` pins it
structurally. **F17 remains OPEN.**
"""
from __future__ import annotations

import ast
import json
import pathlib
import socket
import threading
import time
import uuid
from datetime import datetime, timezone

import pandas as pd
import pytest

from alpaca.trading.enums import OrderSide as AlpacaSide

from core.market_data import Quote
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode
from core.mutation_journal_record import JournalState
from core.mutation_journal_session import open_journal_session
from core.mutation_runtime import MutationRuntime
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    OrderRecord,
    OrderStatus,
    ProtectedSubmissionError,
    RetryPreflightRefusal,
)
from core.order_intent import IntentKind, OrderIntent
from core.submission_permit import SubmissionPermitError

ACCOUNT = "acct-test-0001"
TRADE_ID = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=timezone.utc)
#: Last COMPLETED NYSE session before NOW -- A3 refuses an in-progress one.
FRIDAY = pd.Timestamp("2026-09-11 20:00:00+00:00")


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    def _boom(*args, **kwargs):
        raise AssertionError("this suite must not reach the network")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    monkeypatch.setattr(time, "sleep", lambda *a, **k: None)
    yield


# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------

class _Boom(Exception):
    """An arbitrary transport failure with no HTTP status -> AMBIGUOUS."""


class _Status(Exception):
    """A broker failure carrying an HTTP status code."""

    def __init__(self, status):
        super().__init__("broker returned %s" % status)
        self.status_code = status


class _Order:
    def __init__(self, oid="retry-1", client_order_id=None, qty="10"):
        self.id = oid
        self.client_order_id = client_order_id
        self.status = "new"
        self.qty = qty
        self.filled_qty = "0"
        self.filled_avg_price = "0"


class _Trading:
    """
    A venue double that echoes the identity it was sent, as Alpaca does.

    `submit_order` is scripted by BEHAVIOUR: a callable receiving the request
    that either returns an order or raises. Nothing else about the class
    decides an outcome, so each test states its own.
    """

    def __init__(self, behaviour=None):
        self.submitted = []
        self.cancels = []
        self._behaviour = behaviour or (lambda req: _Order(
            client_order_id=getattr(req, "client_order_id", None),
            qty=getattr(req, "qty", "10")))

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        return self._behaviour(order_data)

    def get_order_by_id(self, oid):
        #: Terminal immediately: fill polling is not what this suite pins,
        #: and a non-terminal read would only add wall-clock.
        return _Order(oid=oid, qty="10")

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)


class _Position:
    def __init__(self, qty):
        self.qty = qty


class _Client:
    """The two facts F17 asks of a client, plus a counting position read."""

    def __init__(self, trading=None, *, is_paper=True, position=None):
        self._trading = trading if trading is not None else _Trading()
        self.is_paper = is_paper
        self.mutate_calls = 0
        self.position_calls = 0
        #: Either a `_Position`/None, or a zero-argument callable returning
        #: one -- the callable form is what the TOCTOU tests use to change
        #: the answer between the pre-lease read and the in-lease read.
        self._position = position

    def _mutate_once(self, fn, *args, **kwargs):
        self.mutate_calls += 1
        return fn(*args, **kwargs)

    def _with_retry(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def _rate_limit(self):
        pass

    def get_position(self, symbol):
        self.position_calls += 1
        if callable(self._position):
            return self._position()
        return self._position

    def account_identity(self):
        return ACCOUNT


class _Assessment:
    def __init__(self, acceptable=True, spread_bps=10.0, max_bps=50.0):
        self.acceptable = acceptable
        self.spread_bps = spread_bps
        self.max_bps = max_bps


class _Risk:
    """Only the two things the bounded retry asks of a risk manager."""

    def __init__(self, assessment=None):
        self._assessment = assessment or _Assessment()

    def quote_age_bounds(self):
        return (15, 300)

    def check_spread(self, verdict):
        return self._assessment


class _Signal:
    def __init__(self, symbol="SPY", side="buy"):
        self.symbol = symbol
        self.side = side
        self.entry_price = 100.0
        self.stop_loss = 95.0
        self.regime_name = "low_vol"
        self.confidence = 0.8
        self.market_data_asof = FRIDAY
        self.regime_asof = FRIDAY


def _quote(symbol="SPY", bid=99.95, ask=100.05, age_seconds=1.0):
    asof = pd.Timestamp(NOW) - pd.Timedelta(seconds=age_seconds)
    return Quote(symbol=symbol, bid=bid, ask=ask, mid=(ask + bid) / 2.0,
                 spread=ask - bid, spread_pct=float("nan"), quote_asof=asof)


class _Fetcher:
    def __init__(self, q=None):
        self.calls = []
        self._q = q

    def __call__(self, symbol):
        self.calls.append(symbol)
        return self._q if self._q is not None else _quote(symbol)


# ---------------------------------------------------------------------------
# Real runtime, real executor
# ---------------------------------------------------------------------------

def _runtime(tmp_path, *, account_id=ACCOUNT):
    path = tmp_path / "mj" / "paper" / "journal.jsonl"
    session = open_journal_session(
        mode=JournalMode.PAPER, account_id=account_id,
        base=str(tmp_path), path=str(path), allow_create=True)
    return MutationRuntime(session=session), path


@pytest.fixture
def runtime(tmp_path):
    rt, path = _runtime(tmp_path)
    try:
        yield rt, path
    finally:
        rt.close()


def _executor(runtime_obj, *, client=None, dry_run=False, fetcher=None,
              risk=None, capabilities=True):
    boundary = runtime_obj.submission_boundary if capabilities else None
    leases = runtime_obj.mutation_lease_manager if capabilities else None
    return OrderExecutor(
        client if client is not None else _Client(),
        risk if risk is not None else _Risk(),
        config={"broker": {"paper_trading": True, "order_timeout_seconds": 0,
                           "retry_as_market": True}},
        dry_run=dry_run,
        now_fn=lambda: NOW,
        quote_fetcher=fetcher if fetcher is not None else _Fetcher(),
        submission_boundary=boundary,
        mutation_lease_manager=leases,
    )


def _record(trade_id=TRADE_ID, order_type="limit", filled_qty=0.0):
    return OrderRecord(
        trade_id=trade_id, symbol="SPY", side="buy", order_type=order_type,
        qty=10.0, limit_price=100.0, stop_loss=95.0, take_profit=None,
        submitted_at=NOW, filled_at=None, filled_qty=filled_qty,
        filled_avg_price=0.0, status=OrderStatus.SUBMITTED,
        alpaca_order_id="o-original", regime_at_entry="low_vol",
        confidence_at_entry=0.8, risk_decision_id="rd-1")


def _retry_intent(kind, trade_id=TRADE_ID):
    return OrderIntent(trade_id, kind, 1)


def _bounded(ex, *, shares=10.0, signal=None, record=None,
             trade_id=TRADE_ID, intent=None):
    return ex._submit_bounded_retry(
        signal if signal is not None else _Signal(),
        record if record is not None else _record(),
        shares, trade_id,
        intent=intent if intent is not None
        else _retry_intent(IntentKind.BOUNDED_BUY_RETRY, trade_id))


def _market(ex, *, shares=10.0, signal=None, record=None, trade_id=TRADE_ID,
            intent=None, side=AlpacaSide.SELL):
    return ex._submit_market_retry(
        signal if signal is not None else _Signal(symbol="SPY", side="sell"),
        record if record is not None else _record(),
        shares, side, trade_id,
        intent=intent if intent is not None
        else _retry_intent(IntentKind.MARKET_RETRY, trade_id))


def _records(path):
    return [json.loads(line)["payload"]
            for line in pathlib.Path(path).read_text().splitlines()]


def _states(path):
    """
    The journal's state sequence, in file order.

    A PREPARED record carries no `state` field -- being written IS the
    prepared state -- while a transition carries the state it moved to.
    """
    out = []
    for record in _records(path):
        kind = record.get("record_type")
        if kind == "prepared":
            out.append("prepared")
        elif kind == "transition":
            out.append(record["state"])
    return out


def _prepared(path):
    return [r for r in _records(path) if r.get("record_type") == "prepared"]


def _watch_order(manager, log):
    """
    Log `"revoke"` when authority is revoked and `"release"` when the lease is
    given up, so their ORDER is observable.

    THE ORDER IS THE PROPERTY, NOT THE END STATE. A revoke that happened after
    the lease released would leave authority REVOKED just the same, while a
    waiting thread had already been let through in between.

    Mirrors the helper `test_protected_submit.py` uses, including its
    `finally`: the body raises on every post-send durability failure, which is
    exactly the case whose ordering matters most, and a wrapper that only
    logged on the clean path would silently not assert anything there.
    """
    import contextlib

    authority = manager.authority
    original_revoke = authority.revoke
    original_acquire = manager.acquire

    def _revoke(**kwargs):
        log.append("revoke")
        return original_revoke(**kwargs)

    @contextlib.contextmanager
    def _acquire(**kwargs):
        try:
            with original_acquire(**kwargs) as lease:
                yield lease
        finally:
            log.append("release")

    authority.revoke = _revoke
    manager.acquire = _acquire
    return log


# ===========================================================================
# RB1-RB18  The bounded BUY retry
# ===========================================================================

class TestBoundedRetryProtection:

    def test_rb1_rb2_rb3_prepared_before_send_one_attempt_then_ack(
            self, runtime):
        """RB1 + RB2 + RB3 in one flow: the happy path, fully durable."""
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)

        result = _bounded(ex)

        assert _states(path) == ["prepared", "acknowledged"], (
            "PREPARED must be durable BEFORE the send, and the outcome after")
        assert client.mutate_calls == 1, "exactly one broker attempt"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        assert result.trade_id == TRADE_ID

    def test_rb1b_prepared_is_written_before_the_broker_is_called(
            self, runtime):
        """
        ORDERING, NOT JUST PRESENCE. RB1 above proves both records exist; this
        proves the PREPARED one was on disk before the venue was contacted.
        """
        rt, path = runtime
        seen = []

        def _behaviour(req):
            seen.append(_states(path))
            return _Order(client_order_id=getattr(req, "client_order_id", None))

        client = _Client(_Trading(_behaviour))
        ex = _executor(rt, client=client)

        _bounded(ex)

        assert seen == [["prepared"]], (
            "the journal did not already hold PREPARED when the broker was "
            "called: %r" % seen)

    def test_rb4_definitive_rejection_is_recorded_and_authority_survives(
            self, runtime):
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Status(422))))
        ex = _executor(rt, client=client)

        result = _bounded(ex)

        assert _states(path) == ["prepared", "rejected"]
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), (
            "a recorded definitive rejection means the venue applied nothing")
        assert result.success is False
        assert result.order_record.status is OrderStatus.FAILED

    @pytest.mark.parametrize("failure,label", [
        (_Status(429), "rate limited, which is never retry permission"),
        (_Status(503), "server error"),
        (_Boom("read timeout"), "transport failure with no status"),
    ])
    def test_rb5_rb6_ambiguous_revokes_before_the_lease_is_released(
            self, runtime, failure, label):
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client(_Trading(lambda req: (_ for _ in ()).throw(failure)))
        ex = _executor(rt, client=client)

        result = _bounded(ex)

        assert _states(path) == ["prepared", "ambiguous"], label
        assert client.mutate_calls == 1, "nothing was resent"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"], (
            "authority must be revoked BEFORE the lease is released, or a "
            "waiter wakes, reads ALLOWED and sends")
        assert result.success is False

    @pytest.mark.parametrize("behaviour,label", [
        (None, "RB7: a clean ACK whose transition cannot be written"),
        (lambda req: (_ for _ in ()).throw(_Status(422)),
         "RB8: a definitive rejection whose transition cannot be written"),
        (lambda req: (_ for _ in ()).throw(_Status(503)),
         "RB9: an ambiguous outcome whose transition cannot be written"),
    ])
    def test_rb7_rb8_rb9_post_send_durability_failure_revokes(
            self, runtime, behaviour, label):
        """
        THE BROKER WAS CALLED AND THE RESULT COULD NOT BE MADE DURABLE.

        All three are the same fact from the journal's point of view -- it
        stops at PREPARED -- and all three must cost authority, because the
        venue may hold an order this process can no longer describe.
        """
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        trading = _Trading(behaviour) if behaviour is not None else _Trading()
        client = _Client(trading)
        ex = _executor(rt, client=client)
        rt.session.writer.append_transition_at_next_seq = (
            lambda record: (_ for _ in ()).throw(RuntimeError("fsync failed")))

        with pytest.raises(RuntimeError, match="fsync failed"):
            _bounded(ex)

        assert client.mutate_calls == 1, label
        assert _states(path) == ["prepared"], (
            "replay must see this as owing reconciliation, which it does")
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"]

    def test_rb10_the_same_retry_identity_cannot_be_used_twice(self, runtime):
        """The permit is one-way: a second use is refused BEFORE the broker."""
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)
        intent = _retry_intent(IntentKind.BOUNDED_BUY_RETRY)

        _bounded(ex, intent=intent)
        assert client.mutate_calls == 1

        with pytest.raises(SubmissionPermitError):
            _bounded(ex, intent=intent)

        assert client.mutate_calls == 1, (
            "the second use of one retry identity reached the broker")

    def test_rb11_a_waiter_wakes_after_revocation_and_is_refused(
            self, runtime):
        """
        TWO THREADS, AND THE SECOND ONE MUST NOT SEND.

        Thread A's retry goes ambiguous and revokes inside its lease. Thread B
        is a retry already queued for that lease. When B is admitted it must
        find authority REVOKED and refuse before writing or sending anything.
        """
        rt, path = runtime
        released = threading.Event()
        proceed = threading.Event()

        def _slow_ambiguous(req):
            released.set()
            proceed.wait(5)
            raise _Status(503)

        client = _Client(_Trading(_slow_ambiguous))
        ex = _executor(rt, client=client)

        errors = {}

        def _thread_a():
            try:
                _bounded(ex, intent=_retry_intent(
                    IntentKind.BOUNDED_BUY_RETRY))
            except BaseException as exc:      # pragma: no cover - diagnostic
                errors["a"] = exc

        other_trade = "2f1b6d4e-0c3a-4f52-9a77-1b0e5c9d8a41"

        def _thread_b():
            try:
                _bounded(ex, trade_id=other_trade,
                         intent=_retry_intent(IntentKind.BOUNDED_BUY_RETRY,
                                              other_trade),
                         record=_record(trade_id=other_trade))
            except BaseException as exc:
                errors["b"] = exc

        a = threading.Thread(target=_thread_a)
        a.start()
        assert released.wait(5), "thread A never reached the broker"
        b = threading.Thread(target=_thread_b)
        b.start()
        time.sleep(0.05)
        proceed.set()
        a.join(5)
        b.join(5)

        assert isinstance(errors.get("b"), MutationHaltError), errors
        assert client.mutate_calls == 1, "the waiter sent after a revocation"
        assert _states(path) == ["prepared", "ambiguous"], (
            "the waiter wrote a PREPARED record it had no authority for")

    def test_rb12_rb13_the_object_journaled_is_the_object_sent(self, runtime):
        """
        IDENTITY, NOT EQUALITY (RB12), and every durable field read back off
        that same object (RB13).
        """
        rt, path = runtime
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]))
        ex = _executor(rt, client=client)

        _bounded(ex, shares=7.0)

        assert len(sent) == 1
        request = sent[0]
        prepared = _prepared(path)[0]
        assert prepared["symbol"] == request.symbol == "SPY"
        assert float(prepared["qty"]) == float(request.qty) == 7.0
        assert prepared["side"] == "buy"
        assert prepared["order_type"] == "limit"
        assert float(prepared["limit_price"]) == float(request.limit_price)
        assert prepared["client_order_id"] == request.client_order_id

    def test_rb14_the_boundary_stamps_the_identity_not_the_caller(
            self, runtime):
        """
        The executor never names an identity onto a request. The one the venue
        sees is the one the journal recorded, and it encodes the RETRY kind.
        """
        rt, path = runtime
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(getattr(req, "client_order_id", None)),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]))
        ex = _executor(rt, client=client)

        _bounded(ex)

        assert sent[0], "no client_order_id reached the venue"
        assert sent[0] == _prepared(path)[0]["client_order_id"]
        assert sent[0] != TRADE_ID, "the trade id is not an order identity"

        source = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(source)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_submit_bounded_retry")
        assert "encode_client_order_id" not in ast.dump(fn)

    def test_rb15_a_live_client_is_refused_before_prepared_and_before_send(
            self, runtime):
        rt, path = runtime
        client = _Client(is_paper=False)
        ex = _executor(rt, client=client)

        with pytest.raises(ProtectedSubmissionError, match="did not resolve"):
            _bounded(ex)

        assert client.mutate_calls == 0
        assert _states(path) == [], "a live retry wrote a journal record"

    def test_rb15b_missing_capabilities_refuse_before_prepared_and_send(
            self, runtime):
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client, capabilities=False)

        with pytest.raises(ProtectedSubmissionError, match="constructed"):
            _bounded(ex)

        assert client.mutate_calls == 0
        assert _states(path) == []

    def test_rb16_dry_run_refuses_before_prepared_and_before_send(
            self, runtime):
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client, dry_run=True)

        with pytest.raises(DryRunMutationError):
            _bounded(ex)

        assert client.mutate_calls == 0
        assert _states(path) == []

    def test_rb17_fill_polling_happens_after_the_lease_is_released(
            self, runtime):
        """
        A SEND LEASE, NOT A WHOLE-RETRY LEASE. `_poll_for_fill` blocks for the
        executor's whole fill timeout and issues broker READS; holding the
        process-wide mutation lock across it would stall the other asset class
        for no safety gain.
        """
        rt, path = runtime
        held = []
        manager = rt.mutation_lease_manager
        real_acquire = manager.acquire
        import contextlib

        state = {"inside": False}

        @contextlib.contextmanager
        def _acquire(*a, **k):
            with real_acquire(*a, **k):
                state["inside"] = True
                try:
                    yield
                finally:
                    state["inside"] = False

        manager.acquire = _acquire
        client = _Client()
        ex = _executor(rt, client=client)
        real_poll = ex._poll_for_fill

        def _poll(order_id, timeout_seconds):
            held.append(state["inside"])
            return real_poll(order_id, timeout_seconds)

        ex._poll_for_fill = _poll

        _bounded(ex)

        assert held == [False], (
            "fill polling ran while the mutation lease was held")

    def test_rb18_there_is_no_fallback_to_a_market_order(self, runtime):
        """An ambiguous bounded retry does not become an unpriced one."""
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Status(503))))
        ex = _executor(rt, client=client)

        _bounded(ex)

        assert client.mutate_calls == 1
        types = [type(r).__name__ for r in client._trading.submitted]
        assert types == ["LimitOrderRequest"], types


# ===========================================================================
# RM1-RM18  The market SELL retry
# ===========================================================================

class TestMarketRetryProtection:

    def test_rm1_rm2_rm3_prepared_before_send_one_attempt_then_ack(
            self, runtime):
        rt, path = runtime
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)

        _market(ex)

        assert _states(path) == ["prepared", "acknowledged"]
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)

    def test_rm4_definitive_rejection_recorded_authority_survives(
            self, runtime):
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Status(422))),
            position=_Position("10"))
        ex = _executor(rt, client=client)

        result = _market(ex)

        assert _states(path) == ["prepared", "rejected"]
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        assert result.success is False

    @pytest.mark.parametrize("failure", [_Status(429), _Boom("timeout")])
    def test_rm5_rm6_ambiguous_revokes_before_release(self, runtime, failure):
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client(_Trading(lambda req: (_ for _ in ()).throw(failure)),
                         position=_Position("10"))
        ex = _executor(rt, client=client)

        _market(ex)

        assert _states(path) == ["prepared", "ambiguous"]
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"]

    def test_rm7_post_send_durability_failure_revokes(self, runtime):
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)
        rt.session.writer.append_transition_at_next_seq = (
            lambda record: (_ for _ in ()).throw(RuntimeError("fsync failed")))

        with pytest.raises(RuntimeError, match="fsync failed"):
            _market(ex)

        assert client.mutate_calls == 1
        assert _states(path) == ["prepared"]
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"]

    def test_rm8_rm9_rm10_the_request_shape_is_market_unpriced_and_tif_exact(
            self, runtime):
        rt, path = runtime
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]),
            position=_Position("10"))
        ex = _executor(rt, client=client)

        _market(ex)

        request = sent[0]
        prepared = _prepared(path)[0]
        assert type(request).__name__ == "MarketOrderRequest"
        assert prepared["order_type"] == "market"          # RM8
        assert prepared["side"] == "sell"
        # RM9: a market order has no limit price, and the journal says so
        # rather than inventing one.
        assert prepared.get("limit_price") is None
        assert getattr(request, "limit_price", None) is None
        # RM10: the time in force recorded is the one on the request.
        assert prepared["time_in_force"] == str(
            request.time_in_force.value).lower()

    def test_rm11_the_identity_is_a_market_retry_of_ordinal_one(
            self, runtime):
        rt, path = runtime
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)

        _market(ex)

        prepared = _prepared(path)[0]
        assert prepared["trade_id"] == TRADE_ID, "retry belongs to its parent"
        assert prepared["kind"] == IntentKind.MARKET_RETRY.value
        assert int(prepared["ordinal"]) == 1, "a retry is never retried"

    def test_rm11b_a_bounded_identity_cannot_be_sent_down_the_market_path(
            self, runtime):
        rt, path = runtime
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)

        with pytest.raises(Exception):
            _market(ex, intent=_retry_intent(IntentKind.BOUNDED_BUY_RETRY))

        assert client.mutate_calls == 0
        assert _states(path) == []

    def test_rm12_the_object_journaled_is_the_object_sent(self, runtime):
        rt, path = runtime
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]),
            position=_Position("10"))
        ex = _executor(rt, client=client)

        _market(ex, shares=4.0)

        prepared = _prepared(path)[0]
        assert float(prepared["qty"]) == float(sent[0].qty) == 4.0
        assert prepared["client_order_id"] == sent[0].client_order_id

    def test_rm18_fill_polling_happens_after_the_lease_is_released(
            self, runtime):
        rt, path = runtime
        held = []
        manager = rt.mutation_lease_manager
        real_acquire = manager.acquire
        import contextlib
        state = {"inside": False}

        @contextlib.contextmanager
        def _acquire(*a, **k):
            with real_acquire(*a, **k):
                state["inside"] = True
                try:
                    yield
                finally:
                    state["inside"] = False

        manager.acquire = _acquire
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)
        real_poll = ex._poll_for_fill
        ex._poll_for_fill = lambda oid, t: (held.append(state["inside"]),
                                            real_poll(oid, t))[1]

        _market(ex)

        assert held == [False]


# ===========================================================================
# RM13-RM17  The in-lease SELL position revalidation
# ===========================================================================

class TestMarketRetryRevalidation:
    """
    THE ONE GENUINELY NEW SAFETY PROPERTY IN F17-7.

    Everything else in this file is the initial send's policy, reused. This is
    not: the market SELL retry re-reads its position AFTER it is admitted to
    the mutation lease and BEFORE the request is built or anything is written.
    Without it the quantity that gets journaled and sent is one decided before
    this thread had any lock at all.
    """

    def test_rm13_the_position_is_read_again_after_lease_admission(
            self, runtime):
        """
        Two reads, and the second one is inside the lease and before PREPARED.
        """
        rt, path = runtime
        when = []
        manager = rt.mutation_lease_manager
        real_acquire = manager.acquire
        import contextlib
        state = {"inside": False}

        @contextlib.contextmanager
        def _acquire(*a, **k):
            with real_acquire(*a, **k):
                state["inside"] = True
                try:
                    yield
                finally:
                    state["inside"] = False

        manager.acquire = _acquire

        class _Watched(_Client):
            def get_position(self, symbol):
                when.append((state["inside"], _states(path)))
                return super().get_position(symbol)

        client = _Watched(position=_Position("10"))
        ex = _executor(rt, client=client)

        # Drive the pre-lease clamp the way submit_order does, then the retry.
        pre = ex._clamp_sell_retry_qty("SPY", 10.0)
        assert pre == 10.0
        _market(ex, shares=pre)

        assert len(when) == 2, when
        assert when[0][0] is False, "the first clamp should be pre-lease"
        assert when[1][0] is True, (
            "the revalidation did not happen inside the mutation lease")
        assert when[1][1] == [], (
            "the revalidation happened AFTER a durable record was written")

    def test_rm14_a_position_that_vanished_stops_before_prepared_and_send(
            self, runtime):
        rt, path = runtime
        client = _Client(position=None)
        ex = _executor(rt, client=client)

        result = _market(ex, shares=6.0)

        assert client.mutate_calls == 0, "sold with no position"
        assert _states(path) == [], "wrote a PREPARED record for a dead retry"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), (
            "nothing was attempted, so the venue state is not in doubt and "
            "authority must survive")
        assert result.success is False
        assert "refused" in result.message

    def test_rm15_a_position_that_shrank_reduces_the_quantity(self, runtime):
        """
        The pre-lease clamp said 6. By the time the lease was granted only 2
        are held. The request must be for 2, and the journal must say 2.
        """
        rt, path = runtime
        sent = []
        held = {"qty": "6"}
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]),
            position=lambda: _Position(held["qty"]))
        ex = _executor(rt, client=client)
        held["qty"] = "2"

        _market(ex, shares=6.0)

        assert float(sent[0].qty) == 2.0, "stale pre-lease quantity was sent"
        assert float(_prepared(path)[0]["qty"]) == 2.0, (
            "the journal recorded a quantity the broker was not sent")

    def test_rm16_a_position_that_grew_does_not_raise_the_quantity(
            self, runtime):
        """
        THE TERMINAL ORDER'S REMAINDER IS THE CEILING. A position that grew
        while this retry waited says nothing about how much this trade still
        owes, and selling more than the remainder would reduce exposure the
        strategy never intended to reduce.
        """
        rt, path = runtime
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]),
            position=_Position("500"))
        ex = _executor(rt, client=client)

        _market(ex, shares=6.0)

        assert float(sent[0].qty) == 6.0, (
            "position growth raised the retry quantity above the remainder")
        assert float(_prepared(path)[0]["qty"]) == 6.0

    @pytest.mark.parametrize("held", ["0", "-3", "abc", None])
    def test_rm17_an_unusable_or_unreadable_position_stops_the_retry(
            self, runtime, held):
        rt, path = runtime
        position = None if held is None else _Position(held)
        client = _Client(position=position)
        ex = _executor(rt, client=client)

        result = _market(ex, shares=6.0)

        assert client.mutate_calls == 0
        assert _states(path) == []
        assert result.success is False

    def test_rm17b_a_raising_position_read_stops_the_retry(self, runtime):
        rt, path = runtime

        class _Raising(_Client):
            def get_position(self, symbol):
                self.position_calls += 1
                raise RuntimeError("positions endpoint down")

        client = _Raising()
        ex = _executor(rt, client=client)

        result = _market(ex, shares=6.0)

        assert client.mutate_calls == 0
        assert _states(path) == []
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        assert result.success is False

    def test_rm17c_the_refusal_is_not_reported_as_a_broker_failure(
            self, runtime):
        """
        A refusal decided after admission is still a refusal. Reporting it as
        a failed order would claim the venue was contacted.
        """
        rt, path = runtime
        client = _Client(position=None)
        ex = _executor(rt, client=client)
        record = _record()

        result = _market(ex, shares=6.0, record=record)

        assert result.order_record.status is not OrderStatus.FAILED
        assert "refused" in result.message


# ===========================================================================
# RM13b  The lease-wait TOCTOU proof
# ===========================================================================

class TestLeaseWaitTOCTOU:

    def test_the_revalidation_sees_a_position_changed_during_the_wait(
            self, runtime):
        """
        THE RACE THIS SLICE EXISTS TO CLOSE, exercised end to end.

        Thread A holds the mutation lease. The market SELL retry computes its
        plan against a position of 9, then blocks waiting for that lease.
        While it waits the position drops to 3. A releases. The retry must be
        admitted, RE-READ, and send 3 -- not the 9 it computed before waiting.

        A single pre-lease read would send 9 and oversell by 6, crossing
        through zero into a short.
        """
        rt, path = runtime
        held = {"qty": "9"}
        sent = []
        client = _Client(_Trading(lambda req: (
            sent.append(req),
            _Order(client_order_id=getattr(req, "client_order_id", None)))[1]),
            position=lambda: _Position(held["qty"]))
        ex = _executor(rt, client=client)

        # The plan the retry carries in, computed before any lock is held.
        planned = ex._clamp_sell_retry_qty("SPY", 9.0)
        assert planned == 9.0

        manager = rt.mutation_lease_manager
        a_holds = threading.Event()
        a_may_release = threading.Event()

        def _thread_a():
            with manager.acquire():
                a_holds.set()
                a_may_release.wait(5)

        a = threading.Thread(target=_thread_a)
        a.start()
        assert a_holds.wait(5), "thread A never took the lease"

        result = {}

        def _thread_b():
            result["r"] = _market(ex, shares=planned)

        b = threading.Thread(target=_thread_b)
        b.start()
        # B is now queued for the lease. The world moves underneath it.
        time.sleep(0.05)
        held["qty"] = "3"
        a_may_release.set()
        a.join(5)
        b.join(5)

        assert len(sent) == 1, sent
        assert float(sent[0].qty) == 3.0, (
            "the retry sent the quantity it computed BEFORE waiting for the "
            "lease; the in-lease revalidation did not happen")
        assert float(_prepared(path)[0]["qty"]) == 3.0

    def test_a_position_that_vanished_during_the_wait_sends_nothing(
            self, runtime):
        rt, path = runtime
        held = {"pos": _Position("9")}
        client = _Client(position=lambda: held["pos"])
        ex = _executor(rt, client=client)
        planned = ex._clamp_sell_retry_qty("SPY", 9.0)

        manager = rt.mutation_lease_manager
        a_holds = threading.Event()
        a_may_release = threading.Event()

        def _thread_a():
            with manager.acquire():
                a_holds.set()
                a_may_release.wait(5)

        a = threading.Thread(target=_thread_a)
        a.start()
        assert a_holds.wait(5)

        def _thread_b():
            _market(ex, shares=planned)

        b = threading.Thread(target=_thread_b)
        b.start()
        time.sleep(0.05)
        held["pos"] = None
        a_may_release.set()
        a.join(5)
        b.join(5)

        assert client.mutate_calls == 0, "sold a position that had vanished"
        assert _states(path) == []


# ===========================================================================
# Runtime-close cases
# ===========================================================================

class TestRuntimeClosed:

    def test_runtime_closed_before_the_retry_refuses_before_the_broker(
            self, tmp_path):
        """PREPARED cannot be appended, so nothing is sent. RB/RM shared."""
        rt, path = _runtime(tmp_path)
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)
        rt.close()

        with pytest.raises(Exception):
            _bounded(ex)
        assert client.mutate_calls == 0

        with pytest.raises(Exception):
            _market(ex)
        assert client.mutate_calls == 0, (
            "a closed runtime still let a retry reach the broker")

    def test_runtime_closing_during_the_send_revokes_and_does_not_resend(
            self, runtime):
        """
        THE FAITHFUL RACE. PREPARED is durable, the broker call is entered,
        the journal closes, and the transition write fails. That must revoke
        and must not send a second time.
        """
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client()

        def _close_mid_flight(req):
            rt.session.writer.append_transition_at_next_seq = (
                lambda record: (_ for _ in ()).throw(
                    RuntimeError("journal closed during shutdown")))
            return _Order(client_order_id=getattr(req, "client_order_id", None))

        client._trading = _Trading(_close_mid_flight)
        ex = _executor(rt, client=client)

        with pytest.raises(RuntimeError, match="journal closed"):
            _bounded(ex)

        assert client.mutate_calls == 1, "nothing was resent"
        assert _states(path) == ["prepared"], (
            "replay will report this as owing reconciliation, which is true")
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"]


# ===========================================================================
# Cardinality, dispatch and scope
# ===========================================================================

class TestRetryCardinality:

    EXEC = "core/order_executor.py"

    def _klass(self):
        source = (pathlib.Path(__file__).resolve().parents[1]
                  / self.EXEC).read_text()
        tree = ast.parse(source)
        return next(n for n in tree.body if isinstance(n, ast.ClassDef)
                    and n.name == "OrderExecutor")

    def test_neither_retry_can_recurse_into_a_third_submit(self):
        """
        STRUCTURAL, BECAUSE THE BEHAVIOURAL VERSION CANNOT SEE ALL PATHS. At
        most two submit mutations per public `submit_order`: the initial
        entry, then ONE retry. Neither retry helper may call a retry.
        """
        klass = self._klass()
        for name in ("_submit_bounded_retry", "_submit_market_retry"):
            fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == name)
            called = {n.func.attr for n in ast.walk(fn)
                      if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute)}
            assert "_submit_bounded_retry" not in called, name
            assert "_submit_market_retry" not in called, name
            assert not [n for n in ast.walk(fn)
                        if isinstance(n, (ast.For, ast.While))], (
                "%s grew a loop around its send" % name)

    def test_the_two_retries_are_mutually_exclusive_by_side(self):
        """
        submit_order dispatches BUY to the bounded path and SELL to the
        market path, and there is no fallback edge between them.
        """
        klass = self._klass()
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "submit_order")
        calls = [n.func.attr for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("_submit_bounded_retry",
                                     "_submit_market_retry")]
        assert sorted(calls) == ["_submit_bounded_retry",
                                 "_submit_market_retry"], calls

    def test_one_protected_send_site_serves_all_three_paths(self):
        """
        Exactly one `_mutate_once` in the whole class's protected path, and it
        is inside the shared core.
        """
        klass = self._klass()
        owners = sorted(
            f.name for f in klass.body if isinstance(f, ast.FunctionDef)
            and "_mutate_once" in ast.dump(f))
        assert "_protected_submit" in owners
        for delegated in ("_protected_initial_submit", "_submit_bounded_retry",
                          "_submit_market_retry"):
            assert delegated not in owners, (
                "%s regained a direct broker mutation" % delegated)


class TestSendLeaseHoldsNoBrokerRead:
    """
    A SEND LEASE, PROVEN STRUCTURALLY.

    RB17 and RM18 pin that fill polling happens after release, which is the
    slow read that actually exists today. This is the general rule behind it:
    the shared core must perform NO broker read at all while it holds the
    process-wide mutation lock. Equity and crypto bars arrive on separate
    threads, so any read in here stalls the other asset class for exactly as
    long as the venue takes to answer.

    FOUND BY THE F17-7 SENSITIVITY CAMPAIGN. A mutant that added a broker read
    inside the lease escaped every behavioural test, because each of those
    watches one specific slow call rather than the class of them.

    THE SELL REVALIDATION IS NOT AN EXCEPTION TO THIS. It reads a position
    inside the lease, deliberately and necessarily -- but it does so from
    `_submit_market_retry`'s request factory, not from the core. The core
    stays read-free, and the one caller that must read says so itself.
    """

    def test_the_protected_core_performs_no_broker_read(self):
        source = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(source)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_protected_submit")
        reads = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Attribute) and node.attr in (
                    "get_order_by_id", "get_position", "get_positions",
                    "get_orders", "get_account", "_with_retry",
                    "get_latest_quote", "_poll_for_fill",
                    "_reconcile_for_retry"):
                reads.add(node.attr)
        assert reads == set(), (
            "the protected send lease now performs a broker read: %s"
            % sorted(reads))

    def test_the_protected_core_touches_the_client_only_to_send(self):
        source = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(source)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_protected_submit")
        touched = {n.attr for n in ast.walk(fn)
                   if isinstance(n, ast.Attribute)
                   and isinstance(n.value, ast.Attribute)
                   and n.value.attr == "_client"}
        assert touched == {"_mutate_once", "_trading"}, sorted(touched)


class TestZeroQuantityRetryIsRefused:
    """
    THE `<= 0` HALF OF THE REVALIDATION GUARD, MADE LOAD-BEARING.

    `_clamp_sell_retry_qty` already returns None when nothing usable is held,
    so the clamp's own refusals are covered by RM14/RM17. What is NOT covered
    by those is a clamp that returns a real number which happens to be zero or
    negative -- reachable whenever the remainder handed in is itself zero.
    Without this the `or final_qty <= 0.0` branch is unpinned, and a mutant
    that deleted it escaped the whole campaign.
    """

    @pytest.mark.parametrize("shares", [0.0, -1.0])
    def test_a_non_positive_remainder_never_reaches_the_broker(
            self, runtime, shares):
        rt, path = runtime
        client = _Client(position=_Position("10"))
        ex = _executor(rt, client=client)

        result = _market(ex, shares=shares)

        assert client.mutate_calls == 0, (
            "a zero or negative SELL retry reached the venue")
        assert _states(path) == [], "it also wrote a PREPARED record"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        assert result.success is False


class TestReconciliationCancelScope:
    """
    EXPLICIT DEBT. See `test_protected_submit.py::test_ps22c` for the
    structural half; this is the behavioural one.
    """

    def test_the_reconciliation_cancel_is_still_an_unprotected_mutation(
            self, runtime):
        """
        A cancel during reconciliation reaches the broker directly: no
        journal record, no lease, no authority check. F17-7 protected the two
        retry SUBMITS and deliberately left this alone, so the honest claim
        is "retry submits protected", never "retry sequence protected".
        """
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)

        before = _states(path)
        ex._client._trading.cancel_order_by_id("o-original")

        assert client._trading.cancels == ["o-original"]
        assert _states(path) == before == [], (
            "the cancel wrote a journal record; if it is now protected this "
            "scope pin must be updated deliberately")

    def test_reconcile_for_retry_names_the_cancel_and_no_boundary(self):
        source = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(source)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_reconcile_for_retry")
        dumped = ast.dump(fn)
        assert "cancel_order_by_id" in dumped
        assert "_protected_submit" not in dumped
        assert "submission_boundary" not in dumped


class TestRefusalTypeIsNotABrokerFailure:

    def test_the_preflight_refusal_is_its_own_type(self):
        assert issubclass(RetryPreflightRefusal, Exception)
        refusal = RetryPreflightRefusal("no position", "detail here")
        assert refusal.reason == "no position"
        assert str(refusal) == "detail here"

    def test_a_safety_refusal_propagates_rather_than_becoming_a_fillresult(
            self, runtime):
        """
        A REFUSAL IS NOT AN UNFILLED ORDER. Reporting a revoked authority or a
        missing capability inside the same FillResult a rejected order
        produces would hide a safety event in ordinary output.
        """
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)
        rt.mutation_lease_manager.authority.revoke(
            reason="test", client_order_id=None)

        with pytest.raises(MutationHaltError):
            _bounded(ex)

        assert client.mutate_calls == 0
        assert _states(path) == []


class TestDelegatingBoundariesKeepTheirOwnGate:
    """
    THE F17-7 REFACTOR PUNCHED A HOLE IN THE DRY-RUN CENSUS, and this class
    is what closes it.

    Both existing censuses -- `test_dry_run_safety.py` and
    `test_order_executor_dry_run.py` -- decide that a method reaches a broker
    mutation by looking for `self._client._trading.<mutator>` or
    `self._client.<mutator>` IN THAT METHOD'S OWN BODY. That was exhaustive
    while every send called the SDK in line. It stopped being exhaustive the
    moment F17-7 moved the single broker call into `_protected_submit`:
    `_protected_initial_submit`, `_submit_bounded_retry` and
    `_submit_market_retry` now contain no direct broker call at all, so they
    silently DROPPED OUT of both censuses. They still reach a broker
    mutation -- they just reach it one frame down.

    A SENSITIVITY MUTANT FOUND THIS, not review. Deleting the
    `_refuse_if_dry_run` call from `_protected_initial_submit` left the whole
    suite green. The two retries survived only by luck: they happen to have
    direct behavioural dry-run tests, which `_protected_initial_submit` does
    not.

    WHY THE PIN HAS TO BE STRUCTURAL. `_protected_initial_submit` passes
    `where="_protected_initial_submit"` down to the core, so the core's gate
    raises the IDENTICAL `DryRunMutationError`, with the identical message,
    from one frame deeper. The two gates are behaviourally indistinguishable
    by construction -- which is the point of defence in depth and also the
    reason no behavioural test can tell them apart. Only the source can.

    THIS IS NOT REDUNDANT WITH THE CORE'S GATE. `_protected_submit` carries
    its own, and that one is what actually fires in production today. This
    census pins the SECOND of the two, the one each delegating boundary
    declares for the benefit of a future caller that reaches it directly.
    """

    #: The delegation edges that make a method a send boundary. A method
    #: calling either of these reaches a broker mutation one frame down.
    DELEGATES_TO = {"_protected_submit", "_protected_initial_submit"}

    #: Pinned deliberately. A new protected send boundary is a safety change
    #: and must be added here by hand, having been given its own gate.
    EXPECTED = {
        "_protected_initial_submit",
        "_submit_bounded_retry",
        "_submit_market_retry",
        "submit_order",
    }

    @classmethod
    def _delegating_boundaries(cls):
        """{method: is_gated} for every method that delegates a send."""
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        out = {}
        for fn in klass.body:
            if not isinstance(fn, ast.FunctionDef):
                continue
            # The CORE itself is not a delegating boundary -- it is what
            # they delegate TO, and it carries its own gate, pinned
            # behaviourally elsewhere. Every other caller of these two,
            # `_protected_initial_submit` very much included, is in scope.
            if fn.name == "_protected_submit":
                continue
            delegates = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in cls.DELEGATES_TO
                for n in ast.walk(fn))
            if delegates:
                out[fn.name] = "_refuse_if_dry_run" in ast.dump(fn)
        return out

    def test_every_delegating_send_boundary_carries_its_own_dry_run_gate(self):
        ungated = sorted(n for n, gated in self._delegating_boundaries().items()
                         if not gated)
        assert ungated == [], (
            "these OrderExecutor methods reach a broker mutation by "
            f"delegating to the protected core but carry no dry-run gate of "
            f"their own: {ungated}. The core's gate would still refuse them "
            "today, so nothing else in the suite can see this -- which is "
            "exactly why it is pinned here. Add "
            "self._refuse_if_dry_run(...) as the first statement.")

    def test_the_delegating_boundary_census_is_not_vacuous(self):
        """
        A CENSUS THAT MATCHES NOTHING PASSES EVERYTHING. If the delegation
        helper is ever renamed, `_delegating_boundaries` would quietly return
        an empty dict and the test above would go green while pinning
        nothing at all. Pinning the exact set is what keeps it honest.
        """
        found = set(self._delegating_boundaries())
        assert found == self.EXPECTED, (
            f"the protected send surface changed: {sorted(found)!r} != "
            f"{sorted(self.EXPECTED)!r}. If a send boundary was added or "
            "renamed, give it its own dry-run gate and update EXPECTED "
            "deliberately; if this went EMPTY, the census stopped matching "
            "and is no longer pinning anything.")
