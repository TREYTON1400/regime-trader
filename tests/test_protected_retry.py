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

THE RECONCILIATION CANCEL IS NOW PROTECTED TOO (F17 Slice B), and the
sections from `TestProtectedCancelAdmission` onward are about that.
`_reconcile_for_retry` no longer reaches the SDK: it delegates to
`_protected_cancel`, which takes the mutation lease, has `CancelBoundary`
perform the exact broker-order lookup from inside it, and lets the boundary
own the durable PREPARED record, the one-shot permit, the single attempt and
the transition. The DELETE itself goes through `AlpacaClient.cancel_order`.
An AMBIGUOUS outcome revokes mutation authority before the lease is
released; the post-read stays OUTSIDE that lease and remains the only
authority on broker state, on the recorded fill, and on whether a
replacement may follow.

WHAT IS STILL NOT PROTECTED. Every OTHER cancellation surface --
the bracket timeout, `cancel_order`, `cancel_order_by_id`,
`cancel_all_orders`, the position closes and the shutdown sweep -- is
still a direct, unjournaled, unleased broker mutation, and cancellation
reconciliation does not exist. This slice migrated the FIRST consumer,
not the surface. **F17 remains OPEN.**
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
from core.mutation_journal import JournalMode, MutationJournalError
from core.cancel_boundary import (CancelDisposition,
                                  CancelTargetDisposition)
from core.mutation_journal_record import (CancelJournalState,
                                          JournalState)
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
from core.order_intent import IntentKind, OrderIntent, encode_client_order_id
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
        # F17 RC-1 INTENTIONAL CHANGE (review 2b51e330, disposition 1). With
        # `order_timeout_seconds: 0` the acknowledged retry is never seen
        # filled, which is exit B-1: its disposition is unproven, so
        # authority is now REVOKED. Was ALLOWED.
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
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
        # F17 RC-1 FIXTURE CORRECTION (review 2b51e330, disposition 6). The
        # first use must FILL, or RC-1 revokes on its unproven exit and the
        # second use is refused by the halt before it can reach the journal
        # writer this node exists to pin. So the venue answers the retry's
        # poll with a MATCHING `filled` order (echoed id and client order
        # id), and the poll is given a non-zero window (sleep is a no-op
        # here). The expected refusal below is unchanged.
        submitted = {}

        def _echo(req):
            order = _Order(client_order_id=getattr(req, "client_order_id",
                                                   None),
                           qty=getattr(req, "qty", "10"))
            submitted["order"] = order
            return order

        class _FillingTrading(_Trading):
            def get_order_by_id(self, oid):
                order = submitted["order"]
                filled = _Order(oid=oid, client_order_id=order.client_order_id,
                                qty=order.qty)
                filled.status = "filled"
                filled.filled_qty = order.qty
                filled.filled_avg_price = "100"
                return filled

        client = _Client(_FillingTrading(_echo))
        ex = _executor(rt, client=client)
        ex._timeout = 5
        intent = _retry_intent(IntentKind.BOUNDED_BUY_RETRY)

        _bounded(ex, intent=intent)
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), "the first use must have filled"
        before = pathlib.Path(path).read_bytes()

        # F17 SLICE A: refused at the writer, before the permit and before
        # any byte -- the parent build durably wrote a duplicate PREPARED
        # here first. The permit for the identity stays spent.
        with pytest.raises(MutationJournalError):
            _bounded(ex, intent=intent)
        assert pathlib.Path(path).read_bytes() == before
        with pytest.raises(SubmissionPermitError):
            rt.submission_boundary.registry.grant(
                encode_client_order_id(intent))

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
        # F17 RC-1 INTENTIONAL CHANGE (review 2b51e330, disposition 2): exit
        # M-1, the acknowledged market retry is unproven. Was ALLOWED.
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)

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
    THE DEBT THIS CLASS PINNED HAS BEEN PAID, and the pins were inverted
    rather than deleted so that a regression to a raw cancel fails here.
    See `test_protected_submit.py::test_ps22c` for the structural half;
    this is the behavioural one. The class NAME is left alone
    deliberately: renaming it would change node ids in a change whose
    whole point is that only prose moved.
    """

    def test_the_reconciliation_cancel_is_still_an_unprotected_mutation(
            self, runtime):
        """
        WAS "reaches the broker directly: no journal record, no lease, no
        authority check". F17 Slice B made that false for reconciliation,
        so what is asserted now is the property that remains true and
        matters: an executor built WITHOUT the cancellation capability
        refuses, and there is no unprotected path for it to fall back to.
        """
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)

        # THE OLD FORM OF THIS TEST REACHED PAST THE EXECUTOR and called
        # `ex._client._trading.cancel_order_by_id(...)` itself, so it
        # asserted a property of the FAKE rather than of the code. It would
        # have passed unchanged no matter what `_reconcile_for_retry` did.
        # What it meant to pin -- that SOME cancellation surfaces are still
        # unprotected -- is true and is pinned here by naming them.
        assert ex._cancel_boundary is None, (
            "this executor was built without the capability, so every "
            "cancellation path on it must refuse rather than fall back")
        before = _states(path)
        with pytest.raises(ProtectedSubmissionError):
            ex._protected_cancel(
                broker_order_id="a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
                symbol="SPY")
        assert client._trading.cancels == [], "no raw fallback exists"
        assert _states(path) == before == []

    def test_reconcile_for_retry_names_the_cancel_and_no_boundary(self):
        source = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(source)
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_reconcile_for_retry")
        called = [n.func.attr for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        # Same inversion as `test_protected_submit.py::test_ps22c`, and for
        # the same reason: the substring form matched the docstring.
        assert called.count("cancel_order_by_id") == 0
        assert called.count("_protected_cancel") == 1
        assert "_protected_submit" not in ast.dump(fn)
        assert "submission_boundary" not in ast.dump(fn)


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
        # F12 S4: the inactive reduction route, gated by its own first
        # statement and delegating only to `_protected_submit`.
        "submit_reduction",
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


# ===========================================================================
# F17 SLICE B -- THE FIRST PROTECTED CANCELLATION CONSUMER
# ===========================================================================
#
# WHAT CHANGED. `_reconcile_for_retry` used to reach
# `_trading.cancel_order_by_id` directly: no rate limit, no lease, no
# authority, no durable record, no permit, and no bound on attempts. It now
# calls `_protected_cancel`, which is to a DELETE what `_protected_submit`
# is to a POST. The sections below pin the behaviour (B1-B40) and the
# structure (S1-S26) of that path.
#
# THE ONE THING WORTH READING TWICE is the AMBIGUOUS accounting group
# (B37-B40). An ambiguous cancellation forbids a REPLACEMENT; it does not
# forbid a READ. The post-read is also what records how much actually
# filled, and an earlier revision of this slice skipped it -- which put
# `filled_qty` back to 0.0 on exactly the path where a late fill is most
# likely, reintroducing the under-reported exposure R2-B3a exists to stop.

CANCEL_UUID = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
OTHER_UUID = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"

_TRUSTED_TERMINAL = ("filled", "canceled", "cancelled", "expired",
                     "rejected")
#: In `_CANCELLED_STATUSES` but NOT dead. An order in `pending_cancel` can
#: still fill and `replaced` hands its remainder to a successor, so the
#: cancel adapter must never read them as terminal. `stopped` is guaranteed
#: a trade that has not yet occurred, and `done_for_day` resumes on the next
#: trading day -- neither is dead either.
_NOT_TRUSTED_TERMINAL = ("pending_cancel", "pending_replace", "replaced",
                         "suspended", "new", "accepted", "partially_filled",
                         "stopped", "done_for_day")


def _lookup_result(outcome_name, *, status=None, order_id=CANCEL_UUID,
                   include_status=True):
    """One real `BrokerOrderLookupResult`, shaped as the client shapes it."""
    from core.alpaca_client import BrokerOrderLookupResult, OrderLookupOutcome
    outcome = getattr(OrderLookupOutcome, outcome_name)
    if outcome is OrderLookupOutcome.FOUND:
        order = {"id": order_id}
        if include_status:
            order["status"] = status
        return BrokerOrderLookupResult(
            outcome=outcome, broker_order_id=order_id, order=order)
    return BrokerOrderLookupResult(outcome=outcome, broker_order_id=order_id)


class _CancelClient:
    """
    A client double for the protected cancellation path ONLY.

    It records what it was asked and answers what the test scripted. The
    two surfaces the helper uses -- `lookup_order_by_broker_order_id` and
    `cancel_order` -- are real methods here rather than mocks, so the
    adapter under test does real work on a real result type.
    """

    def __init__(self, *, lookup=None, is_paper=True, cancel_raises=None):
        self.is_paper = is_paper
        self._trading = _Trading()
        self._lookup = lookup or _lookup_result("FOUND", status="new")
        self._cancel_raises = cancel_raises
        self.looked_up = []
        self.cancelled = []
        self.mutate_calls = 0
        self.events = []

    # -- the two surfaces the protected cancel uses --------------------
    def lookup_order_by_broker_order_id(self, order_id):
        self.looked_up.append(order_id)
        self.events.append("lookup")
        result = self._lookup
        return result(order_id) if callable(result) else result

    def cancel_order(self, order_id):
        self.events.append("cancel_order")
        self.cancelled.append(order_id)
        return self._mutate_once(self._trading.cancel_order_by_id, order_id)

    # -- the seams the executor relies on ------------------------------
    def _mutate_once(self, fn, *a, **k):
        self.mutate_calls += 1
        return fn(*a, **k)

    def _with_retry(self, fn, *a, **k):
        return fn(*a, **k)

    def _rate_limit(self):
        pass

    def get_position(self, symbol):
        return None


def _cancel_executor(runtime_obj, *, client=None, capabilities=True,
                     dry_run=False):
    """An executor wired for cancellation exactly as production wires one."""
    return OrderExecutor(
        client if client is not None else _CancelClient(),
        _Risk(),
        config={"broker": {"paper_trading": True,
                           "order_timeout_seconds": 0,
                           "retry_as_market": True}},
        dry_run=dry_run,
        now_fn=lambda: NOW,
        submission_boundary=(runtime_obj.submission_boundary
                             if capabilities else None),
        mutation_lease_manager=(runtime_obj.mutation_lease_manager
                                if capabilities else None),
        cancel_boundary=(runtime_obj.cancel_boundary
                         if capabilities else None),
    )


# ---------------------------------------------------------------------------
# B1-B5  Wiring, capability, PAPER, lease, target
# ---------------------------------------------------------------------------

class TestProtectedCancelAdmission:

    def test_b1_the_executor_holds_the_runtime_s_own_cancel_boundary(
            self, runtime):
        """
        BY IDENTITY, NOT BY VALUE. A copy would carry a second permit
        registry, and two registries cannot stop one another re-permitting
        the same operation.
        """
        rt, _ = runtime
        ex = _cancel_executor(rt)
        assert ex._cancel_boundary is rt.cancel_boundary
        assert ex._mutation_lease_manager is rt.mutation_lease_manager

    def test_b1b_the_orchestrator_passes_it_by_identity(self):
        """
        THE PRODUCTION WIRING, READ FROM SOURCE. `tests/test_orchestrator.py`
        is regression-only for this slice, so the positive wiring guard
        lives here with the rest of the cancellation architecture.
        """
        tree = ast.parse(pathlib.Path("core/orchestrator.py").read_text())
        builds = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Name)
                  and n.func.id == "OrderExecutor"]
        assert len(builds) == 1
        kw = {k.arg: k.value for k in builds[0].keywords}
        assert "cancel_boundary" in kw, "the executor is built without it"
        # A bare Name, assigned from `runtime.cancel_boundary` above -- not
        # a call, not an attribute chain re-derived at the call site.
        assert isinstance(kw["cancel_boundary"], ast.Name)
        src = pathlib.Path("core/orchestrator.py").read_text()
        assert "runtime.cancel_boundary" in src
        assert "CancelBoundary(" not in src, "the orchestrator must not build one"

    def test_b1c_all_three_capabilities_come_from_one_runtime(self):
        """
        ONE RUNTIME, ONE AUTHORITY DOMAIN. If the shared fixture ever
        handed out a cancel boundary from a SECOND runtime, every
        cancellation revocation would land on an authority the submission
        path cannot see -- process-wide revocation would silently stop
        being process-wide, and every behavioural test in this file would
        still pass, because each one only ever exercises one path.

        THE JOURNAL SESSION IS THE TELL. `MutationRuntime` pairs both
        boundaries with the session it was built over, so two boundaries
        sharing a session came from one runtime. Nothing is exposed by
        production for this; the test reads the boundaries it was handed.
        """
        from tests.conftest import mutation_capabilities
        submission, leases, cancel = mutation_capabilities()
        assert submission._session is cancel._session, (
            "the submission and cancellation boundaries came from "
            "different runtimes, so they do not share an authority")
        assert leases.authority is not None
        # and the executor must be wired from that same set
        ex = OrderExecutor(
            _CancelClient(), _Risk(),
            config={"broker": {"paper_trading": True}},
            submission_boundary=submission,
            mutation_lease_manager=leases,
            cancel_boundary=cancel)
        assert ex._submission_boundary._session is (
            ex._cancel_boundary._session)

    def test_b2_a_missing_capability_refuses_loudly(self, runtime):
        """
        AND THERE IS NO FALLBACK. The path this guards used to call the raw
        SDK; if a missing boundary fell back to that, the migration would
        have added a branch that is unsafe exactly when protection is
        absent.
        """
        rt, path = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client, capabilities=False)
        with pytest.raises(ProtectedSubmissionError, match="cancel"):
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert client.looked_up == [], "refused before the read"
        assert client.cancelled == []
        assert _states(path) == []

    def test_b3_a_non_paper_client_refuses_before_lookup_or_mutation(
            self, runtime):
        rt, path = runtime
        client = _CancelClient(is_paper=False)
        ex = _cancel_executor(rt, client=client)
        with pytest.raises(ProtectedSubmissionError):
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert client.looked_up == [] and client.cancelled == []
        assert _states(path) == []

    def test_b4_the_lease_is_held_before_the_exact_lookup(self, runtime):
        """
        THE WHOLE REASON THE READ MOVED. A read taken with no lease held
        can be stale by the time the DELETE goes out; this one cannot,
        because nothing else may mutate between it and the send.
        """
        rt, _ = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)
        events = []
        real = rt.mutation_lease_manager.acquire

        def traced(*a, **k):
            events.append("lease_acquired")
            return real(*a, **k)

        rt.mutation_lease_manager.acquire = traced
        ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert events + client.events == [
            "lease_acquired", "lookup", "cancel_order"]

    def test_b5_the_lookup_is_issued_for_the_exact_broker_uuid(self, runtime):
        rt, _ = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)
        ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert client.looked_up == [CANCEL_UUID]
        assert client.cancelled == [CANCEL_UUID]


# ---------------------------------------------------------------------------
# B6-B11  The adapter
# ---------------------------------------------------------------------------

class TestCancelLookupAdapter:
    """
    THE STATUS TABLE IS THE EXISTING ONE, AND THE NARROW ONE. The adapter
    uses `_FILLED_STATUSES` and `_TERMINAL_DEAD_STATUSES` -- exactly the
    two sets the old cancel decision consulted -- and never the broader
    `_CANCELLED_STATUSES`, which exists to tell fill polling when to stop
    waiting and includes states an order can still fill from.
    """

    @staticmethod
    def _disposition(runtime_obj, result):
        ex = _cancel_executor(runtime_obj,
                              client=_CancelClient(lookup=result))
        return ex._cancel_target_lookup(CANCEL_UUID)

    @pytest.mark.parametrize("status", _NOT_TRUSTED_TERMINAL)
    def test_b6_found_and_not_trusted_terminal_is_active(self, runtime,
                                                         status):
        rt, _ = runtime
        out = self._disposition(rt, _lookup_result("FOUND", status=status))
        assert out.disposition is CancelTargetDisposition.ACTIVE
        assert out.broker_order_id == CANCEL_UUID

    @pytest.mark.parametrize("status", _TRUSTED_TERMINAL)
    def test_b7_found_and_trusted_terminal_is_terminal(self, runtime, status):
        rt, _ = runtime
        out = self._disposition(rt, _lookup_result("FOUND", status=status))
        assert out.disposition is CancelTargetDisposition.TERMINAL
        assert out.broker_order_id == CANCEL_UUID

    @pytest.mark.parametrize("kwargs", [
        {"status": None}, {"status": ""}, {"include_status": False}],
        ids=["none", "empty", "absent"])
    def test_b7b_an_unreadable_status_is_inconclusive_not_active(
            self, runtime, kwargs):
        """
        ACTIVE IS A POSITIVE CLAIM and the only disposition that leads to a
        DELETE, so an unusable status must not be the answer that
        authorises a mutation.
        """
        rt, _ = runtime
        out = self._disposition(rt, _lookup_result("FOUND", **kwargs))
        assert out.disposition is CancelTargetDisposition.INCONCLUSIVE
        assert out.broker_order_id is None

    @pytest.mark.parametrize("outcome,expected", [
        ("ABSENT", CancelTargetDisposition.ABSENT),
        ("INCONCLUSIVE", CancelTargetDisposition.INCONCLUSIVE),
        ("PERMANENT_FAILURE", CancelTargetDisposition.PERMANENT_FAILURE),
    ])
    def test_b8_b10_unidentified_outcomes_map_across_and_name_no_order(
            self, runtime, outcome, expected):
        rt, _ = runtime
        out = self._disposition(rt, _lookup_result(outcome))
        assert out.disposition is expected
        assert out.broker_order_id is None, (
            "nothing was established about a specific order, so naming one "
            "would be evidence this read does not have")

    def test_b11_the_identified_target_is_the_requested_identity(
            self, runtime):
        """
        THE ADAPTER COPIES THE LOOKUP'S REPORTED TARGET, which the client
        guarantees is the canonical form of the id REQUESTED -- never one
        read off the returned object. The boundary then refuses any
        identified result that is not the requested target, so a defect
        here fails closed rather than cancelling another order.
        """
        rt, _ = runtime
        out = self._disposition(rt, _lookup_result("FOUND", status="new"))
        assert out.broker_order_id == CANCEL_UUID

        # And the boundary's own invariant still bites if an adapter ever
        # did name another order.
        client = _CancelClient(lookup=_lookup_result(
            "FOUND", status="new", order_id=OTHER_UUID))
        ex = _cancel_executor(rt, client=client)
        with pytest.raises(Exception) as exc:
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert "different order" in str(exc.value)
        assert client.cancelled == [], "no DELETE for another order"


# ---------------------------------------------------------------------------
# B12-B20  The mutation, the sentinel, authority
# ---------------------------------------------------------------------------

class TestProtectedCancelMutation:

    def test_b12_b13_the_callback_enters_once_and_uses_the_public_wrapper(
            self, runtime):
        rt, _ = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)
        ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert client.cancelled == [CANCEL_UUID], "exactly one DELETE"
        assert client.mutate_calls == 1, (
            "through `_mutate_once`, which is what bounds it to one attempt")
        assert client._trading.cancels == [CANCEL_UUID]

    def test_b14_an_ambiguous_outcome_revokes_authority(self, runtime):
        rt, _ = runtime
        client = _CancelClient()
        client._trading.cancel_order_by_id = lambda oid: (_ for _ in ()).throw(
            _Boom("connection reset"))
        ex = _cancel_executor(rt, client=client)
        outcome = ex._protected_cancel(broker_order_id=CANCEL_UUID,
                                       symbol="SPY")
        assert outcome.state is CancelJournalState.AMBIGUOUS
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    def test_b15_a_post_send_base_exception_revokes_and_rethrows_original(
            self, runtime):
        """
        `BaseException`, NOT `Exception`: a KeyboardInterrupt landing after
        the broker callable was entered leaves the outcome exactly as
        unknown as a timeout does.
        """
        rt, _ = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)
        boom = KeyboardInterrupt()
        real = rt.cancel_boundary.cancel

        def cancel_then_die(**kw):
            kw["mutate"](CANCEL_UUID)      # the callback IS entered
            raise boom

        rt.cancel_boundary.cancel = cancel_then_die
        with pytest.raises(KeyboardInterrupt) as exc:
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert exc.value is boom, "the original, not a wrapper"
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    def test_b16_a_pre_send_failure_does_not_revoke_on_ambiguity_alone(
            self, runtime):
        rt, _ = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)

        def raise_before_send(**kw):
            raise RuntimeError("durability failed before the send")

        rt.cancel_boundary.cancel = raise_before_send
        with pytest.raises(RuntimeError):
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.ALLOWED), (
            "nothing was sent, so nothing is ambiguous")
        assert client.cancelled == []

    def test_b17_acknowledged_leaves_authority_allowed(self, runtime):
        rt, _ = runtime
        ex = _cancel_executor(rt)
        outcome = ex._protected_cancel(broker_order_id=CANCEL_UUID,
                                       symbol="SPY")
        assert outcome.state is CancelJournalState.ACKNOWLEDGED
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.ALLOWED)

    def test_b18_a_definitive_rejection_leaves_authority_allowed(
            self, runtime):
        """422 means the venue refused the request outright -- a recorded
        non-event, not an ambiguity."""
        rt, _ = runtime
        client = _CancelClient()
        client._trading.cancel_order_by_id = lambda oid: (_ for _ in ()).throw(
            _Status(422))
        ex = _cancel_executor(rt, client=client)
        outcome = ex._protected_cancel(broker_order_id=CANCEL_UUID,
                                       symbol="SPY")
        assert outcome.state is CancelJournalState.REJECTED
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.ALLOWED)

    def test_b19_revocation_happens_before_the_lease_is_released(
            self, runtime):
        """
        A SECOND THREAD MAY ALREADY BE WAITING. If this one released the
        lease while authority still said ALLOWED, that waiter would wake,
        re-check authority, read ALLOWED and send.
        """
        rt, _ = runtime
        client = _CancelClient()
        client._trading.cancel_order_by_id = lambda oid: (_ for _ in ()).throw(
            _Boom("reset"))
        ex = _cancel_executor(rt, client=client)
        order = []
        authority = rt.mutation_lease_manager.authority
        real_revoke = authority.revoke

        def traced_revoke(**kw):
            order.append("revoke")
            return real_revoke(**kw)

        authority.revoke = traced_revoke
        real_acquire = rt.mutation_lease_manager.acquire

        class _Traced:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                return self._inner.__enter__()

            def __exit__(self, *a):
                order.append("lease_released")
                return self._inner.__exit__(*a)

        rt.mutation_lease_manager.acquire = lambda *a, **k: _Traced(
            real_acquire(*a, **k))
        ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert order == ["revoke", "lease_released"]

    def test_b20_the_post_read_happens_after_the_lease_is_released(
            self, runtime):
        """
        The post-read blocks on the broker. Holding a process-wide mutation
        lock across it would stall the other asset class for no safety gain.
        """
        rt, _ = runtime
        events = []
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client)
        real_acquire = rt.mutation_lease_manager.acquire

        class _Traced:
            def __init__(self, inner):
                self._inner = inner

            def __enter__(self):
                events.append("lease_in")
                return self._inner.__enter__()

            def __exit__(self, *a):
                events.append("lease_out")
                return self._inner.__exit__(*a)

        rt.mutation_lease_manager.acquire = lambda *a, **k: _Traced(
            real_acquire(*a, **k))
        real_read = ex._read_order
        ex._read_order = lambda oid: (events.append("read"),
                                      real_read(oid))[1]
        ex._reconcile_for_retry(CANCEL_UUID, _record(), 10.0)
        # THE THREE-READ MODEL, IN ORDER. The pre-read decides only whether
        # to ENTER the protected operation; the exact lookup happens inside
        # the lease (on the client, recorded separately); the post-read --
        # the one that authorises or refuses a retry -- happens after the
        # lease is released.
        assert events == ["read", "lease_in", "lease_out", "read"], events
        assert client.looked_up == [CANCEL_UUID], (
            "the middle read is the under-lease exact lookup")


# ---------------------------------------------------------------------------
# B21-B29  Only the post-read may authorise a retry
# ---------------------------------------------------------------------------

class _ReconTrading:
    """
    Scripts the POST-READ only. The pre-read and the exact lookup both see
    a live order, so the protected cancellation is always entered; what
    each test varies is what the broker says afterwards.
    """

    def __init__(self, after, *, qty="10", filled="0"):
        self.after = after
        self.qty, self.filled = qty, filled
        self.reads = 0
        self.cancels = []

    def get_order_by_id(self, oid):
        self.reads += 1
        if self.reads == 1:                       # the pre-read
            return _Order(oid=oid, qty=self.qty)
        if self.after is None:                    # unreadable afterwards
            raise _Boom("broker unreachable")
        o = _Order(oid=oid, qty=self.qty)
        o.status = self.after
        o.filled_qty = self.filled
        return o

    def cancel_order_by_id(self, oid):
        self.cancels.append(oid)


class _ReconClient(_CancelClient):
    """A cancel client whose reads come from a `_ReconTrading` script."""

    def __init__(self, trading, **kw):
        super().__init__(**kw)
        self._trading = trading
        # The exact lookup is a DIFFERENT endpoint and must not consume the
        # `get_order_by_id` script written for the other two reads.
        self._lookup = _lookup_result("FOUND", status="new")


def _reconcile(runtime_obj, trading, *, requested=10.0, filled="0",
               lookup=None):
    client = _ReconClient(trading)
    if lookup is not None:
        client._lookup = lookup
    ex = _cancel_executor(runtime_obj, client=client)
    rec = _record()
    plan = ex._reconcile_for_retry(CANCEL_UUID, rec, requested)
    return plan, rec, client


class TestPostReadIsTheOnlyRetryAuthority:

    def test_b21_acknowledged_alone_does_not_authorise_a_replacement(
            self, runtime):
        """
        ACK MEANS ONE DELETE RETURNED NORMALLY. An order can sit in
        `pending_cancel` and still fill, so the acknowledgement says
        nothing about whether a replacement is safe.
        """
        rt, _ = runtime
        plan, rec, client = _reconcile(rt, _ReconTrading("pending_cancel"))
        assert client.cancelled == [CANCEL_UUID], "the DELETE was made"
        assert plan.allowed is False
        assert plan.reason == "cancel_unconfirmed_open"

    def test_b22_target_terminal_still_post_reads_and_separates_filled(
            self, runtime):
        """
        The boundary's TERMINAL collapses FILLED and dead into one answer.
        That is safe ONLY because the post-read separates them again before
        anything is retried.
        """
        rt, _ = runtime
        term = _lookup_result("FOUND", status="canceled")
        filled_plan, rec_f, client_f = _reconcile(
            rt, _ReconTrading("filled", filled="10"), lookup=term)
        assert client_f.cancelled == [], "TERMINAL issues no DELETE"
        assert filled_plan.already_filled is True
        assert rec_f.filled_qty == 10.0

        dead_plan, _, client_d = _reconcile(
            rt, _ReconTrading("canceled"), lookup=term)
        assert client_d.cancelled == []
        assert dead_plan.allowed is True and dead_plan.qty == 10.0

    @pytest.mark.parametrize("outcome", ["ABSENT", "INCONCLUSIVE",
                                         "PERMANENT_FAILURE"])
    def test_b23_b25_no_delete_and_no_retry_without_positive_evidence(
            self, runtime, outcome):
        """
        None of these three names an order, so none issues a DELETE, and an
        unreadable post-read then refuses. Absence in particular is never
        resend permission -- the PAPER known-missing probe that would be
        needed to read it that way is still outstanding.
        """
        rt, _ = runtime
        plan, _, client = _reconcile(rt, _ReconTrading(None),
                                     lookup=_lookup_result(outcome))
        assert client.cancelled == [], "no order was named, so none was cancelled"
        assert plan.allowed is False
        assert plan.reason == "cancel_unconfirmed_unreadable"

    def test_b26_a_post_read_fill_finalizes_and_never_replaces(self, runtime):
        rt, _ = runtime
        plan, rec, _ = _reconcile(rt, _ReconTrading("filled", filled="10"))
        assert plan.already_filled is True and plan.allowed is False
        assert rec.filled_qty == 10.0

    @pytest.mark.parametrize("status", ["canceled", "cancelled", "expired",
                                        "rejected"])
    def test_b27_a_trusted_dead_terminal_post_read_permits_the_retry(
            self, runtime, status):
        rt, _ = runtime
        plan, _, _ = _reconcile(rt, _ReconTrading(status))
        assert plan.allowed is True and plan.qty == 10.0

    @pytest.mark.parametrize("status", ["pending_cancel", "pending_replace",
                                        "replaced", "suspended", "new",
                                        "accepted", "partially_filled",
                                        "stopped", "done_for_day"])
    def test_b28_a_still_live_post_read_refuses(self, runtime, status):
        rt, _ = runtime
        plan, _, _ = _reconcile(rt, _ReconTrading(status))
        assert plan.allowed is False
        assert plan.reason == "cancel_unconfirmed_open"

    def test_b29_an_unreadable_post_read_refuses(self, runtime):
        rt, _ = runtime
        plan, _, _ = _reconcile(rt, _ReconTrading(None))
        assert plan.allowed is False
        assert plan.reason == "cancel_unconfirmed_unreadable"


# ---------------------------------------------------------------------------
# B41-B45  `stopped` and `done_for_day` are NOT terminal
# ---------------------------------------------------------------------------
#
# Alpaca documents `stopped` as "a trade is guaranteed for the order ... but
# has not yet occurred" and `done_for_day` as "will not receive further
# updates until the next trading day". Both were once in the dead set, which
# skipped the DELETE and authorised a replacement while the original could
# still execute. Every node below names its status LITERALLY rather than
# deriving it from the production set, so putting either status back into
# `_TERMINAL_DEAD_STATUSES` cannot silently move the expectation with it.

_NOT_DEAD = pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                                    ids=["stopped", "done_for_day"])


class _SameStatusTrading:
    """
    Every read of the ORIGINAL order says `status`: the pre-read, and the
    post-read after the DELETE. Unlike `_ReconTrading`, the pre-read is not
    forced live, so the decision to ENTER the protected cancellation is
    exercised by the status under test too.

    The DELETE snapshots the journal's record types at the moment it is
    sent, which is what proves PREPARED was durable before the mutation.
    """

    def __init__(self, status, journal_path, *, cancel_raises=None):
        self.status = status
        self.path = journal_path
        self.cancel_raises = cancel_raises
        self.reads = 0
        self.cancels = []
        self.journal_at_delete = None

    def get_order_by_id(self, oid):
        self.reads += 1
        o = _Order(oid=oid, qty="10")
        o.status = self.status
        return o

    def cancel_order_by_id(self, oid):
        self.journal_at_delete = [r.get("record_type")
                                  for r in _records(self.path)]
        self.cancels.append(oid)
        if self.cancel_raises is not None:
            raise self.cancel_raises


def _cancel_states(path):
    """`cancel_prepared`, then each cancel transition's state, in order."""
    out = []
    for r in _records(path):
        if r.get("record_type") == "cancel_prepared":
            out.append("cancel_prepared")
        elif r.get("record_type") == "cancel_transition":
            out.append(r["state"])
    return out


def _reconcile_same_status(runtime_obj, path, status, *, cancel_raises=None):
    trading = _SameStatusTrading(status, path, cancel_raises=cancel_raises)
    client = _ReconClient(trading)
    client._lookup = _lookup_result("FOUND", status=status)
    ex = _cancel_executor(runtime_obj, client=client)
    rec = _record()
    plan = ex._reconcile_for_retry(CANCEL_UUID, rec, 10.0)
    return plan, rec, client, trading


class TestStoppedAndDoneForDayAreNotTerminal:

    @_NOT_DEAD
    def test_b41_the_exact_lookup_is_active_not_terminal(self, runtime,
                                                         status):
        rt, _ = runtime
        ex = _cancel_executor(rt, client=_CancelClient(
            lookup=_lookup_result("FOUND", status=status)))
        out = ex._cancel_target_lookup(CANCEL_UUID)
        assert out.disposition is CancelTargetDisposition.ACTIVE
        assert out.broker_order_id == CANCEL_UUID

    @_NOT_DEAD
    def test_b42_the_protected_cancel_sends_one_delete_after_prepared(
            self, runtime, status):
        """
        NOT A NO-OP. A TERMINAL target is the one exemption that sends no
        DELETE; these statuses must earn the cancellation instead, with
        the durable PREPARED on disk before the request leaves.
        """
        rt, path = runtime
        client = _CancelClient(lookup=_lookup_result("FOUND", status=status))
        ex = _cancel_executor(rt, client=client)
        outcome = ex._protected_cancel(broker_order_id=CANCEL_UUID,
                                       symbol="SPY")
        assert outcome.disposition is CancelDisposition.MUTATED
        assert outcome.disposition is not CancelDisposition.TARGET_TERMINAL
        assert outcome.state is CancelJournalState.ACKNOWLEDGED
        assert client.cancelled == [CANCEL_UUID]
        assert client.events.index("lookup") < client.events.index(
            "cancel_order")
        assert _cancel_states(path) == ["cancel_prepared", "acknowledged"]

    @_NOT_DEAD
    def test_b43_a_still_same_status_post_read_refuses_and_revokes(
            self, runtime, status):
        """
        THE DOUBLE-FILL THIS SLICE CLOSES. Pre-read, exact lookup and
        post-read all report the status. The cancellation must be entered
        (exactly one DELETE, after a durable PREPARED), the retry refused
        as still open, and authority revoked: the original can still
        execute, and the next bar would otherwise submit over it.
        """
        rt, path = runtime
        plan, rec, client, trading = _reconcile_same_status(rt, path, status)
        assert trading.cancels == [CANCEL_UUID], "exactly one DELETE"
        assert trading.journal_at_delete == ["header", "cancel_prepared"], (
            "PREPARED must be durable before the DELETE is sent")
        assert _cancel_states(path) == ["cancel_prepared", "acknowledged"]
        assert plan.allowed is False
        assert plan.already_filled is False
        assert plan.reason == "cancel_unconfirmed_open"
        assert rec.status is not OrderStatus.CANCELLED
        assert rec.error == f"cancellation unconfirmed: status={status}"
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    @_NOT_DEAD
    def test_b44_a_refused_delete_still_refuses_and_revokes(self, runtime,
                                                            status):
        """
        A 422 is a recorded non-event, not proof of death. The target still
        reads the same status, so it can still execute: refuse and revoke.
        """
        rt, path = runtime
        plan, _, _, trading = _reconcile_same_status(
            rt, path, status, cancel_raises=_Status(422))
        assert trading.cancels == [CANCEL_UUID]
        assert _cancel_states(path) == ["cancel_prepared", "rejected"]
        assert plan.allowed is False
        assert plan.reason == "cancel_unconfirmed_open"
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    @_NOT_DEAD
    def test_b45_a_later_canceled_post_read_is_the_only_release(
            self, runtime, status):
        """
        Mirror control. The cancellation is entered because of the status;
        once the venue then reports `canceled` the target IS dead, so the
        retry is owed and authority is untouched. Proves the refusals
        above come from the status, not from a harness that always refuses.
        """
        rt, _ = runtime
        client = _ReconClient(_ReconTrading("canceled"))
        client._lookup = _lookup_result("FOUND", status=status)
        ex = _cancel_executor(rt, client=client)
        plan = ex._reconcile_for_retry(CANCEL_UUID, _record(), 10.0)
        assert client.cancelled == [CANCEL_UUID]
        assert plan.allowed is True and plan.qty == 10.0
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.ALLOWED)


# ---------------------------------------------------------------------------
# B30-B33  What the migration must not have changed
# ---------------------------------------------------------------------------

class TestReconciliationSemanticsPreserved:

    def test_b30_the_remainder_comes_from_broker_truth(self, runtime):
        """
        `requested_qty` is a SANITY REFERENCE ONLY. The remainder is
        `order_qty - filled`, both read off the broker, which is what stops
        a partial fill being retried in full.
        """
        rt, _ = runtime
        plan, rec, _ = _reconcile(rt, _ReconTrading("canceled", qty="10",
                                                    filled="4"),
                                  requested=10.0)
        assert plan.allowed is True
        assert plan.qty == 6.0, "10 filled 4 leaves 6, not 10"
        assert rec.filled_qty == 4.0

    def test_b31_the_sell_clamp_is_still_outside_the_cancel_lease(self):
        """
        The clamp reads the position, which blocks on the broker. It stays
        where it was -- after reconciliation, before the retry's own lease.
        """
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        recon = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                     and f.name == "_reconcile_for_retry")
        assert "_clamp_sell_retry_qty" not in ast.dump(recon), (
            "the clamp must not have migrated into the cancel path")
        callers = sorted(f.name for f in klass.body
                         if isinstance(f, ast.FunctionDef)
                         and any(isinstance(n, ast.Call)
                                 and isinstance(n.func, ast.Attribute)
                                 and n.func.attr == "_clamp_sell_retry_qty"
                                 for n in ast.walk(f)))
        assert callers == ["_submit_market_retry", "submit_order"], callers

    def test_b32_b33_the_retry_submit_is_separate_and_still_protected(self):
        """
        TWO OPERATIONS, TWO LEASES. `MutationLeaseManager.acquire` refuses a
        thread that already holds the lease, so nesting them would not
        merely be untidy -- it would raise.
        """
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        holders = sorted(f.name for f in klass.body
                         if isinstance(f, ast.FunctionDef)
                         and any(isinstance(n, ast.With)
                                 and "acquire" in ast.dump(n)
                                 for n in ast.walk(f)))
        # FULL D8: the attempt lease (site 4) is the third, separate holder.
        assert holders == ["_protected_cancel", "_protected_submit",
                           "run_d8_attempt"], holders
        cancel_fn = next(f for f in klass.body
                         if isinstance(f, ast.FunctionDef)
                         and f.name == "_protected_cancel")
        # CALLS, NOT TEXT. `_protected_cancel`'s docstring names its
        # submission twin in prose, so a substring test here would answer a
        # question about wording -- the exact defect that let three older
        # guards in this repository stay green through this migration.
        called = [n.func.attr for n in ast.walk(cancel_fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        assert "_protected_submit" not in called
        assert "submit_order" not in called


# ---------------------------------------------------------------------------
# B34-B36  Fail-closed
# ---------------------------------------------------------------------------

class TestProtectedCancelFailsClosed:

    def test_b34_dry_run_reaches_no_lookup_and_no_mutation(self, runtime):
        rt, path = runtime
        client = _CancelClient()
        ex = _cancel_executor(rt, client=client, dry_run=True)
        with pytest.raises(DryRunMutationError):
            ex._protected_cancel(broker_order_id=CANCEL_UUID, symbol="SPY")
        assert client.looked_up == [] and client.cancelled == []
        assert _states(path) == []

    def test_b35_a_directly_built_non_paper_executor_fails_closed(
            self, runtime):
        """
        The bootstrap refuses to build a LIVE runtime, which protects the
        ORCHESTRATOR-built executor and nothing else. A test or a future
        caller can construct this class directly.
        """
        rt, path = runtime
        client = _CancelClient(is_paper=False)
        ex = _cancel_executor(rt, client=client)
        with pytest.raises(ProtectedSubmissionError):
            ex._reconcile_for_retry(CANCEL_UUID, _record(), 10.0)
        assert client.cancelled == []
        assert _states(path) == []

    def test_b36_a_missing_capability_is_not_swallowed_by_reconciliation(
            self, runtime):
        """
        THE OLD SHAPE WOULD HAVE HIDDEN THIS. The raw cancel sat inside
        `except Exception: cancel_error = ...`, so a missing capability
        would have been recorded as an ordinary "cancellation unconfirmed"
        and the session would have carried on misconfigured.
        """
        rt, path = runtime
        client = _ReconClient(_ReconTrading("canceled"))
        ex = _cancel_executor(rt, client=client, capabilities=False)
        with pytest.raises(ProtectedSubmissionError):
            ex._reconcile_for_retry(CANCEL_UUID, _record(), 10.0)
        assert client.cancelled == []
        assert _states(path) == []


# ---------------------------------------------------------------------------
# B37-B40  AMBIGUOUS accounting
# ---------------------------------------------------------------------------

class TestAmbiguousCancellationAccounting:
    """
    AMBIGUITY FORBIDS A REPLACEMENT, NOT A READ.

    An earlier revision of this slice returned immediately on AMBIGUOUS,
    before the post-read, reasoning that nothing a read established could
    make continuing safe. That is true of the RETRY decision and false of
    everything else the post-read does: it is also what sets
    `record.filled_qty`, and skipping it put the record back to 0.0 on
    exactly the path where a late fill is most likely -- the under-reported
    exposure R2-B3a exists to prevent.
    """

    @staticmethod
    def _ambiguous(runtime_obj, after, *, qty="10", filled="0"):
        trading = _ReconTrading(after, qty=qty, filled=filled)
        trading.cancel_order_by_id = lambda oid: (_ for _ in ()).throw(
            _Boom("connection reset"))
        client = _ReconClient(trading)
        ex = _cancel_executor(runtime_obj, client=client)
        rec = _record()
        plan = ex._reconcile_for_retry(CANCEL_UUID, rec, 10.0)
        return plan, rec, client

    def test_b37_ambiguous_then_filled_records_the_fill_and_finalizes(
            self, runtime):
        rt, _ = runtime
        plan, rec, _ = self._ambiguous(rt, "filled", filled="10")
        assert rec.filled_qty == 10.0, (
            "positive evidence that the order filled must not be thrown "
            "away because the cancel outcome was ambiguous")
        assert plan.already_filled is True
        assert plan.allowed is False, "no replacement"
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    def test_b38_ambiguous_then_dead_terminal_records_but_never_retries(
            self, runtime):
        """
        THE ORDER IS DEAD AND A RETRY IS STILL FORBIDDEN. Positive evidence
        settles what became of THIS order; it says nothing about whether
        this process's own DELETE was applied, and authority is revoked.
        """
        rt, _ = runtime
        plan, rec, _ = self._ambiguous(rt, "canceled", filled="4")
        assert rec.filled_qty == 4.0
        assert plan.allowed is False
        assert plan.reason == "cancel_ambiguous"
        assert plan.filled_qty == 4.0 and plan.order_qty == 10.0
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    def test_b39_ambiguous_then_still_live_refuses(self, runtime):
        rt, _ = runtime
        plan, rec, _ = self._ambiguous(rt, "pending_cancel", filled="2")
        assert rec.filled_qty == 2.0
        assert plan.allowed is False
        assert plan.reason == "cancel_ambiguous", (
            "ambiguity is the stronger reason and is the one recorded")
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)

    def test_b40_ambiguous_then_unreadable_refuses_as_ambiguous(
            self, runtime):
        rt, _ = runtime
        plan, rec, _ = self._ambiguous(rt, None)
        assert plan.allowed is False
        assert plan.reason == "cancel_ambiguous", (
            "'could not re-read' and 'the venue may hold a cancellation we "
            "cannot account for' are different operator situations")
        assert rec.error == "cancellation ambiguous: authority revoked"
        assert (rt.mutation_lease_manager.authority.state
                is MutationAuthorityState.REVOKED)


# ===========================================================================
# S1-S26  STRUCTURAL GUARDS FOR THE PROTECTED CANCELLATION
# ===========================================================================

def _exec_tree():
    return ast.parse(pathlib.Path("core/order_executor.py").read_text())


def _exec_class():
    return next(n for n in _exec_tree().body
                if isinstance(n, ast.ClassDef) and n.name == "OrderExecutor")


def _method(name):
    return next(f for f in _exec_class().body
                if isinstance(f, ast.FunctionDef) and f.name == name)


def _attr_calls(node):
    return [n.func.attr for n in ast.walk(node)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]


def _callers_of(attr):
    return sorted(f.name for f in _exec_class().body
                  if isinstance(f, ast.FunctionDef)
                  and attr in _attr_calls(f))


class TestCancelArchitectureIsPinned:
    """
    EVERY ASSERTION HERE IS BY VALUE. Not `>= 1`, not a subset, not an
    allowlist a future module can add itself to. A guard that can be
    satisfied by growing is not a guard.
    """

    # -- S1-S2  one caller, one place ----------------------------------
    def test_s1_s2_exactly_one_production_cancel_caller(self):
        callers = []
        for f in sorted(pathlib.Path("core").glob("*.py")) + [
                pathlib.Path("main.py")]:
            if f.name == "cancel_boundary.py" or not f.exists():
                continue
            tree = ast.parse(f.read_text())
            enclosing = {}
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef):
                    for n in ast.walk(fn):
                        enclosing[id(n)] = fn.name
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "cancel"):
                    callers.append((f.name, enclosing.get(id(n))))
        assert callers == [("order_executor.py", "_protected_cancel")]

    # -- S3-S5, S19  the executor holds no permit machinery ------------
    def test_s3_s4_s5_s19_the_executor_owns_no_cancel_primitive(self):
        src = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(src)
        built = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)]
        assert "CancelBoundary" not in built
        assert "CancelPermitRegistry" not in built
        called = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        assert "grant" not in called
        assert "consume_before_cancel" not in called
        assert "CancelPermit" not in src, (
            "no permit symbol may appear, even in prose -- admission "
            "control belongs to the boundary")

    # -- S6, S15  orchestrator -----------------------------------------
    def test_s6_s15_the_orchestrator_passes_it_and_imports_nothing_new(self):
        src = pathlib.Path("core/orchestrator.py").read_text()
        tree = ast.parse(src)
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom) and n.module:
                mods.add(n.module)
            elif isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
        for banned in ("core.cancel_boundary", "core.cancel_permit",
                       "core.mutation_lease", "core.mutation_authority",
                       "core.submission_boundary", "core.submission_permit"):
            assert banned not in mods, banned
        assert "runtime.cancel_boundary" in src
        built = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name)]
        assert "CancelBoundary" not in built
        assert "CancelPermitRegistry" not in built

    # -- S7, S21-S22  reconciliation and the exact lookup --------------
    def test_s7_no_raw_cancel_call_remains_in_reconciliation(self):
        called = _attr_calls(_method("_reconcile_for_retry"))
        assert called.count("cancel_order_by_id") == 0
        assert called.count("_protected_cancel") == 1
        assert called.count("lookup_order_by_broker_order_id") == 0

    def test_s21_s22_the_exact_lookup_has_one_caller_and_it_is_the_adapter(
            self):
        """
        WAS "one caller". The startup cancellation reconciler is the
        second, and it reads the same primitive for the opposite moment:
        this suite's adapter reads BEFORE a DELETE to decide whether to
        send one, the reconciler reads AFTER a crash to decide whether an
        obligation is already discharged.

        WHAT THIS SUITE ACTUALLY OWNS IS THE SECOND ASSERTION, and it is
        unchanged: inside `OrderExecutor`, the exact lookup still has
        exactly ONE caller and it is still `_cancel_target_lookup`. A
        second reader appearing in this class -- reconciliation reaching
        for the lookup itself, say -- would still fail here.
        """
        users = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "alpaca_client.py":
                continue
            if "lookup_order_by_broker_order_id" in f.read_text():
                users.append(f.name)
        # Circuit-breaker L2-R2: the liquidation recovery reader is a third,
        # read-only module user outside `OrderExecutor`; the in-executor
        # assertion below is unchanged.
        # F12 S4: the in-lease inventory snapshot's by-ID observation is a
        # fourth read-only module user, outside `OrderExecutor`; the
        # in-executor assertion below is unchanged.
        assert users == ["cancel_reconciler.py", "liquidation_recovery.py",
                         "order_executor.py", "portfolio_snapshot.py"], users
        assert _callers_of("lookup_order_by_broker_order_id") == [
            "_cancel_target_lookup"]

    # -- S8-S9  the callback -------------------------------------------
    def test_s8_s9_the_callback_sets_the_sentinel_then_calls_the_wrapper(
            self):
        pc = _method("_protected_cancel")
        cb = next(n for n in ast.walk(pc)
                  if isinstance(n, ast.FunctionDef) and n is not pc)
        assert cb.name == "_cancel_exactly_once"
        # THE SENTINEL IS SET IMMEDIATELY BEFORE THE CALL, and nothing
        # executable separates them. `nonlocal` is a declaration, not a
        # statement that runs, so the assignment is the first thing the
        # callback does and the broker call is the second.
        body = [st for st in cb.body
                if not isinstance(st, (ast.Nonlocal, ast.Global))
                and not (isinstance(st, ast.Expr)
                         and isinstance(st.value, ast.Constant)
                         and isinstance(st.value.value, str))]
        assert isinstance(body[0], ast.Assign)
        assert [t.id for t in body[0].targets] == ["cancel_attempted"]
        assert body[0].value.value is True
        assert isinstance(body[1], ast.Expr) and isinstance(
            body[1].value, ast.Call), "the send is the very next statement"
        assert len(body) == 2, [ast.dump(n)[:40] for n in body]
        calls = _attr_calls(cb)
        assert calls == ["cancel_order"], (
            "the PUBLIC wrapper only -- `_trading.cancel_order_by_id` "
            "bypasses the rate limit and the single-attempt path")
        # and the wrapper is reached on the client, not the SDK handle
        attrs = [n.attr for n in ast.walk(cb) if isinstance(n, ast.Attribute)]
        assert "_trading" not in attrs

    # -- S10-S13  lease ordering ---------------------------------------
    def test_s10_s11_s12_every_revoke_is_inside_the_lease(self):
        pc = _method("_protected_cancel")
        withs = [n for n in ast.walk(pc) if isinstance(n, ast.With)]
        assert len(withs) == 1, "one lease, one block"
        total = _attr_calls(pc).count("revoke")
        inside = sum(1 for n in ast.walk(withs[0])
                     if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Attribute)
                     and n.func.attr == "revoke")
        assert total == inside == 3, (total, inside)
        # the post-send handler is a BaseException handler, not Exception
        handlers = [h for n in ast.walk(withs[0]) if isinstance(n, ast.Try)
                    for h in n.handlers]
        assert any(isinstance(h.type, ast.Name)
                   and h.type.id == "BaseException" for h in handlers)

    def test_s13_the_post_read_is_not_inside_the_cancel_lease(self):
        recon = _method("_reconcile_for_retry")
        assert not [n for n in ast.walk(recon) if isinstance(n, ast.With)], (
            "reconciliation holds no lease of its own; the only one on this "
            "path is inside `_protected_cancel`")
        assert _attr_calls(recon).count("_read_order") == 2

    # -- S14, S20  capability gates ------------------------------------
    def test_s14_s20_each_capability_gate_has_exactly_one_caller(self):
        assert _callers_of("_require_submission_capabilities") == [
            "_protected_submit"]
        assert _callers_of("_require_cancel_capabilities") == [
            "_protected_cancel"]
        # FULL D8 (contract P1): the D8 attempt checks PAPER too.
        assert _callers_of("_require_paper_for_protected_mutation") == [
            "_protected_cancel", "_protected_submit", "run_d8_attempt"]

    # -- S16-S18  the closed primitives --------------------------------
    @pytest.mark.parametrize("rel,digest", [
        ("core/cancel_boundary.py",
         "3886fcfbeb4cb565ba29d3205882d693de63d1a13124b451b7154a905ebce3b6"),
        ("core/cancel_permit.py",
         "1f01a590bbbb610494ee84e989b4c3de38af6ca1f331321d38528a5ecc5e694c"),
        # RE-PINNED BY CIRCUIT-BREAKER L2-C, under explicit owner
        # authorisation and pending independent re-review. The previous
        # digest, b459bac7d24b136a2386ac0637b50020c4c85010e5857ee3ab922def6ba6326b,
        # is the blob at 46bd2c9. The L2-C diff is additive only (+28/-0):
        # one import, one Optional field, one `LiquidationAuthorizer(owner=
        # self)` construction iff a lease manager exists, one read-only
        # property, and one `close()` call before the session is released.
        # The submission and cancellation composition is byte-unchanged.
        # RE-PINNED BY CIRCUIT-BREAKER L2-D2B, under explicit owner
        # authorisation and pending independent review. Previous digest
        # b2b91cd545a23643717e11aab8feb3755e6878411e155bce24c949ca917e206e is
        # the blob at a4d2b00. The diff (+34/-1) adds: one import, an
        # optional `liquidation_adapter` keyword, one lifecycle gate (always)
        # and one boundary (iff authority and an adapter), a read-only
        # `liquidation_boundary` property, and `close()` closing admission
        # first -- raising, with nothing closed, while a scope is active.
        # Submission and cancellation composition are byte-unchanged.
        # OWNER-APPROVED RE-PIN (D8 lifecycle; digest verified mechanically
        # from the file bytes, per this file's convention). Previous
        # digest dc11ee2bdfde4bd7aaa51717750195cae3b9b0637e6d4f3660d194f1845e7ab2
        # is the HEAD blob. The D8 lifecycle diff is additive only
        # (+40/-0): `import time`, one imported name
        # (LiquidationRuntimeBusyError) and three methods:
        # close_liquidation_admission_for_shutdown() (closes the EXISTING
        # liquidation lifecycle gate one-way, returns its active count),
        # liquidation_scopes_active() (read-only count) and
        # wait_liquidation_drained(timeout) (bounded sleep-poll; admits,
        # closes and releases nothing). Submission and cancellation
        # composition are byte-unchanged.
        # RE-PINNED (scratch FULL D8, owner-approved digest correction):
        # previous digest 295c8967df304103f79a1f20e8252a5f15e82c1eb9c67a90bc44fa86720b80ad
        # is the blob at 9fd1f6c. The D8 diff adds the coordinator, epoch
        # state and the one FAILED-epoch revoke; submission, cancellation
        # and liquidation composition are unchanged.
        ("core/mutation_runtime.py",
         "e7f011d9b0a58dabb542666f35ea0fc71f8c2dac96a8fca64c55df9824132c31"),
    ])
    def test_s16_s17_s18_the_closed_primitives_are_byte_identical(
            self, rel, digest):
        """
        PINNED BY DIGEST, NOT BY BEHAVIOUR. These three were reviewed,
        committed and pushed as closed units; this slice consumes them and
        may not edit them, and a digest is the only assertion that cannot
        be satisfied by an edit that happens to keep the tests passing.
        """
        import hashlib
        assert hashlib.sha256(
            pathlib.Path(rel).read_bytes()).hexdigest() == digest, rel

    # -- the lookup callable itself (closes the M3 hole) ---------------
    def test_the_boundary_receives_the_adapter_itself_not_a_cached_answer(
            self):
        """
        THE CALLABLE, NOT A VALUE. `boundary.cancel` must be handed the
        bound adapter so the read happens INSIDE the lease, where nothing
        can invalidate it before the DELETE. Passing a precomputed result
        -- or a lambda closing over one -- would restore exactly the stale
        outside-the-lease read this slice exists to remove, while leaving
        every behavioural assertion about dispositions still passing.
        """
        pc = _method("_protected_cancel")
        calls = [n for n in ast.walk(pc) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "cancel"]
        assert len(calls) == 1
        kw = {k.arg: k.value for k in calls[0].keywords}
        lookup = kw["lookup"]
        assert isinstance(lookup, ast.Attribute), ast.dump(lookup)
        assert lookup.attr == "_cancel_target_lookup"
        assert isinstance(lookup.value, ast.Name) and lookup.value.id == "self"
        # and nothing calls the adapter before the lease is taken
        withs = [n for n in ast.walk(pc) if isinstance(n, ast.With)]
        outside = [n for n in ast.walk(pc)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "_cancel_target_lookup"
                   and not any(n in ast.walk(w) for w in withs)]
        assert outside == [], "the adapter must not be invoked eagerly"

    # -- S23  the status table -----------------------------------------
    def test_s23_the_cancel_adapter_never_uses_the_broad_status_set(self):
        """
        `_CANCELLED_STATUSES` exists to tell fill polling when to stop
        waiting and includes `pending_cancel`, `pending_replace`,
        `replaced` and `suspended` -- none of which is dead. Using it for
        the cancel decision would skip a cancellation that is still needed.
        """
        adapter = _method("_cancel_target_lookup")
        names = {n.id for n in ast.walk(adapter) if isinstance(n, ast.Name)}
        assert "_CANCELLED_STATUSES" not in names
        assert {"_FILLED_STATUSES", "_TERMINAL_DEAD_STATUSES"} <= names

    # -- S24  the three reads ------------------------------------------
    def test_s24_the_three_reads_are_distinct_surfaces(self):
        recon = _method("_reconcile_for_retry")
        adapter = _method("_cancel_target_lookup")
        assert _attr_calls(recon).count("_read_order") == 2
        assert _attr_calls(adapter).count(
            "lookup_order_by_broker_order_id") == 1
        assert "get_order_by_id" not in _attr_calls(adapter), (
            "the adapter uses the exact by-id lookup, not the loose reader")

    # -- S25-S26  the duplicate-target premise --------------------------
    def test_s25_s26_reconciliation_still_has_exactly_one_call_site(self):
        """
        THE PREMISE THE DEFERRAL RESTS ON. Slice B adds no
        outstanding-cancel-by-target registry, and may not, because this
        consumer cannot re-enter for one broker id: one call site, one
        invocation per initial order, a retry that creates a different
        order, and a one-retry cap.
        """
        sites = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            for n in ast.walk(ast.parse(f.read_text())):
                if (isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "_reconcile_for_retry"):
                    sites.append(f.name)
        # F12 S4: exactly two call sites, one per send route, each in its
        # own method and each invoked once per initial order.
        assert sites == ["order_executor.py", "order_executor.py"], sites
        assert _callers_of("_reconcile_for_retry") == [
            "submit_order", "submit_reduction"]
        for caller in ("submit_order", "submit_reduction"):
            assert _attr_calls(_method(caller)).count(
                "_reconcile_for_retry") == 1, caller
        src = pathlib.Path("core/order_executor.py").read_text()
        assert 'order_type in ("market", "limit_retry")' in src, (
            "the one-retry cap is what stops a retry being retried, and it "
            "is half the reason this consumer cannot re-enter for one id")

    # -- the new defect, pinned structurally ---------------------------
    def test_ambiguity_can_never_reach_the_retry_planner(self):
        """
        `_plan_from_remaining` is the ONLY producer of `allowed=True`. The
        ambiguity refusal must dominate it on every path, which is a
        statement about order, not about values.
        """
        recon = _method("_reconcile_for_retry")
        def _index(pred):
            for i, st in enumerate(recon.body):
                if any(pred(n) for n in ast.walk(st)):
                    return i
            return None
        guard = _index(lambda n: isinstance(n, ast.Name)
                       and n.id == "cancel_ambiguous")
        planner = _index(lambda n: isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Attribute)
                         and n.func.attr == "_plan_from_remaining")
        assert guard is not None and planner is not None
        assert guard < planner, (
            "the ambiguity refusal must precede the retry planner")
        # and it is checked again, on the unreadable branch, before that
        assert _attr_calls(recon).count("_plan_from_remaining") == 1


# ===========================================================================
# F17 RC-1: THE MARKET RETRY'S UNPROVEN EXITS (M-0..M-6; R3 §5, §8.2.7)
# ===========================================================================

_SAME_ID = object()


class _UnprovenVenue(_Trading):
    """
    An echoing venue for ONE market retry, scripting what reads return.

    The retry is ACKNOWLEDGED (id and client order id echoed). Every later
    read -- poll or the single diagnostic read -- is answered by `answer`,
    a callable `(venue, oid) -> order` that may raise, or by a matching
    working order by default.
    """

    def __init__(self, answer=None):
        super().__init__(self._echo)
        self.answer = answer
        self.reads = []
        self.cid = None
        self.oid = None

    def _echo(self, req):
        self.cid = getattr(req, "client_order_id", None)
        self.oid = str(uuid.uuid4())
        return _Order(oid=self.oid, client_order_id=self.cid,
                      qty=getattr(req, "qty", "10"))

    def get_order_by_id(self, oid):
        self.reads.append(oid)
        if self.answer is None:
            return self.order()
        return self.answer(self, oid)

    def order(self, status="new", qty="10", filled="0", avg="0", *,
              oid=_SAME_ID, cid=_SAME_ID, **extra):
        order = _Order(oid=self.oid if oid is _SAME_ID else oid,
                       client_order_id=self.cid if cid is _SAME_ID else cid,
                       qty=qty)
        order.status = status
        order.filled_qty = filled
        order.filled_avg_price = avg
        for name, value in extra.items():
            setattr(order, name, value)
        return order


class _CountingAlerts:
    def __init__(self):
        self.calls = []

    def system_error(self, error, context="", traceback_str=""):
        self.calls.append(str(error))


class _CountingLog:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append(name)


class TestMarketRetryUnprovenExit:
    """
    EVERY MARKET-RETRY RESULT OTHER THAN FILLED IS UNPROVEN.

    The market SELL retry gets exactly the treatment the bounded retry gets
    (`tests/test_bounded_retry.py::TestBoundedRetryUnprovenExit`): revoke
    FIRST on any non-FILLED poll value (T-4/T-5), at most one
    identity-checked diagnostic read whose facts are text only, record
    PENDING and an alert. Nothing cancelled, resent or finalized; the
    journal intent stays ACKNOWLEDGED; FILLED is unchanged (M-0).
    """

    def _ex(self, runtime, venue, *, alerts=None):
        rt, _ = runtime
        ex = _executor(rt, client=_Client(venue, position=_Position("10")))
        ex._alert_manager = alerts if alerts is not None else (
            _CountingAlerts())
        ex._logger = _CountingLog()
        return ex

    @staticmethod
    def _authority(ex):
        return ex._mutation_lease_manager.authority

    @staticmethod
    def _spy_finalize(ex):
        calls = []
        ex._finalize_fill = lambda *a, **k: calls.append(a)
        return calls

    def _assert_unproven(self, ex, venue, result):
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

    @pytest.mark.parametrize("venue_status", [
        None, "canceled", "expired", "rejected", "pending_cancel",
        "pending_replace", "replaced", "done_for_day", "stopped",
        "suspended", "unknown"])
    def test_every_non_filled_poll_value_revokes_market(self, runtime,
                                                        venue_status):
        alerts = _CountingAlerts()
        if venue_status in (None, "unknown"):
            venue = _UnprovenVenue()
            ex = self._ex(runtime, venue, alerts=alerts)
            if venue_status == "unknown":
                sentinel = object()
                ex._poll_for_fill = lambda *a, **k: sentinel
            token = ("retry_not_filled:pending" if venue_status is None
                     else "retry_not_filled:unrecognised")
        else:
            venue = _UnprovenVenue(lambda v, oid: v.order(status=venue_status))
            ex = self._ex(runtime, venue, alerts=alerts)
            ex._timeout = 5
            token = "retry_not_filled:cancelled"

        result = _market(ex)

        self._assert_unproven(ex, venue, result)
        assert token in result.message
        assert alerts.calls, "an unproven exit must alert"

    @pytest.mark.parametrize("status", ["canceled", "expired", "rejected"])
    def test_status_is_pending_never_cancelled_market(self, runtime, status):
        venue = _UnprovenVenue(lambda v, oid: v.order(status=status))
        ex = self._ex(runtime, venue)
        ex._timeout = 5
        result = _market(ex)
        assert result.order_record.status is OrderStatus.PENDING, status
        assert result.order_record.status not in (
            OrderStatus.CANCELLED, OrderStatus.EXPIRED, OrderStatus.FAILED)

    def test_diagnostic_read_runs_after_revocation_market(self, runtime):
        states = []

        def answer(venue, oid):
            states.append(self._authority(ex).state)
            return venue.order()
        venue = _UnprovenVenue(answer)
        ex = self._ex(runtime, venue)
        _market(ex)
        assert states == [MutationAuthorityState.REVOKED]

    def test_concurrent_submit_during_diagnostic_read_is_refused_market(
            self, runtime):
        outcome = {}
        other = "0b5a4c3d-2e1f-4a0b-9c8d-7e6f5a4b3c2d"

        def other_thread():
            try:
                _bounded(ex, trade_id=other)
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

        venue = _UnprovenVenue(answer)
        ex = self._ex(runtime, venue)
        _market(ex)

        assert outcome["state"] is MutationAuthorityState.REVOKED
        assert outcome["finished"] and outcome["result"] == "halted"
        assert len(venue.submitted) == 1, "a second order reached the venue"

    def test_admitted_lease_completes_across_revocation_market(self,
                                                              runtime):
        venue = _UnprovenVenue()
        ex = self._ex(runtime, venue)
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

        _market(ex)

        assert sent == ["holder-send"], "an admitted lease was undone"
        with pytest.raises(MutationHaltError):
            with manager.acquire():
                pass

    def test_diagnostic_identity_mismatch_is_reported_as_class_only_market(
            self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="filled", filled="10", avg="123.45",
            oid=str(uuid.uuid4())))
        ex = self._ex(runtime, venue)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read identity_ID_MISMATCH" in result.message
        for leaked in ("venue reported", "123.45", "filled_qty 10"):
            assert leaked not in result.message, leaked

    def test_diagnostic_cid_mismatch_is_reported_as_class_only_market(
            self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="filled", filled="10", avg="123.45", cid="someone-else"))
        ex = self._ex(runtime, venue)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read identity_CID_MISMATCH" in result.message
        assert "venue reported" not in result.message
        assert "123.45" not in result.message

    def test_partial_snapshot_preserved_in_text_not_accounting_market(
            self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="partially_filled", qty="10", filled="4", avg="100.02"))
        ex = self._ex(runtime, venue)
        finalized = self._spy_finalize(ex)
        record = _record(filled_qty=3.0)

        result = _market(ex, record=record)

        self._assert_unproven(ex, venue, result)
        assert record.filled_qty == 3.0, "the snapshot wrote accounting"
        assert "retry order reported filled_qty 4 of 10" in result.message
        assert "prior fill 3" in result.message
        assert finalized == [] and "log_trade" not in ex._logger.calls

    def test_dead_partial_snapshot_never_labelled_cancelled_market(
            self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="canceled", qty="10", filled="4"))
        ex = self._ex(runtime, venue)
        finalized = self._spy_finalize(ex)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "filled_qty 4 of 10" in result.message
        assert "venue reported canceled" in result.message
        assert finalized == []

    def test_late_fill_snapshot_is_text_only_no_finalize_market(self,
                                                                runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="filled", qty="10", filled="10", avg="100.05"))
        ex = self._ex(runtime, venue)
        finalized = self._spy_finalize(ex)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "venue reported filled" in result.message
        assert "not accounted" in result.message
        assert finalized == [] and "log_trade" not in ex._logger.calls
        assert result.order_record.filled_qty == 0.0

    def test_one_diagnostic_read_and_no_finalize_or_log_trade_market(
            self, runtime):
        venue = _UnprovenVenue()
        ex = self._ex(runtime, venue)
        finalized = self._spy_finalize(ex)
        _market(ex)
        assert venue.reads == [venue.oid], "exactly one diagnostic read"
        assert finalized == [] and "log_trade" not in ex._logger.calls

    def test_malformed_quantities_reported_unparseable_market(self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="partially_filled", qty=None, filled="abc", avg="nan"))
        ex = self._ex(runtime, venue)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "filled_qty unparseable of not reported" in result.message
        assert "filled_avg_price unparseable" in result.message
        assert "filled_qty 0" not in result.message

    def test_diagnostic_read_exception_reported_class_only_market(
            self, runtime):
        def answer(v, oid):
            raise RuntimeError("SECRET broker body 0xdeadbeef")
        venue = _UnprovenVenue(answer)
        ex = self._ex(runtime, venue)
        result = _market(ex)
        self._assert_unproven(ex, venue, result)
        assert "diagnostic read UNREADABLE (RuntimeError)" in result.message
        assert "SECRET" not in result.message

    def test_interrupt_in_diagnostic_read_propagates_after_revocation_market(
            self, runtime):
        interrupt = KeyboardInterrupt()

        def answer(v, oid):
            raise interrupt
        venue = _UnprovenVenue(answer)
        ex = self._ex(runtime, venue)
        record = _record()
        with pytest.raises(KeyboardInterrupt) as raised:
            _market(ex, record=record)
        assert raised.value is interrupt
        assert self._authority(ex).state is MutationAuthorityState.REVOKED
        assert record.status is OrderStatus.SUBMITTED

    def test_no_cancel_no_resend_one_retry_cap_market(self, runtime):
        venue = _UnprovenVenue()
        ex = self._ex(runtime, venue)
        cancels = []
        ex._protected_cancel = lambda **k: cancels.append(k)
        record = _record()

        _market(ex, record=record)

        assert venue.cancels == [] and cancels == []
        assert len(venue.submitted) == 1
        assert record.order_type == "market"
        try:
            again = _market(ex, record=record)
        except MutationHaltError:
            again = None
        assert again is None or again.success is False
        assert len(venue.submitted) == 1, "the retry was retried"

    def test_journal_state_stays_acknowledged_market(self, runtime):
        _, path = runtime
        venue = _UnprovenVenue()
        ex = self._ex(runtime, venue)
        _market(ex)
        assert _states(path) == ["prepared", "acknowledged"]

    def test_filled_poll_unchanged_control_market(self, runtime):
        venue = _UnprovenVenue(lambda v, oid: v.order(
            status="filled", qty="10", filled="10", avg="100.05"))
        ex = self._ex(runtime, venue)
        ex._timeout = 5
        result = _market(ex)
        assert result.success is True
        assert result.order_record.status is OrderStatus.FILLED
        assert self._authority(ex).state is MutationAuthorityState.ALLOWED

    # -- R3 test 19: an interrupt in the retry poll (not enumerated in §8.2.7) --

    def test_interrupt_in_retry_poll_revokes_then_propagates_market(
            self, runtime):
        from core.order_executor import REVOKE_REASON_RETRY_UNPROVEN
        venue = _UnprovenVenue()
        ex = self._ex(runtime, venue)
        interrupt = KeyboardInterrupt()

        def poll(*_a, **_k):
            raise interrupt
        ex._poll_for_fill = poll

        with pytest.raises(KeyboardInterrupt) as raised:
            _market(ex)
        assert raised.value is interrupt
        snap = self._authority(ex).snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_RETRY_UNPROVEN
        assert venue.reads == [], "no diagnostics on an interrupt"
