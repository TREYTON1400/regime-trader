"""
tests/test_protected_submit.py

The first protected PAPER broker mutation (audit F17-6).

WHAT THIS SUITE IS ABOUT. `OrderExecutor.submit_order`'s INITIAL entry send
now goes through `SubmissionBoundary` under a `MutationLeaseManager` lease:
the intent is made durable before the order is sent, the broker is called
exactly once, the outcome is recorded, and an outcome that leaves the venue
state in doubt costs this process its mutation authority.

REAL PRIMITIVES, REAL JOURNAL, REAL LOCK. Every test here builds an actual
`MutationRuntime` over an actual temporary journal, so the boundary, the
permit registry, the lease manager and the authority are the same objects
production uses. A suite built on doubles would keep passing if the executor
stopped consulting any of them, which is the one regression that matters.

WHAT IS DELIBERATELY NOT PROTECTED YET. F17-7 moved the bounded BUY and
market SELL retry SUBMITS behind the same boundary, so the second broker
SUBMISSION this suite used to pin as unprotected no longer is -- `test_ps22`
now asserts the opposite, and `tests/test_protected_retry.py` owns the
retries' own coverage. What remains unprotected is the RECONCILIATION CANCEL
inside `_reconcile_for_retry`: a direct, unjournaled, unleased broker
mutation that one `submit_order` can still perform. `test_ps22c` pins it as
explicit debt. Cancel, replace, close and rebalance are likewise untouched.
**F17 remains OPEN.**
"""
from __future__ import annotations

import ast
import json
import pathlib
import tempfile
import threading

import pytest

from alpaca.trading.enums import OrderSide as AlpacaSide
from alpaca.trading.enums import TimeInForce as AlpacaTIF
from alpaca.trading.requests import LimitOrderRequest

from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode, MutationJournalError
from core.mutation_journal_record import JournalState
from core.mutation_journal_session import open_journal_session
from core.mutation_runtime import MutationRuntime
from core.order_executor import (
    DryRunMutationError,
    OrderExecutor,
    ProtectedSubmissionError,
)
from core.order_intent import IntentKind, encode_client_order_id, new_intent
from core.submission_permit import PermitState, SubmissionPermitError
from tests import f17_tripwire as tw

ACCOUNT = "acct-test-0001"
TRADE_ID = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"


# ---------------------------------------------------------------------------
# Doubles and fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Any socket use in this module is a bug; make it loud rather than slow."""
    import socket

    def _boom(*args, **kwargs):
        raise AssertionError("this suite must not reach the network")

    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)


class _Detonator(Exception):
    """Raised by a broker callable that must never be reached."""


class _Boom(Exception):
    """An arbitrary transport failure with no HTTP status -> AMBIGUOUS."""


class _Status(Exception):
    """A broker failure carrying an HTTP status code."""

    def __init__(self, status):
        super().__init__("broker returned %s" % status)
        self.status_code = status


class _Order:
    def __init__(self, oid="broker-1", client_order_id=None):
        self.id = oid
        self.client_order_id = client_order_id
        self.status = "new"
        self.qty = "10"
        self.filled_qty = "0"
        self.filled_avg_price = "0"


class _Trading:
    """
    A venue double that echoes the identity it was sent, as Alpaca does.

    `submit_order` is scripted by *behaviour*: a callable that receives the
    request and either returns an order or raises. Nothing else about the
    class decides an outcome, so each test states its own.
    """

    def __init__(self, behaviour=None):
        self.submitted = []
        self._behaviour = behaviour or (lambda req: _Order(
            client_order_id=getattr(req, "client_order_id", None)))

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        return self._behaviour(order_data)


class _Client:
    """The two facts F17 asks of a client, and a single-attempt relay."""

    def __init__(self, trading=None, *, is_paper=True):
        self._trading = trading if trading is not None else _Trading()
        self.is_paper = is_paper
        self.mutate_calls = 0

    def _mutate_once(self, fn, *args, **kwargs):
        self.mutate_calls += 1
        return fn(*args, **kwargs)

    def account_identity(self):
        return ACCOUNT


def _runtime(tmp_path, *, account_id=ACCOUNT):
    """One real `MutationRuntime` over a real journal under *tmp_path*."""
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


def _executor(runtime_obj, *, client=None, dry_run=False):
    return OrderExecutor(
        client if client is not None else _Client(),
        object(),                       # risk manager: unused on this path
        config={"broker": {"paper_trading": True}},
        dry_run=dry_run,
        submission_boundary=runtime_obj.submission_boundary,
        mutation_lease_manager=runtime_obj.mutation_lease_manager,
    )


def _request(symbol="SPY", qty=10.0, side=AlpacaSide.BUY,
             tif=AlpacaTIF.DAY, limit_price=100.5):
    return LimitOrderRequest(symbol=symbol, qty=qty, side=side,
                             time_in_force=tif, limit_price=limit_price)


def _intent(kind=IntentKind.ENTRY, ordinal=1, trade_id=TRADE_ID):
    return new_intent(trade_id, kind, ordinal)


def _records(path):
    """Every journal payload, in file order."""
    return [json.loads(line)["payload"]
            for line in pathlib.Path(path).read_text().splitlines()]


def _states(path):
    """
    The journal's state sequence, in file order.

    A PREPARED record carries no `state` field -- being written IS the
    prepared state -- while a transition carries the state it moved to. The
    header is not a state at all.
    """
    out = []
    for record in _records(path):
        kind = record.get("record_type")
        if kind == "prepared":
            out.append("prepared")
        elif kind == "transition":
            out.append(record["state"])
    return out


def _watch_order(manager, log):
    """
    Log `"revoke"` when authority is revoked and `"release"` when the lease
    is given up, so their ORDER is observable.

    THE ORDER IS THE PROPERTY, NOT THE END STATE. A revoke that happened
    after the lease released would leave authority REVOKED just the same,
    while a waiting thread had already been let through in between.
    `test_ps09` proves the same thing with two real threads; this makes it
    cheap to assert everywhere else.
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
        # `finally`, because the body raises on every post-send durability
        # failure -- which is exactly the case whose ordering matters most.
        try:
            with original_acquire(**kwargs) as lease:
                yield lease
        finally:
            log.append("release")

    authority.revoke = _revoke
    manager.acquire = _acquire


# ===========================================================================
# PS1  The clean path
# ===========================================================================

class TestAcknowledged:

    def test_ps01_safe_submit_records_prepared_then_acknowledged(self, runtime):
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)
        intent = _intent()

        outcome = ex._protected_initial_submit(
            intent=intent, order_req=_request())

        assert outcome.state is JournalState.ACKNOWLEDGED
        assert _states(path) == ["prepared", "acknowledged"]
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)
        assert rt.mutation_lease_manager.active is False

    def test_ps01b_prepared_is_durable_before_the_broker_is_called(self, runtime):
        """The ordering, observed from inside the broker callable itself."""
        rt, path = runtime
        seen = {}

        def _at_send(req):
            seen["states"] = _states(path)
            return _Order(client_order_id=req.client_order_id)

        ex = _executor(rt, client=_Client(_Trading(_at_send)))
        ex._protected_initial_submit(intent=_intent(), order_req=_request())

        assert seen["states"] == ["prepared"], (
            "PREPARED must be durable on disk before the venue is contacted")

    def test_ps01c_the_identity_is_the_boundarys_and_reaches_the_broker(
            self, runtime):
        rt, path = runtime
        trading = _Trading()
        ex = _executor(rt, client=_Client(trading))
        intent = _intent()

        outcome = ex._protected_initial_submit(
            intent=intent, order_req=_request())

        expected = encode_client_order_id(intent)
        assert outcome.client_order_id == expected
        assert trading.submitted[0].client_order_id == expected
        assert [r for r in _records(path)
                if r["record_type"] == "prepared"][0]["client_order_id"] == expected


# ===========================================================================
# PS2  Nothing is sent unless the intent is durable first
# ===========================================================================

class TestPreSendRefusals:

    def test_ps02_prepared_write_failure_never_reaches_the_broker(self, runtime,
                                                                  monkeypatch):
        rt, path = runtime

        def _detonate(req):
            raise _Detonator("the broker must not be reached")

        ex = _executor(rt, client=_Client(_Trading(_detonate)))
        monkeypatch.setattr(rt.session.writer, "append_prepared_at_next_seq",
                            lambda record: (_ for _ in ()).throw(
                                RuntimeError("disk full")))

        with pytest.raises(RuntimeError, match="disk full"):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), (
            "nothing was sent, so nothing was left in doubt")
        assert rt.mutation_lease_manager.active is False

    def test_ps26_missing_capabilities_refuse_before_anything(self, runtime):
        rt, path = runtime
        before = pathlib.Path(path).read_text()
        for kwargs in ({"submission_boundary": rt.submission_boundary},
                       {"mutation_lease_manager": rt.mutation_lease_manager},
                       {}):
            ex = OrderExecutor(_Client(), object(),
                               config={"broker": {}}, dry_run=False, **kwargs)
            with pytest.raises(ProtectedSubmissionError, match="constructed without"):
                ex._protected_initial_submit(intent=_intent(),
                                             order_req=_request())
        assert pathlib.Path(path).read_text() == before


# ===========================================================================
# PS3, PS23  Broker outcomes
# ===========================================================================

class TestBrokerOutcomes:

    @pytest.mark.parametrize("status", [400, 401, 403, 422])
    def test_ps03_definitive_rejection_records_rejected_and_keeps_authority(
            self, runtime, status):
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Status(status))))
        ex = _executor(rt, client=client)

        outcome = ex._protected_initial_submit(intent=_intent(),
                                               order_req=_request())

        assert outcome.state is JournalState.REJECTED
        assert _states(path) == ["prepared", "rejected"]
        assert client.mutate_calls == 1, "exactly one attempt, never a retry"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), (
            "a recorded rejection means the venue applied nothing")

    @pytest.mark.parametrize("failure,label", [
        (_Status(429), "429 is not retry permission"),
        (_Status(500), "5xx may have been applied"),
        (_Status(409), "409 may have been applied"),
        (_Status(404), "404 on a mutation is not proof of absence"),
        (_Boom("read timeout"), "no status at all"),
    ])
    def test_ps04_ps23_ambiguous_outcomes_revoke_authority(
            self, runtime, failure, label):
        rt, path = runtime
        released = []
        _watch_order(rt.mutation_lease_manager, released)
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(failure)))
        ex = _executor(rt, client=client)

        outcome = ex._protected_initial_submit(intent=_intent(),
                                               order_req=_request())

        assert outcome.state is JournalState.AMBIGUOUS, label
        assert _states(path) == ["prepared", "ambiguous"]
        assert client.mutate_calls == 1, "never resent"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert released == ["revoke", "release"], (
            "authority must be revoked before the lease is released")

    def test_ps04b_identity_mismatch_is_ambiguous_not_rejected(self, runtime):
        """A successful call that returns somebody else's order."""
        rt, path = runtime
        ex = _executor(rt, client=_Client(_Trading(
            lambda req: _Order(client_order_id="rt1-" + "0" * 32 + "-en-1"))))

        outcome = ex._protected_initial_submit(intent=_intent(),
                                               order_req=_request())

        assert outcome.state is JournalState.AMBIGUOUS
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)

    def test_ps04c_missing_broker_order_id_is_ambiguous(self, runtime):
        rt, path = runtime
        ex = _executor(rt, client=_Client(_Trading(
            lambda req: _Order(oid="", client_order_id=req.client_order_id))))

        outcome = ex._protected_initial_submit(intent=_intent(),
                                               order_req=_request())

        assert outcome.state is JournalState.AMBIGUOUS
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)


# ===========================================================================
# PS5-PS7, PS24  Post-send durability failure
# ===========================================================================

class TestPostSendDurabilityFailure:
    """
    THE CASE THE WHOLE SLICE TURNS ON. The boundary writes the outcome and
    RAISES if that write fails -- it holds no authority and cannot revoke.
    If the integration did not revoke here, this process would keep full
    mutation authority while holding an order its journal records only as
    PREPARED. Each test below drives one such failure.
    """

    def _break_transition(self, rt, monkeypatch):
        monkeypatch.setattr(
            rt.session.writer, "append_transition_at_next_seq",
            lambda record: (_ for _ in ()).throw(RuntimeError("fsync failed")))

    @pytest.mark.parametrize("behaviour,label", [
        (lambda req: _Order(client_order_id=req.client_order_id),
         "PS6 broker acknowledged"),
        (lambda req: (_ for _ in ()).throw(_Status(422)),
         "PS7 broker rejected definitively"),
        (lambda req: (_ for _ in ()).throw(_Boom("timeout")),
         "PS5 broker outcome ambiguous"),
        # THE STATUS-BEARING VARIANTS ARE NOT REDUNDANT. A sensitivity
        # mutant that revoked on every post-send failure EXCEPT one carrying
        # a particular HTTP status escaped a parametrisation that only ever
        # raised a status-less error. The revoke decision must depend on
        # WHETHER THE VENUE WAS CONTACTED and on nothing about the failure.
        (lambda req: (_ for _ in ()).throw(_Status(429)),
         "PS5b rate-limited, and 429 is never benign here"),
        (lambda req: (_ for _ in ()).throw(_Status(500)),
         "PS5c server error"),
        (lambda req: (_ for _ in ()).throw(_Status(422)),
         "PS5d definitive rejection carrying a status"),
    ])
    def test_ps05_ps06_ps07_durable_outcome_failure_revokes(
            self, runtime, monkeypatch, behaviour, label):
        rt, path = runtime
        released = []
        _watch_order(rt.mutation_lease_manager, released)
        client = _Client(_Trading(behaviour))
        ex = _executor(rt, client=client)
        self._break_transition(rt, monkeypatch)

        with pytest.raises(RuntimeError, match="fsync failed"):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED), label
        assert released == ["revoke", "release"], (
            "revocation must precede lease release: %s" % label)
        assert client.mutate_calls == 1
        assert _states(path) == ["prepared"], (
            "the journal honestly stops at PREPARED and replay will ask for "
            "reconciliation")

    @pytest.mark.parametrize("raised", [RuntimeError, KeyboardInterrupt,
                                        SystemExit])
    def test_ps24_any_post_send_exception_revokes_and_propagates(
            self, runtime, monkeypatch, raised):
        """
        `BaseException`, not `Exception`. A KeyboardInterrupt landing after
        the venue was contacted leaves the outcome exactly as unknown as a
        timeout does.
        """
        rt, path = runtime
        released = []
        _watch_order(rt.mutation_lease_manager, released)
        ex = _executor(rt, client=_Client(_Trading(
            lambda req: _Order(client_order_id=req.client_order_id))))
        monkeypatch.setattr(
            rt.session.writer, "append_transition_at_next_seq",
            lambda record: (_ for _ in ()).throw(raised("interrupted")))

        with pytest.raises(raised):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert released == ["revoke", "release"]

    def test_ps24b_a_pre_send_interrupt_does_not_revoke(self, runtime,
                                                        monkeypatch):
        """The sentinel's other side: nothing sent, nothing in doubt."""
        rt, path = runtime
        ex = _executor(rt, client=_Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Detonator("unreachable")))))
        monkeypatch.setattr(
            rt.session.writer, "append_prepared_at_next_seq",
            lambda record: (_ for _ in ()).throw(KeyboardInterrupt()))

        with pytest.raises(KeyboardInterrupt):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)


# ===========================================================================
# PS8, PS9, PS19, PS20  Life after a revocation
# ===========================================================================

class TestAfterRevocation:

    def test_ps08_a_later_mutation_is_refused_before_journal_or_broker(
            self, runtime):
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Boom("timeout"))))
        ex = _executor(rt, client=client)
        ex._protected_initial_submit(intent=_intent(), order_req=_request())

        lines_after_first = len(pathlib.Path(path).read_text().splitlines())
        calls_after_first = client.mutate_calls

        with pytest.raises(MutationHaltError):
            ex._protected_initial_submit(
                intent=_intent(trade_id="0a1b2c3d-4e5f-4a7b-8c9d-0e1f2a3b4c5d"),
                order_req=_request())

        assert client.mutate_calls == calls_after_first, "no second broker call"
        assert len(pathlib.Path(path).read_text().splitlines()) == (
            lines_after_first), "no second PREPARED record"

    def test_ps09_a_waiting_thread_wakes_into_the_refusal(self, runtime):
        """
        THE ORDERING PROOF THAT A SINGLE THREAD CANNOT GIVE. Equity and
        crypto bars arrive on different threads, so a second submission can
        genuinely be blocked on the lease while the first discovers an
        ambiguous outcome. If revocation happened after the lease released,
        this thread would wake, read ALLOWED and send.
        """
        rt, path = runtime
        entered = threading.Event()
        proceed = threading.Event()
        result = {}

        def _slow_ambiguous(req):
            entered.set()
            proceed.wait(5)
            raise _Boom("read timeout")

        client_a = _Client(_Trading(_slow_ambiguous))
        client_b = _Client()
        ex_a = _executor(rt, client=client_a)
        ex_b = _executor(rt, client=client_b)

        def _first():
            try:
                ex_a._protected_initial_submit(intent=_intent(),
                                               order_req=_request())
                result["a"] = "ambiguous"
            except BaseException as exc:            # pragma: no cover
                result["a"] = repr(exc)

        def _second():
            entered.wait(5)
            proceed.set()
            try:
                ex_b._protected_initial_submit(
                    intent=_intent(
                        trade_id="0a1b2c3d-4e5f-4a7b-8c9d-0e1f2a3b4c5d"),
                    order_req=_request(symbol="BTC/USD", tif=AlpacaTIF.GTC))
                result["b"] = "SENT"
            except MutationHaltError:
                result["b"] = "refused"
            except BaseException as exc:            # pragma: no cover
                result["b"] = repr(exc)

        ta = threading.Thread(target=_first)
        tb = threading.Thread(target=_second)
        ta.start(); tb.start(); ta.join(10); tb.join(10)

        assert result["a"] == "ambiguous"
        assert result["b"] == "refused", (
            "the waiter must wake into a revoked authority, not a window")
        assert client_b.mutate_calls == 0, "the waiter sent nothing"
        assert _states(path) == ["prepared", "ambiguous"], (
            "the waiter wrote no PREPARED record of its own")

    def test_ps19_the_identity_is_correlation_not_resend_permission(self,
                                                                    runtime):
        """
        The deterministic id makes an ambiguous order findable later. It is
        not a licence to send it again, and the permit says so.
        """
        rt, path = runtime
        intent = _intent()
        trading = _Trading()
        ex = _executor(rt, client=_Client(trading))
        ex._protected_initial_submit(intent=intent, order_req=_request())
        before = pathlib.Path(path).read_bytes()

        # F17 SLICE A: refused one step EARLIER than before, and more safely.
        # The parent build wrote a second durable PREPARED for this identity
        # and only then refused at the permit -- a journal replay refuses to
        # read. The writer now refuses that duplicate before any byte, so no
        # permit is touched and nothing reaches the venue.
        with pytest.raises(MutationJournalError) as excinfo:
            ex._protected_initial_submit(intent=intent, order_req=_request())
        assert encode_client_order_id(intent) in str(excinfo.value)
        assert pathlib.Path(path).read_bytes() == before
        assert len(trading.submitted) == 1
        assert _states(path) == ["prepared", "acknowledged"]
        # The identity's permit was spent by the first send and stays spent.
        with pytest.raises(SubmissionPermitError) as permit_exc:
            rt.submission_boundary.registry.grant(
                encode_client_order_id(intent))
        assert permit_exc.value.state is PermitState.CONSUMED

    def test_ps20_a_callback_that_swallows_the_error_still_cannot_send(
            self, runtime):
        """
        Both production callbacks wrap `submit_order` in `except Exception`,
        so a revocation is logged and the next bar tries again. Safety must
        not depend on the callback stopping: the next attempt is refused at
        admission, before any durable write and before any broker call.
        """
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Boom("timeout"))))
        ex = _executor(rt, client=client)
        ex._protected_initial_submit(intent=_intent(), order_req=_request())

        for n in range(3):
            try:
                ex._protected_initial_submit(
                    intent=_intent(
                        trade_id="0a1b2c3d-4e5f-4a7b-8c9d-0e1f2a3b4c5%d" % n),
                    order_req=_request())
            except Exception:                       # what the callback does
                pass

        assert client.mutate_calls == 1, "only the original attempt was sent"


# ===========================================================================
# PS10, PS11, PS25  Mode and dry-run guards
# ===========================================================================

class TestModeGuards:

    def test_ps10_a_live_client_is_refused_before_anything_happens(self,
                                                                   runtime):
        """
        Defence in depth: the bootstrap helper refuses a live client, but a
        direct construction never goes through it.
        """
        rt, path = runtime
        before = pathlib.Path(path).read_text()
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Detonator("live send"))),
            is_paper=False)
        ex = _executor(rt, client=client)

        with pytest.raises(ProtectedSubmissionError, match="did not resolve to PAPER"):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert client.mutate_calls == 0
        assert pathlib.Path(path).read_text() == before
        assert rt.mutation_lease_manager.active is False

    @pytest.mark.parametrize("value", [None, 1, "true", object()])
    def test_ps25_a_non_bool_mode_fails_closed(self, runtime, value):
        """`is not True`, not a truthiness test: a truthy stand-in is refused."""
        rt, path = runtime
        before = pathlib.Path(path).read_text()
        client = _Client(is_paper=value)
        ex = _executor(rt, client=client)

        with pytest.raises(ProtectedSubmissionError):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())
        assert pathlib.Path(path).read_text() == before

    def test_ps25b_an_unresolved_mode_propagates_rather_than_defaulting(
            self, runtime):
        rt, path = runtime

        class _Unresolved:
            """A client whose `__init__` never settled a trading mode."""

            def __init__(self):
                self._trading = _Trading()
                self.mutate_calls = 0

            @property
            def is_paper(self):
                raise RuntimeError("trading mode is unavailable")

            def _mutate_once(self, fn, *args, **kwargs):   # pragma: no cover
                raise AssertionError("must not be reached")

        ex = _executor(rt, client=_Unresolved())
        with pytest.raises(RuntimeError, match="trading mode is unavailable"):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

    def test_ps11_dry_run_refuses_before_the_paper_guard_and_the_journal(
            self, runtime):
        """
        Dry run writes no mutation record. A PREPARED record for an order
        that is never sent would be reported by replay as owing
        reconciliation forever.
        """
        rt, path = runtime
        before = pathlib.Path(path).read_text()
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Detonator("dry run send"))),
            is_paper=False)                      # would also fail the PAPER gate
        ex = _executor(rt, client=client, dry_run=True)

        with pytest.raises(DryRunMutationError):
            ex._protected_initial_submit(intent=_intent(),
                                         order_req=_request())

        assert client.mutate_calls == 0
        assert pathlib.Path(path).read_text() == before, "no journal bytes"
        assert rt.mutation_lease_manager.active is False
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED)


# ===========================================================================
# PS12  The record describes the order that was sent
# ===========================================================================

class TestRequestJournalIdentity:

    @pytest.mark.parametrize("symbol,tif,qty,limit", [
        ("SPY", AlpacaTIF.DAY, 10.0, 100.5),
        ("BTC/USD", AlpacaTIF.GTC, 0.25, 78440.0),
    ])
    def test_ps12_journal_fields_equal_the_broker_request_fields(
            self, runtime, symbol, tif, qty, limit):
        rt, path = runtime
        trading = _Trading()
        ex = _executor(rt, client=_Client(trading))
        request = _request(symbol=symbol, qty=qty, tif=tif, limit_price=limit)

        ex._protected_initial_submit(intent=_intent(), order_req=request)

        sent = trading.submitted[0]
        prepared = [r for r in _records(path)
                    if r["record_type"] == "prepared"][0]
        assert prepared["symbol"] == sent.symbol == symbol
        assert float(prepared["qty"]) == float(sent.qty) == qty
        assert prepared["side"] == sent.side.value
        assert prepared["order_type"] == sent.type.value
        assert prepared["time_in_force"] == sent.time_in_force.value == tif.value
        assert float(prepared["limit_price"]) == float(sent.limit_price) == limit
        assert prepared["client_order_id"] == sent.client_order_id

    def test_ps12b_the_object_recorded_is_the_object_sent(self, runtime):
        """Not an equal copy -- the same object, so drift is impossible."""
        rt, path = runtime
        trading = _Trading()
        ex = _executor(rt, client=_Client(trading))
        request = _request()

        ex._protected_initial_submit(intent=_intent(), order_req=request)

        assert trading.submitted[0] is request


# ===========================================================================
# PS13, PS14, PS18  End to end through the public method
# ===========================================================================

class TestPublicSubmitOrder:

    def _signal(self, symbol="SPY", side="buy"):
        from types import SimpleNamespace
        import pandas as pd
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        return SimpleNamespace(
            symbol=symbol, side=side, entry_price=100.0, stop_loss=95.0,
            regime_name="NEUTRAL", confidence=0.8,
            market_data_asof=pd.Timestamp(now), regime_asof=pd.Timestamp(now))

    def test_ps18_one_public_submit_makes_exactly_one_protected_attempt(
            self, runtime, monkeypatch):
        """
        Driven through `submit_order` so the whole normalisation chain runs
        ahead of the boundary, then pinned at the single-attempt relay.
        """
        rt, path = runtime
        client = _Client()
        ex = _executor(rt, client=client)
        monkeypatch.setattr(ex, "_refuse_if_stale_for_new_exposure",
                            lambda *a, **k: None)
        monkeypatch.setattr(ex, "_resolve_shares", lambda s, d: 10.0)
        monkeypatch.setattr(ex, "_initial_buy_limit_from_evidence",
                            lambda *a, **k: (100.5, None))
        monkeypatch.setattr(ex, "_crypto_quantity_refusal",
                            lambda *a, **k: None)
        monkeypatch.setattr(ex, "_poll_for_fill", lambda *a, **k: "filled")

        from unittest.mock import MagicMock

        from core.risk_manager import DecisionAction
        decision = MagicMock(); decision.approved = True
        decision.action = DecisionAction.ENTRY

        ex.submit_order(self._signal(), decision, intent=_intent())

        assert client.mutate_calls == 1
        assert _states(path) == ["prepared", "acknowledged"]

    def test_ps13_ps14_both_production_callbacks_reach_this_one_site(self):
        """
        Equity and crypto share the protected point, so one integration
        covers both. Asserted on the orchestrator's source rather than by
        running a websocket.
        """
        src = tw.code_only(
            (pathlib.Path(__file__).resolve().parents[1]
             / "core" / "orchestrator.py").read_text())
        tree = ast.parse(src)
        callers = sorted(
            fn.name for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            and any(isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "submit_order"
                    for n in ast.walk(fn)))
        assert callers == ["_on_bar", "_on_crypto_bar"], callers


# ===========================================================================
# PS15, PS16, PS17, PS22  Structural firewalls
# ===========================================================================

class TestStructuralFirewalls:

    EXEC = "core/order_executor.py"

    def _src(self):
        return (pathlib.Path(__file__).resolve().parents[1]
                / self.EXEC).read_text()

    def test_ps15_no_raw_journal_authority(self):
        code = tw.code_only(self._src())
        for forbidden in ("open_journal_session", "allow_create",
                          "default_journal_path", "provision_paper_journal",
                          "mutation_journal_provisioning",
                          "MutationJournalWriter", "replay_journal",
                          "classify_replay_eligibility", "append_prepared",
                          "append_transition", ".writer"):
            assert forbidden not in code, forbidden
        tw.assert_never_stamps_client_order_id(self._src(), self.EXEC)

    def test_ps16_no_mutation_runtime_ownership(self):
        code = tw.code_only(self._src())
        for forbidden in ("MutationRuntime", "mutation_runtime",
                          "replay_verdict", "runtime.close", ".session"):
            assert forbidden not in code, forbidden

    def test_ps16b_primitives_are_injected_and_never_constructed(self):
        tree = ast.parse(self._src())
        built = [n.func.id for n in ast.walk(tree)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id in ("SubmissionBoundary", "MutationLeaseManager",
                                   "MutationAuthority",
                                   "SubmissionPermitRegistry",
                                   "MutationRuntime")]
        assert built == [], built
        imported = {alias.name for n in ast.walk(tree)
                    if isinstance(n, ast.ImportFrom) for alias in n.names}
        assert not (imported & {"SubmissionBoundary", "MutationLeaseManager",
                                "MutationAuthority", "SubmissionPermitRegistry",
                                "MutationRuntime"}), sorted(imported)

    def test_ps17_no_retry_loop_wraps_the_boundary(self):
        """
        The protected core contains no loop and exactly one submit call.

        IT MOVED, AND THAT IS WHY IT MATTERS MORE (F17-7). This census used
        to watch `_protected_initial_submit`, which owned the only protected
        send. All three sends -- initial entry, bounded BUY retry, market
        SELL retry -- now share `_protected_submit`, so a loop or a second
        `_mutate_once` introduced here would multiply broker mutations on
        every path at once rather than on one.
        """
        tree = ast.parse(self._src())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_protected_submit")
        assert not [n for n in ast.walk(fn)
                    if isinstance(n, (ast.For, ast.While))], "no loop"
        submits = [n for n in ast.walk(fn)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "submit"]
        assert len(submits) == 1, "exactly one boundary call"
        mutates = [n for n in ast.walk(fn)
                   if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "_mutate_once"]
        assert len(mutates) == 1, "exactly one broker relay"

    def test_ps22_both_retry_sends_are_now_protected(self):
        """
        THE SLICE BOUNDARY THAT F17-6 PINNED HAS MOVED (F17-7).

        Its predecessor, `test_ps22_the_retry_send_is_still_unprotected`,
        asserted the opposite of this: that each retry helper named
        `_mutate_once` itself and reached no boundary. It said in its own
        docstring that it was "EXPECTED to be deleted by the slice that
        protects the retry". This is that slice, and this is that test,
        inverted rather than removed -- the gap it described is closed, and
        what replaces it is a pin that the closure holds.
        """
        tree = ast.parse(self._src())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        for name in ("_submit_bounded_retry", "_submit_market_retry"):
            fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == name)
            dumped = ast.dump(fn)
            assert "_mutate_once" not in dumped, (
                "%s regained a direct, unjournaled broker mutation" % name)
            assert "_protected_submit" in dumped, (
                "%s no longer routes through the protected core" % name)

    def test_ps22c_the_reconciliation_cancel_remains_unprotected(self):
        """
        EXPLICIT DEBT, NOT SAFE CLOSURE.

        `_reconcile_for_retry` cancels the timed-out order before a retry is
        considered. That cancel IS a broker mutation and it is still direct,
        unjournaled, unleased and not authority-gated. F17-7 protected the
        two retry SUBMITS and deliberately did not touch it: a cancel is not
        a submission, forcing it into the submission-shaped journal schema
        would be a lie about what happened, and a CANCEL primitive is a
        separate, primitive-dependent unit.

        THIS TEST EXISTS TO PREVENT SCOPE LAUNDERING. Without it, a reader
        seeing "retry protected" could reasonably conclude the whole retry
        MUTATION SEQUENCE is protected. It is not, and one public
        `submit_order` can still perform an unprotected cancel.
        """
        tree = ast.parse(self._src())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "_reconcile_for_retry")
        called = [n.func.attr for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)]
        # THE DEBT IS PAID, AND THE PIN IS INVERTED RATHER THAN DELETED.
        # This assertion used `"cancel_order_by_id" in ast.dump(fn)`, which
        # matches the DOCSTRING -- so it would have stayed green through
        # the very migration it existed to notice. Calls only.
        assert called.count("cancel_order_by_id") == 0, (
            "the raw reconciliation cancel is back; it must stay behind "
            "the protected helper")
        assert called.count("_protected_cancel") == 1
        # STILL NOT A SUBMISSION. A cancel has its own boundary, its own
        # record type and its own permit; routing it through the submission
        # path would be a lie about what happened, and that half of the
        # original pin is unchanged.
        assert "_protected_submit" not in ast.dump(fn), (
            "the reconciliation cancel was routed through the submission "
            "path -- a cancel is not a submission")
        assert called.count("_require_submission_capabilities") == 0

    def test_ps22b_exactly_one_method_holds_the_protected_capabilities(self):
        """
        ONE CONSUMER, WHICH IS STRICTER THAN BEFORE (F17-7).

        F17-6 pinned `_protected_initial_submit` as the sole method reaching
        the injected capabilities. Three sends are protected now, and the
        answer is still ONE: they all go through `_protected_submit`, so the
        capability surface did not widen when the protected surface did. A
        second name appearing here means some path grew its own copy of the
        submit policy, which is exactly the drift the shared core prevents.
        """
        tree = ast.parse(self._src())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        def _callers_of(gate):
            """
            Methods that CALL *gate*. Deliberately not a substring test on
            `ast.dump`: that form matches prose, and one method's docstring
            now names the other's gate, which would make this assertion
            answer a question about wording rather than about wiring.
            """
            out = []
            for f in klass.body:
                if not isinstance(f, ast.FunctionDef) or f.name == gate:
                    continue
                for n in ast.walk(f):
                    if (isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Attribute)
                            and n.func.attr == gate):
                        out.append(f.name)
                        break
            return sorted(out)

        assert _callers_of("_require_submission_capabilities") == [
            "_protected_submit"]

        # F17 SLICE B. A SECOND CAPABILITY, PINNED THE SAME WAY -- not a
        # widening of the first. Cancellation has its own boundary, its own
        # gate and its own single consumer, and the two are asserted
        # separately on purpose: folding them into one "mutation
        # capabilities" bag would mean an executor missing either could not
        # do the other, and would hide which one a future path reached for.
        assert _callers_of("_require_cancel_capabilities") == [
            "_protected_cancel"]


# ===========================================================================
# PS21  The shutdown argument this slice relies on
# ===========================================================================

class TestShutdownConditionalSafety:

    def test_ps21_a_writer_lost_mid_mutation_revokes_rather_than_resends(
            self, runtime):
        """
        NO QUIESCENCE BARRIER EXISTS YET, AND THIS IS WHY THAT IS SURVIVABLE.

        `MutationRuntime.close()` deliberately does not wait for a lease, so
        shutdown can close the journal while a protected mutation is in
        flight. The post-send write then fails -- and by the rule above, that
        revokes. The session ends needing reconciliation, which is the safe
        direction; what must never happen is a second send.
        """
        rt, path = runtime
        released = []
        _watch_order(rt.mutation_lease_manager, released)
        client = _Client()
        ex = _executor(rt, client=client)

        def _close_the_writer(record):
            raise RuntimeError("journal closed during shutdown")

        original = rt.session.writer.append_transition_at_next_seq
        rt.session.writer.append_transition_at_next_seq = _close_the_writer
        try:
            with pytest.raises(RuntimeError, match="journal closed"):
                ex._protected_initial_submit(intent=_intent(),
                                             order_req=_request())
        finally:
            rt.session.writer.append_transition_at_next_seq = original

        assert client.mutate_calls == 1, "nothing was resent"
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert released == ["revoke", "release"]
        assert _states(path) == ["prepared"], (
            "replay will report this as owing reconciliation, which is true")


# ===========================================================================
# RI1-RI4  The initial-outcome firewall
# ===========================================================================

class TestInitialOutcomeFirewall:
    """
    An initial outcome that is not ACKNOWLEDGED must never reach the fill
    poll, the retry reconciliation, or either retry send.

    WHY THIS IS THE MOST IMPORTANT ADJACENCY IN `submit_order`. Everything
    downstream of the initial send is built on the premise that a broker
    order exists and is knowable: `_poll_for_fill` reads it, then
    `_reconcile_for_retry` CANCELS it and, if it is confirmed dead, authorises
    a SECOND broker mutation. None of that is protected by F17 yet. So a
    REJECTED, AMBIGUOUS or unrecorded outcome that leaked past the guard would
    hand an unprotected retry path an order it cannot reason about -- with
    mutation authority already revoked in the ambiguous case.

    BEHAVIOURAL, NOT TEXTUAL. A sensitivity campaign previously mutated this
    guard two ways (`is REJECTED` instead of `is not ACKNOWLEDGED`, and
    `if False`) and BOTH ESCAPED, because the only tests that observed the
    outcome branch called the private helper and stopped there. These tests
    therefore drive the PUBLIC `submit_order` and replace all four downstream
    methods with detonators: the property is "nothing rang", not "the source
    reads a certain way".
    """

    FORBIDDEN = ("_poll_for_fill", "_reconcile_for_retry",
                 "_submit_bounded_retry", "_submit_market_retry")

    def _signal(self, symbol="SPY", side="buy"):
        from types import SimpleNamespace
        import pandas as pd
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        return SimpleNamespace(
            symbol=symbol, side=side, entry_price=100.0, stop_loss=95.0,
            regime_name="NEUTRAL", confidence=0.8,
            market_data_asof=pd.Timestamp(now), regime_asof=pd.Timestamp(now))

    def _armed_executor(self, rt, client, monkeypatch):
        """
        A real executor driven through the public path, with every
        post-initial-send step replaced by a detonator.

        ONLY NORMALISATION IS STUBBED, and only the parts that would
        otherwise need a quote feed and a venue rules resolver. The protected
        send, the boundary, the journal, the lease and the authority are all
        real, so the outcome branch under test is reached the way production
        reaches it.
        """
        rung = []
        ex = _executor(rt, client=client)
        monkeypatch.setattr(ex, "_refuse_if_stale_for_new_exposure",
                            lambda *a, **k: None)
        monkeypatch.setattr(ex, "_resolve_shares", lambda s, d: 10.0)
        monkeypatch.setattr(ex, "_initial_buy_limit_from_evidence",
                            lambda *a, **k: (100.5, None))
        monkeypatch.setattr(ex, "_crypto_quantity_refusal",
                            lambda *a, **k: None)

        def _detonator(name):
            def _boom(*args, **kwargs):
                rung.append(name)
                raise AssertionError("detonator reached: %s" % name)
            return _boom

        for name in self.FORBIDDEN:
            monkeypatch.setattr(ex, name, _detonator(name))
        return ex, rung

    def _submit(self, ex):
        from unittest.mock import MagicMock

        from core.risk_manager import DecisionAction
        decision = MagicMock()
        decision.approved = True
        decision.action = DecisionAction.ENTRY
        return ex.submit_order(self._signal(), decision, intent=_intent())

    # -- RI1 ---------------------------------------------------------------

    def test_ri1_rejected_initial_outcome_never_reaches_poll_or_retry(
            self, runtime, monkeypatch):
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(_Status(422))))
        ex, rung = self._armed_executor(rt, client, monkeypatch)

        result = self._submit(ex)

        assert rung == [], rung
        assert client.mutate_calls == 1, "exactly one broker attempt"
        assert _states(path) == ["prepared", "rejected"]
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.ALLOWED), (
            "a recorded definitive rejection means the venue applied nothing")
        # The public contract is unchanged: callers still receive a FillResult.
        assert result.success is False
        assert result.trade_id == TRADE_ID

    # -- RI2 ---------------------------------------------------------------

    @pytest.mark.parametrize("failure,label", [
        (_Boom("read timeout"), "transport failure with no status"),
        (_Status(429), "rate limited, which is never retry permission"),
    ])
    def test_ri2_ambiguous_initial_outcome_never_reaches_poll_or_retry(
            self, runtime, monkeypatch, failure, label):
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client(_Trading(
            lambda req: (_ for _ in ()).throw(failure)))
        ex, rung = self._armed_executor(rt, client, monkeypatch)

        result = self._submit(ex)

        assert rung == [], "%s: %s" % (label, rung)
        assert client.mutate_calls == 1
        assert _states(path) == ["prepared", "ambiguous"]
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"], (
            "authority must be revoked before the lease is released")
        assert result.success is False

    def test_ri2b_ambiguous_by_identity_mismatch_also_stops(
            self, runtime, monkeypatch):
        """
        The ambiguous cases reached through a SUCCESSFUL broker call are the
        dangerous ones here: `outcome.broker_order` is populated, so a guard
        that only refused on a missing order would let this one through into
        polling and the unprotected retry.
        """
        rt, path = runtime
        client = _Client(_Trading(
            lambda req: _Order(client_order_id="rt1-" + "0" * 32 + "-en-1")))
        ex, rung = self._armed_executor(rt, client, monkeypatch)

        result = self._submit(ex)

        assert rung == [], rung
        assert client.mutate_calls == 1
        assert _states(path) == ["prepared", "ambiguous"]
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert result.success is False

    # -- RI3 ---------------------------------------------------------------

    def test_ri3_unknown_initial_outcome_never_reaches_poll_or_retry(
            self, runtime, monkeypatch):
        """
        A state the integration does not recognise.

        THE DOUBLE SITS AT THE OUTPUT LAYER ONLY, and deliberately not in
        production: the real boundary runs, writes a real PREPARED record and
        makes the real single broker attempt, and only the returned
        `SubmissionOutcome` carries an unforeseen state. Production typing is
        not weakened to make this reachable.
        """
        from collections import namedtuple
        _Outcome = namedtuple(
            "_Outcome", "state client_order_id broker_order broker_order_id "
                        "exception observation")
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client()
        ex, rung = self._armed_executor(rt, client, monkeypatch)

        boundary = rt.submission_boundary
        real_submit = boundary.submit

        def _unforeseen(*args, **kwargs):
            real = real_submit(*args, **kwargs)
            return _Outcome(state=JournalState.UNRESOLVED,
                            client_order_id=real.client_order_id,
                            broker_order=real.broker_order,
                            broker_order_id=real.broker_order_id,
                            exception=None, observation=None)

        monkeypatch.setattr(boundary, "submit", _unforeseen)

        with pytest.raises(ProtectedSubmissionError, match="does not recognise"):
            self._submit(ex)

        assert rung == [], rung
        assert client.mutate_calls == 1
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED), "unknown state fails closed"
        assert ordered == ["revoke", "release"]

    # -- RI4 ---------------------------------------------------------------

    def test_ri4_post_send_durability_failure_never_reaches_poll_or_retry(
            self, runtime, monkeypatch):
        """
        The broker accepted the order and the journal could not record it.

        This is the case that most resembles a success from inside
        `submit_order`: the venue said yes. Falling through would poll an
        order whose acknowledgement was never made durable and then hand it
        to the unprotected retry path with authority already revoked.
        """
        rt, path = runtime
        ordered = []
        _watch_order(rt.mutation_lease_manager, ordered)
        client = _Client()
        ex, rung = self._armed_executor(rt, client, monkeypatch)
        monkeypatch.setattr(
            rt.session.writer, "append_transition_at_next_seq",
            lambda record: (_ for _ in ()).throw(RuntimeError("fsync failed")))

        with pytest.raises(RuntimeError, match="fsync failed"):
            self._submit(ex)

        assert rung == [], rung
        assert client.mutate_calls == 1, "exactly one broker attempt"
        assert _states(path) == ["prepared"], (
            "the journal stops at PREPARED and replay will ask for "
            "reconciliation")
        assert rt.mutation_lease_manager.authority.state is (
            MutationAuthorityState.REVOKED)
        assert ordered == ["revoke", "release"]

    # -- the detonators themselves -----------------------------------------

    def test_ri5_the_detonators_are_load_bearing(self, runtime, monkeypatch):
        """
        A POSITIVE CONTROL for RI1-RI4. If the detonators were installed on
        the wrong names, or on a copy of the executor, every test above would
        pass no matter what production did. A clean ACKNOWLEDGED submit takes
        the path the others must not, so at least one detonator MUST ring.
        """
        rt, path = runtime
        client = _Client()
        ex, rung = self._armed_executor(rt, client, monkeypatch)

        with pytest.raises(AssertionError, match="detonator reached"):
            self._submit(ex)

        assert rung == ["_poll_for_fill"], rung
        assert _states(path) == ["prepared", "acknowledged"]

    def test_ri5b_every_forbidden_name_exists_on_the_executor(self):
        """A detonator on a misspelled name would silently never ring."""
        for name in self.FORBIDDEN:
            assert callable(getattr(OrderExecutor, name, None)), name


# ===========================================================================
# The tripwire authority for this slice
# ===========================================================================

class TestProtectedSubmitOwnerAuthority:

    def test_the_owner_constant_is_pinned_by_value(self):
        assert tw.PROTECTED_SUBMIT_OWNER == "order_executor.py"
        assert tw.PROTECTED_SUBMIT_OWNER_REL == "core/order_executor.py"
        assert (pathlib.Path(__file__).resolve().parents[1]
                / tw.PROTECTED_SUBMIT_OWNER_REL).is_file()

    def test_the_owner_constant_is_a_single_literal_assignment(self):
        src = (pathlib.Path(__file__).resolve().parent
               / "f17_tripwire.py").read_text()
        tree = ast.parse(src)
        assigns = [n for n in tree.body if isinstance(n, ast.Assign)
                   and len(n.targets) == 1
                   and getattr(n.targets[0], "id", None)
                   == "PROTECTED_SUBMIT_OWNER"]
        assert len(assigns) == 1
        assert isinstance(assigns[0].value, ast.Constant)
        assert "*" not in assigns[0].value.value
        assert "?" not in assigns[0].value.value

    def test_the_four_authorities_are_distinct(self):
        names = [tw.COMPOSITION_ROOT, tw.PROVISIONING_MODULE,
                 tw.BOOTSTRAP_MODULE, tw.LIFECYCLE_OWNER,
                 tw.PROTECTED_SUBMIT_OWNER]
        assert len(set(names)) == len(names), (
            "each F17 authority names a DIFFERENT module; collapsing two "
            "would silently widen one of them: %s" % names)
        assert tw.PROTECTED_SUBMIT_OWNER != tw.LIFECYCLE_OWNER
        assert tw.PROTECTED_SUBMIT_OWNER != tw.COMPOSITION_ROOT
        assert tw.PROTECTED_SUBMIT_OWNER != tw.BOOTSTRAP_MODULE
        assert tw.PROTECTED_SUBMIT_OWNER != tw.PROVISIONING_MODULE
