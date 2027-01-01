"""
tests/test_in_process_outstanding_target.py -- F17 same-process safety.

THE DEFECT THIS PINS, STATED AS A SEQUENCE. A protected cancellation is
answered by the venue -- ACKNOWLEDGED or REJECTED -- and the exact read
that follows shows the target still capable of filling. The immediate
retry is refused, which was already correct and was never the problem.
The process then stays alive, the next bar computes its allocation from
FILLED positions, sees the same gap the un-filled order was meant to
close, and submits again while the old order can still execute. Both
orders can fill.

WHY A SEPARATE FILE. `tests/test_protected_retry.py` pins what ONE
protected retry does; this pins what the process may do AFTERWARDS, which
is a different question and needs a client double carrying the cancel and
exact-lookup surfaces that suite has no use for. Mixing them would make
both harder to read.

WHAT THIS DOES NOT CLAIM. Restart safety. `ACKNOWLEDGED` and `REJECTED`
remain non-blocking on replay until the settled-cancel journal slice
lands, and `TestRestartDebtIsStillOpen` asserts exactly that so no report
can quietly claim otherwise.

No broker anywhere: every journal is under `tmp_path` and every venue
answer is scripted.
"""
from __future__ import annotations

import ast
import pathlib
from datetime import datetime, timezone

import pytest

from core.alpaca_client import BrokerOrderLookupResult, OrderLookupOutcome
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import JournalMode
from core.mutation_journal_session import open_journal_session
from core.mutation_runtime import MutationRuntime
from core.cancel_boundary import CancelDisposition
from core.order_executor import (
    REVOKE_REASON_CANCEL_TARGET_UNRESOLVED, OrderExecutor,
    OrderRecord, OrderStatus, ProtectedSubmissionError)
from core.order_intent import IntentKind, OrderIntent

ACCOUNT = "acct-outstanding-0001"
TRADE_ID = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
TARGET = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
NOW = datetime(2026, 9, 22, 14, 30, tzinfo=timezone.utc)


class _Status(Exception):
    """A venue refusal carrying an HTTP status -- 422 classifies REJECTED."""

    def __init__(self, status):
        super().__init__("broker returned %s" % status)
        self.status_code = status


class _Order:
    def __init__(self, status="pending_cancel", qty="10", filled="0"):
        self.id = TARGET
        self.client_order_id = None
        self.status = status
        self.qty = qty
        self.filled_qty = filled
        self.filled_avg_price = "0"


class _Trading:
    def __init__(self, post_read):
        self._post_read = post_read
        self.submitted = []

    def submit_order(self, order_data=None):
        self.submitted.append(order_data)
        return _Order(status="new")

    def get_order_by_id(self, oid):
        if callable(self._post_read):
            return self._post_read()
        return self._post_read


class _Client:
    """
    Scripted venue for one cancellation and whatever follows it.

    `mutate_calls` is the number that matters: every broker MUTATION in
    this repository funnels through `_mutate_once` or `cancel_order`, so
    counting both is how a test asserts "nothing further reached the
    venue" rather than "a method was called".
    """

    def __init__(self, *, cancel, lookup, post_read):
        self._trading = _Trading(post_read)
        self.is_paper = True
        self.mutate_calls = 0
        self.cancel_calls = 0
        self.lookup_calls = 0
        self._cancel = cancel
        self._lookup = lookup

    # -- mutations ------------------------------------------------------
    def cancel_order(self, order_id):
        self.cancel_calls += 1
        if callable(self._cancel):
            return self._cancel(order_id)
        return self._cancel

    def _mutate_once(self, fn, *args, **kwargs):
        self.mutate_calls += 1
        return fn(*args, **kwargs)

    def cancel_all_orders(self):
        #: Ungated by design -- shutdown cleanup must survive a halt.
        self.mutate_calls += 1
        return 0

    # -- reads ----------------------------------------------------------
    def lookup_order_by_broker_order_id(self, order_id):
        self.lookup_calls += 1
        if callable(self._lookup):
            return self._lookup(order_id)
        return self._lookup

    def _with_retry(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)

    def _rate_limit(self):
        pass

    def get_position(self, symbol):
        return None

    def account_identity(self):
        return ACCOUNT


class _Assessment:
    approved = True
    adjusted_size = 10.0
    proposed_weight = 0.1
    decision_id = "rd-1"
    reason = None


class _Risk:
    def validate_trade(self, *a, **k):
        return _Assessment()

    def get_position_limit(self, *a, **k):
        return 1.0


def found(status):
    return BrokerOrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                   broker_order_id=TARGET,
                                   order={"status": status})


def not_found(outcome):
    return BrokerOrderLookupResult(outcome=outcome, broker_order_id=TARGET,
                                   order=None)


ACK = None                       # cancel_order returns -> ACKNOWLEDGED
REJECT = _Status(422)            # definitive refusal   -> REJECTED


def _client(*, answer, lookup=None, post_read=None):
    """`answer` is ACK (return) or REJECT (raise)."""
    def cancel(_oid):
        if isinstance(answer, BaseException):
            raise answer
        return answer
    return _Client(cancel=cancel,
                   lookup=lookup if lookup is not None else found("new"),
                   post_read=post_read if post_read is not None
                   else _Order(status="pending_cancel"))


@pytest.fixture
def runtime(tmp_path):
    path = tmp_path / "mj" / "paper" / "journal.jsonl"
    session = open_journal_session(
        mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=str(path), allow_create=True)
    rt = MutationRuntime(session=session)
    try:
        yield rt
    finally:
        rt.close()


def _executor(rt, client, *, capabilities=True):
    return OrderExecutor(
        client, _Risk(),
        config={"broker": {"paper_trading": True,
                           "order_timeout_seconds": 0,
                           "retry_as_market": True}},
        dry_run=False,
        now_fn=lambda: NOW,
        submission_boundary=rt.submission_boundary if capabilities else None,
        cancel_boundary=rt.cancel_boundary if capabilities else None,
        mutation_lease_manager=(rt.mutation_lease_manager if capabilities
                                else None),
    )


def _record():
    return OrderRecord(
        trade_id=TRADE_ID, symbol="SPY", side="buy", order_type="limit",
        qty=10.0, limit_price=100.0, stop_loss=95.0, take_profit=None,
        submitted_at=NOW, filled_at=None, filled_qty=0.0,
        filled_avg_price=0.0, status=OrderStatus.SUBMITTED,
        alpaca_order_id=TARGET, regime_at_entry="low_vol",
        confidence_at_entry=0.8, risk_decision_id="rd-1")


def _reconcile(ex):
    return ex._reconcile_for_retry(TARGET, _record(), 10.0)


class _Request:
    """
    A submission request carrying every field the real path consumes.

    WHY THIS IS NOT `object()`. An earlier revision of this file passed
    `object()` through a one-argument lambda, while the production
    contract calls `request_factory()` with NO arguments. A later
    submission therefore died on `TypeError` -- and then, once the arity
    was fixed, on a missing `.symbol` -- long before it could reach the
    fake venue. Every "no broker mutation reached the venue" assertion
    built on that helper was vacuous: it would have held just as well
    with the safety gate deleted. `TestTheCounterfactualHolds` is what
    now proves those assertions mean something, and it can only do that
    because this object survives the entire submission path.
    """

    def __init__(self):
        self.symbol = "SPY"
        self.side = "buy"
        self.type = "market"
        self.time_in_force = "day"
        self.qty = 2
        self.limit_price = None
        #: Stamped by the boundary before anything durable is written.
        self.client_order_id = None


def _request_factory():
    """The real contract: called with NO arguments."""
    return _Request()


def _reads(*orders):
    """
    A reader that answers successive reads with successive orders.

    NEEDED TO REACH `TARGET_TERMINAL` AT ALL. The boundary's disposition
    only matters when the PRE-read thought the order was live; if the
    pre-read already sees a dead order, `_reconcile_for_retry` never
    enters the cancellation flow and no disposition is produced. So the
    stale-pre-read shape -- live, then the boundary's exact read finds it
    terminal -- is the only way to exercise the exemption.
    """
    seq = list(orders)
    calls = {"n": 0}

    def read():
        calls["n"] += 1
        return seq[min(calls["n"], len(seq)) - 1]

    return read


def _fails_after_first_read(live="new"):
    """
    A reader that answers the PRE-read and then goes dark.

    `_reconcile_for_retry` reads once before deciding to cancel and once
    after. Only the second read is the settling evidence, so only the
    second one may fail.
    """
    calls = {"n": 0}

    def read():
        calls["n"] += 1
        if calls["n"] == 1:
            return _Order(status=live)
        return None

    return read


def _later_submission(ex, client):
    """
    Drive the next cycle's attempt through the real protected path.

    Returns `(halted, broker_mutations)`. `_protected_submit` is the
    single chokepoint every production submission reaches -- see
    `TestSubmitChokepoint` -- so refusing here is refusing everywhere.
    """
    before = client.mutate_calls + client.cancel_calls
    halted = False
    try:
        ex._protected_submit(
            intent=OrderIntent(TRADE_ID, IntentKind.ENTRY, 2),
            request_factory=_request_factory,
            where="next-cycle", symbol="SPY")
    except MutationHaltError:
        halted = True
    return halted, (client.mutate_calls + client.cancel_calls) - before


def _later_submission_attempt(ex, client):
    """The next cycle's attempt, which MUST be refused. Returns mutations."""
    halted, mutations = _later_submission(ex, client)
    assert halted, "the later submission was not refused at the chokepoint"
    return mutations


# ---------------------------------------------------------------------------
# The two load-bearing cases. Both must fail on the pushed parent.
# ---------------------------------------------------------------------------

class TestAcknowledgedLeavesNoLaterExposure:

    def test_ack_with_a_live_target_halts_later_submission(self, runtime):
        """
        ACK + `pending_cancel`. The venue took the DELETE; the order can
        still fill. Refusing this retry was never the gap -- the next
        submission was.
        """
        client = _client(answer=ACK)
        ex = _executor(runtime, client)
        plan = _reconcile(ex)

        assert plan.reason == "cancel_unconfirmed_open"
        assert not plan.allowed
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        assert _later_submission_attempt(ex, client) == 0

    def test_the_cancellation_itself_still_happened(self, runtime):
        """The halt is about what comes NEXT, not about refusing the DELETE."""
        client = _client(answer=ACK)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert client.cancel_calls == 1
        assert client.lookup_calls == 1, "one exact read under the lease"


class TestRejectedLeavesNoLaterExposure:
    """
    SEPARATE FROM ACK, DELIBERATELY. `_reconcile_for_retry` branches on
    `AMBIGUOUS` only, so ACK and REJECT share a code path today -- which
    is exactly why a parametrized pair could pass with one branch missing.
    These are distinct nodes asserting the same consequence independently.
    """

    def test_reject_with_a_live_target_halts_later_submission(self, runtime):
        client = _client(answer=REJECT)
        ex = _executor(runtime, client)
        plan = _reconcile(ex)

        assert plan.reason == "cancel_unconfirmed_open"
        assert not plan.allowed
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        assert _later_submission_attempt(ex, client) == 0

    def test_a_refused_delete_is_not_an_ambiguous_one(self, runtime):
        """
        REJECTED is a definitive answer about the REQUEST. It earns the
        halt for the same reason ACK does -- the TARGET is unproven -- not
        because the cancellation failed.
        """
        client = _client(answer=REJECT)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert "ambiguous" not in (_record().error or "")
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)


# ---------------------------------------------------------------------------
# The full same-process matrix.
# ---------------------------------------------------------------------------

#: THE BOUNDARY'S OWN LOOKUP DECIDES WHETHER A DELETE IS SENT AT ALL, so
#: it stays ACTIVE throughout the matrix below and the POST-READ is what
#: varies. That is the real shape of the defect: the DELETE was answered,
#: and the read that was supposed to settle the target did not.
UNPROVEN = [
    ("pending_cancel", _Order(status="pending_cancel")),
    ("new", _Order(status="new")),
    ("accepted", _Order(status="accepted")),
    ("partially_filled", _Order(status="partially_filled", filled="4")),
    ("unknown_status", _Order(status="wat")),
]

TERMINAL = [
    ("filled", _Order(status="filled", filled="10")),
    ("canceled", _Order(status="canceled")),
    ("expired", _Order(status="expired")),
]


class TestUnprovenTargetMatrix:

    @pytest.mark.parametrize("answer,label", [(ACK, "ack"), (REJECT, "reject")])
    @pytest.mark.parametrize("name,post", UNPROVEN,
                             ids=[u[0] for u in UNPROVEN])
    def test_every_unproven_outcome_halts(self, runtime, answer, label,
                                          name, post):
        client = _client(answer=answer, post_read=post)
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert not plan.allowed, (label, name)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED), (label, name)
        assert _later_submission_attempt(ex, client) == 0

    def test_an_unreadable_post_read_halts(self, runtime):
        """
        THE PRE-READ MUST SUCCEED OR NO DELETE IS SENT. Only the read that
        follows the cancellation fails here, which is the window that
        matters: the DELETE was answered and nothing settled the target.
        """
        calls = {"n": 0}

        def reader():
            calls["n"] += 1
            if calls["n"] == 1:
                return _Order(status="new")
            raise RuntimeError("transport")

        client = _client(answer=ACK, post_read=reader)
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert plan.reason == "cancel_unconfirmed_unreadable"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        assert _later_submission_attempt(ex, client) == 0

    def test_a_base_exception_during_the_post_read_halts_then_propagates(
            self, runtime):
        """
        `_read_order` swallows `Exception` and answers None, so the only
        thing that reaches the guard around it is a `BaseException` -- a
        Ctrl-C landing between an answered DELETE and the read that was
        going to settle the target. That leaves exactly the same live
        order, so authority must be revoked BEFORE the interrupt continues
        on its way. The original exception is re-raised unchanged: the
        halt is about future mutation, not about this failure.
        """
        calls = {"n": 0}

        def reader():
            calls["n"] += 1
            if calls["n"] == 1:
                return _Order(status="new")
            raise KeyboardInterrupt("operator")

        client = _client(answer=ACK, post_read=reader)
        ex = _executor(runtime, client)
        with pytest.raises(KeyboardInterrupt):
            _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        assert _later_submission_attempt(ex, client) == 0

    @pytest.mark.parametrize("qty,filled", [("0", "0"), ("bad", "0"),
                                            ("10", "11")],
                             ids=["zero_qty", "unusable_qty", "over_filled"])
    def test_unusable_broker_arithmetic_halts(self, runtime, qty, filled):
        """
        Terminality is unproven here too: the numbers cannot be believed,
        so the order's capacity to fill is unknown.
        """
        client = _client(answer=ACK,
                         post_read=_Order(status="new", qty=qty, filled=filled))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert not plan.allowed
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)


class TestPositiveTerminalIsNotPoisoned:
    """
    THE CONTROL THAT KEEPS THIS SLICE HONEST. A mechanism that halted on
    the healthy path would be safe and useless. Positive terminal evidence
    is exactly what the reconciler already trusts, and it must leave
    authority alone.
    """

    @pytest.mark.parametrize("answer,label", [(ACK, "ack"), (REJECT, "reject")])
    @pytest.mark.parametrize("name,post", TERMINAL,
                             ids=[t[0] for t in TERMINAL])
    def test_terminal_target_leaves_authority_intact(self, runtime, answer,
                                                     label, name, post):
        client = _client(answer=answer, post_read=post)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), (label, name)

    def test_a_filled_target_still_records_the_fill(self, runtime):
        client = _client(answer=ACK,
                         post_read=_Order(status="filled", filled="10"))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert plan.already_filled
        assert plan.filled_qty == 10.0
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)


class TestNoCancellationNoHalt:
    """A path that issued no DELETE must not be halted by this slice."""

    def test_an_already_terminal_order_is_never_cancelled_or_halted(self,
                                                                    runtime):
        client = _client(answer=ACK,
                         post_read=_Order(status="canceled"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert client.cancel_calls == 0, "the pre-read saw it was dead"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)


class TestNoDeleteWasSentAndTheTargetIsStillUnproven:
    """
    THE INDEPENDENT-REVIEW BLOCKER, NOW CLOSED.

    The boundary's own pre-DELETE lookup can end the operation before any
    request exists. `ABSENT`, `INCONCLUSIVE` and `PERMANENT_FAILURE` each
    map to a no-operation disposition: no permit consumed, no DELETE sent,
    nothing durable written.

    An earlier revision of this slice treated that as out of scope, on the
    reasoning that the invariant was about ANSWERED cancellations. That
    was wrong, and the review proved it by driving a real submission to
    the fake venue afterwards. The safety question is about overlapping
    EXECUTABLE EXPOSURE, not about HTTP request semantics: a target whose
    terminality was never established can fill whether or not this process
    managed to send a DELETE. This repository already says so in its own
    words -- `CancelBoundary` refuses to infer anything from a by-id
    absence, and `core/cancel_reconciler.py` states that ABSENT IS NOT
    RESOLUTION -- so leaving authority intact here contradicted the
    reconciler that was already shipped.
    """

    @pytest.mark.parametrize("outcome", [OrderLookupOutcome.ABSENT,
                                         OrderLookupOutcome.INCONCLUSIVE,
                                         OrderLookupOutcome.PERMANENT_FAILURE],
                             ids=["absent", "inconclusive", "permfail"])
    def test_a_no_operation_disposition_still_halts_when_unproven(
            self, runtime, outcome):
        """No DELETE, no proof, therefore no further exposure."""
        client = _client(answer=ACK, lookup=not_found(outcome),
                         post_read=_Order(status="new"))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)

        assert client.cancel_calls == 0, "no DELETE was sent"
        assert not plan.allowed, "the retry is still refused"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED), (
            "terminality was never established, so later exposure must be "
            "impossible -- this is the review finding")
        assert _later_submission_attempt(ex, client) == 0

    @pytest.mark.parametrize("outcome", [OrderLookupOutcome.ABSENT,
                                         OrderLookupOutcome.INCONCLUSIVE,
                                         OrderLookupOutcome.PERMANENT_FAILURE],
                             ids=["absent", "inconclusive", "permfail"])
    def test_a_no_operation_disposition_is_rescued_by_a_terminal_post_read(
            self, runtime, outcome):
        """
        THE TRIGGER IS TERMINALITY, SO POSITIVE EVIDENCE STILL RESCUES IT.
        No DELETE was sent, but the exact read that follows proves the
        order is dead. Nothing can overlap it, so authority is untouched.
        """
        client = _client(answer=ACK, lookup=not_found(outcome),
                         post_read=_Order(status="canceled"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert client.cancel_calls == 0
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), outcome

    @pytest.mark.parametrize("outcome", [OrderLookupOutcome.ABSENT,
                                         OrderLookupOutcome.INCONCLUSIVE,
                                         OrderLookupOutcome.PERMANENT_FAILURE],
                             ids=["absent", "inconclusive", "permfail"])
    def test_a_no_operation_disposition_with_an_unreadable_post_read_halts(
            self, runtime, outcome):
        """
        Unreadable is not proof either. THE READER MUST FAIL ONLY ON THE
        SECOND CALL: `_reconcile_for_retry` opens with its own pre-read,
        and a reader that fails immediately would return `order_unreadable`
        before any cancellation was ever attempted -- testing nothing.
        """
        client = _client(answer=ACK, lookup=not_found(outcome),
                         post_read=_fails_after_first_read())
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert plan.reason == "cancel_unconfirmed_unreadable"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED), outcome


class TestTargetTerminalEarnsNoHalt:
    """
    THE CONTROL THAT PROVES THE FIX IS TERMINALITY, NOT "EVERY NO-OP".

    `TARGET_TERMINAL` is the one disposition built from positive evidence:
    the boundary's exact read returned a status this module already trusts
    as final. Entering the cancellation flow earns no revocation by
    itself, or the mechanism would be safe and useless.
    """

    @pytest.mark.parametrize("status", ["canceled", "expired", "filled"])
    def test_a_terminal_target_sends_no_delete_and_does_not_halt(
            self, runtime, status):
        client = _client(answer=ACK, lookup=found(status),
                         post_read=_Order(
                             status=status,
                             filled="10" if status == "filled" else "0"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert client.cancel_calls == 0, "the target was already dead"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), status

    def test_a_stale_pre_read_still_reaches_the_terminal_disposition(
            self, runtime):
        """
        THE ONLY SHAPE THAT PRODUCES `TARGET_TERMINAL`. The pre-read is
        stale and says the order is live, so the cancellation flow is
        entered; the boundary's own exact read then finds it already dead
        and sends nothing.
        """
        client = _client(answer=ACK, lookup=found("canceled"),
                         post_read=_reads(_Order(status="new"),
                                          _Order(status="canceled")))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert client.cancel_calls == 0, "the boundary refused to send one"
        assert client.lookup_calls == 1, "the boundary did its own read"
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)

    def test_a_terminal_boundary_read_does_not_halt_on_a_bad_quantity_exit(
            self, runtime):
        """
        FLAG-SHAPE SENSITIVITY, AND THE REASON THIS TEST IS SHAPED ODDLY.
        On the healthy exits a wrongly-set trigger is invisible, because
        those exits revoke nothing. The `unusable_quantities` exit DOES
        revoke whenever the trigger is set, so routing a `TARGET_TERMINAL`
        disposition into it is what makes the exemption load-bearing: if
        the trigger is ever widened to every disposition, or initialised
        True, this fails and the terminal controls alone would not.
        """
        client = _client(answer=ACK, lookup=found("canceled"),
                         post_read=_reads(_Order(status="new"),
                                          _Order(status="canceled",
                                                 qty="0")))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert plan.reason == "unusable_quantities"
        assert client.cancel_calls == 0
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), (
            "TARGET_TERMINAL is positive proof; entering the cancellation "
            "flow earns no revocation by itself")

    def test_no_cancellation_at_all_does_not_halt_on_a_bad_quantity_exit(
            self, runtime):
        """
        The same sensitivity for the path that never enters the
        cancellation flow: the pre-read already saw a dead order.
        """
        client = _client(answer=ACK,
                         post_read=_Order(status="canceled", qty="0"))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)
        assert plan.reason == "unusable_quantities"
        assert client.cancel_calls == 0
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)


class TestTheCounterfactualHolds:
    """
    THE HELPER MUST BE ABLE TO REACH THE VENUE, or every "0 mutations"
    assertion in this file is vacuous. This is the test the independent
    review's finding demanded: with the gate open the submission really
    lands, so with the gate closed its absence means something.
    """

    def test_an_unhalted_process_really_does_reach_the_broker(self, runtime):
        client = _client(answer=ACK, post_read=_Order(status="canceled"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), "control: nothing revoked"

        halted, mutations = _later_submission(ex, client)
        assert not halted
        assert mutations == 1, (
            "the fake must be reachable; if this is 0 the helper is broken "
            "and every halt assertion in this file proves nothing")
        assert client._trading.submitted, "the request reached submit_order"

    def test_the_request_factory_takes_no_arguments(self):
        """Pins the contract the earlier helper got wrong."""
        import inspect
        sig = inspect.signature(_request_factory)
        assert not sig.parameters
        req = _request_factory()
        for field in ("symbol", "side", "type", "time_in_force", "qty"):
            assert getattr(req, field) is not None, field


class TestEveryDispositionIsClassified:
    """
    §36. THE INVARIANT, STATED OVER THE WHOLE ENUM.

    The defect this correction fixes was not a coding slip; it was a
    disposition that nobody had classified. `TARGET_ABSENT`,
    `LOOKUP_INCONCLUSIVE` and `LOOKUP_PERMANENT_FAILURE` were treated as
    "not a DELETE, therefore not my problem", and the safety question --
    can this target still execute? -- was never asked of them.

    So the classification is written down here, over every member, and the
    first test fails if the enum grows. A new disposition cannot default
    into "safe": someone has to come here and say which it is.
    """

    #: A = terminality POSITIVELY PROVEN, so no halt is earned.
    #: B = terminality UNPROVEN, so an unresolved exit must halt.
    TERMINALITY = {
        CancelDisposition.MUTATED: "B",
        CancelDisposition.TARGET_TERMINAL: "A",
        CancelDisposition.TARGET_ABSENT: "B",
        CancelDisposition.LOOKUP_INCONCLUSIVE: "B",
        CancelDisposition.LOOKUP_PERMANENT_FAILURE: "B",
    }

    def test_no_disposition_is_unclassified(self):
        assert set(self.TERMINALITY) == set(CancelDisposition), (
            "a CancelDisposition was added or removed. Classify it here as "
            "A (positively proven terminal) or B (unproven), and add its "
            "behavioural row below. There is no safe default.")

    def test_exactly_one_disposition_is_positive_proof(self):
        proven = [d for d, k in self.TERMINALITY.items() if k == "A"]
        assert proven == [CancelDisposition.TARGET_TERMINAL]

    def test_the_production_exemption_names_that_same_member(self):
        """
        The production trigger is written as `is not TARGET_TERMINAL`, so
        the exemption is a single named member rather than a list the
        enum can outgrow. Pinned structurally so a rewrite into a
        membership test against several members is visible here.
        """
        src = pathlib.Path("core/order_executor.py").read_text()
        assert ("target_unproven = (\n"
                "                outcome.disposition\n"
                "                is not CancelDisposition.TARGET_TERMINAL)"
                ) in src

    @pytest.mark.parametrize("outcome,disposition", [
        (OrderLookupOutcome.ABSENT, CancelDisposition.TARGET_ABSENT),
        (OrderLookupOutcome.INCONCLUSIVE,
         CancelDisposition.LOOKUP_INCONCLUSIVE),
        (OrderLookupOutcome.PERMANENT_FAILURE,
         CancelDisposition.LOOKUP_PERMANENT_FAILURE),
    ], ids=["absent", "inconclusive", "permfail"])
    def test_every_unproven_disposition_halts_on_an_unresolved_exit(
            self, runtime, outcome, disposition):
        """Row B of the table, driven end to end rather than asserted."""
        assert self.TERMINALITY[disposition] == "B"
        client = _client(answer=ACK, lookup=not_found(outcome),
                         post_read=_Order(status="new"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED), disposition
        assert _later_submission_attempt(ex, client) == 0

    def test_the_proven_disposition_does_not_halt(self, runtime):
        """Row A, the exemption."""
        client = _client(answer=ACK, lookup=found("canceled"),
                         post_read=_Order(status="canceled"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED)


class TestRevokeReasonIsTheTargetCondition:
    """
    §18. The reason an operator reads must describe the TARGET, and must
    stay true on the paths where no DELETE was ever sent.
    """

    def test_the_constant_describes_an_attempt_not_an_answer(self):
        reason = REVOKE_REASON_CANCEL_TARGET_UNRESOLVED
        assert "attempt" in reason
        assert "prove" in reason or "proven" in reason
        assert "answered" not in reason, (
            "the reason is used on no-operation paths where nothing was "
            "answered, so it must not claim a DELETE was")

    def test_the_constant_carries_no_broker_or_exception_detail(self):
        reason = REVOKE_REASON_CANCEL_TARGET_UNRESOLVED
        for leak in ("422", "http", "Exception", "Error", "traceback",
                     "alpaca", "{", "%s"):
            assert leak.lower() not in reason.lower(), leak

    @pytest.mark.parametrize("lookup,label", [
        (None, "ack_delete_sent"),
        (not_found(OrderLookupOutcome.ABSENT), "no_delete_absent"),
        (not_found(OrderLookupOutcome.INCONCLUSIVE), "no_delete_inconc"),
        (not_found(OrderLookupOutcome.PERMANENT_FAILURE), "no_delete_perm"),
    ], ids=["ack", "absent", "inconclusive", "permfail"])
    def test_the_recorded_reason_is_the_target_reason(self, runtime,
                                                      lookup, label):
        client = _client(answer=ACK, lookup=lookup,
                         post_read=_Order(status="new"))
        ex = _executor(runtime, client)
        _reconcile(ex)
        snap = runtime.mutation_authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED, label
        assert snap.reason == REVOKE_REASON_CANCEL_TARGET_UNRESOLVED, label


class TestAmbiguousKeepsItsOwnReason:
    """
    §12/§27. Ambiguity already revokes under the lease, with a reason that
    tells an operator to go looking for a DELETE of unknown fate. The new
    terminality trigger must not overwrite it merely because terminality
    is also unknown -- that would destroy the more specific diagnosis.
    """

    def test_an_ambiguous_cancellation_keeps_the_ambiguous_reason(self,
                                                                  runtime):
        client = _client(answer=_Status(500), post_read=_Order(status="new"))
        ex = _executor(runtime, client)
        plan = _reconcile(ex)

        assert plan.reason == "cancel_ambiguous"
        snap = runtime.mutation_authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason != REVOKE_REASON_CANCEL_TARGET_UNRESOLVED, (
            "the ambiguous diagnosis is the more specific one and must win")
        assert _later_submission_attempt(ex, client) == 0


class TestCapabilityFailureFailsClosed:

    def test_a_missing_lease_manager_refuses_rather_than_skipping(self,
                                                                  runtime):
        """
        The design flagged a bad shape -- swallow the capability error and
        return -- which would leave authority ALLOWED at the exact moment
        it must not be. Refusing is the only honest answer.
        """
        client = _client(answer=ACK)
        ex = _executor(runtime, client)
        ex._mutation_lease_manager = None
        with pytest.raises(ProtectedSubmissionError, match="cannot be revoked"):
            ex._revoke_for_unresolved_cancel_target()


# ---------------------------------------------------------------------------
# Structural proofs.
# ---------------------------------------------------------------------------

def _core_tree(rel):
    return ast.parse(pathlib.Path(rel).read_text())


class TestSubmitChokepoint:
    """
    WHY AN EXECUTOR-LEVEL TEST IS A NEXT-BAR TEST. The behavioural cases
    above drive `_protected_submit` directly. That is the same object both
    bar threads reach, and this class proves the reachability rather than
    asserting it.
    """

    def test_every_submission_entry_point_reaches_protected_submit(self):
        tree = _core_tree("core/order_executor.py")
        klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        owners = set()
        for fn in klass.body:
            if isinstance(fn, ast.FunctionDef) and any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "_protected_submit"
                    for n in ast.walk(fn)):
                owners.add(fn.name)
        # F12 S4: `submit_reduction` is the fourth owner. It is inactive
        # (no production caller) and is NOT reachable from the ENTRY path.
        assert owners == {"_protected_initial_submit", "_submit_bounded_retry",
                          "_submit_market_retry", "submit_reduction"}
        entry_owners = owners - {"submit_reduction"}
        submit = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == "submit_order")
        called = {n.func.attr for n in ast.walk(submit)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        assert entry_owners <= called, (
            "submit_order must reach every ENTRY protected entry point")
        assert "submit_reduction" not in called, (
            "the ENTRY path must never reach the reduction route")

    def test_both_bar_handlers_submit_only_through_the_executor(self):
        """
        Equity and crypto callbacks run on separate daemon threads. Neither
        may reach a raw broker submission; both must go through
        `order_executor.submit_order`, which funnels into the gate above.
        """
        tree = _core_tree("core/orchestrator.py")
        klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
                     and n.name == "Orchestrator")
        for handler in ("_on_bar", "_on_crypto_bar"):
            fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                      and f.name == handler)
            called = {n.func.attr for n in ast.walk(fn)
                      if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Attribute)}
            assert "submit_order" in called, handler
            for raw in ("_mutate_once", "submit_market_order",
                        "submit_limit_order", "submit_bracket_order",
                        "execute_rebalance"):
                assert raw not in called, (handler, raw)


class TestMutationPathCensus:
    """
    THE STANDING PRECONDITION FOR THIS MECHANISM. Global authority
    revocation is only sufficient while every EXPOSURE-INCREASING path is
    gated. It does NOT gate every mutation, and saying so plainly is the
    point: the ungated reachable ones are exposure-REDUCING, which is why
    a halt does not strand a flatten or a shutdown.
    """

    MUTATIONS = ("submit_order", "replace_order", "cancel_order",
                 "cancel_order_by_id", "cancel_all_orders", "close_position",
                 "close_all_positions", "liquidate", "liquidate_all",
                 "_mutate_once")

    @staticmethod
    def _sites():
        found = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            tree = ast.parse(f.read_text())
            owner = {}
            for fn in ast.walk(tree):
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for n in ast.walk(fn):
                        owner.setdefault(id(n), fn.name)
            for n in ast.walk(tree):
                if (isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr in TestMutationPathCensus.MUTATIONS):
                    found.append((f.name, owner.get(id(n)), n.func.attr))
        return sorted(set(found))

    def test_the_gated_submission_sites_are_exactly_these(self):
        gated = {(m, fn) for m, fn, _ in self._sites()
                 if fn in ("_protected_submit", "_protected_cancel")}
        assert gated == {("order_executor.py", "_protected_submit"),
                         ("order_executor.py", "_protected_cancel")}

    def test_no_new_exposure_increasing_site_is_ungated(self):
        """
        A future raw submit anywhere becomes visible here. The allowed
        ungated set is pinned by value and every member is either
        exposure-reducing or has zero production callers.
        """
        ungated = {(m, fn, attr) for m, fn, attr in self._sites()
                   if fn not in ("_protected_submit", "_protected_cancel")}
        assert ungated == {
            # the client's own primitives
            ("alpaca_client.py", "cancel_all_orders", "_mutate_once"),
            ("alpaca_client.py", "cancel_order", "_mutate_once"),
            ("alpaca_client.py", "liquidate_all", "_mutate_once"),
            # D8-A REMOVED THE SHUTDOWN BULK CANCEL: `shutdown` no longer
            # calls `cancel_all_orders`, and the executor route no longer
            # names the client's bulk DELETE (it refuses unconditionally).
            # Either reappearing fails here.
            # circuit-breaker L2-D2B: the ONE bulk-liquidation site is the
            # protected boundary's bound adapter. Exposure-REDUCING, behind
            # the boundary's lease, journalled PREPARED and outcome, and
            # revocation -- and with zero production callers of `execute`.
            # The executor wrapper no longer names `liquidate_all`.
            ("liquidation_boundary.py", "invoke", "liquidate_all"),
            # the gated submission funnel's own entry points
            ("orchestrator.py", "_on_bar", "submit_order"),
            ("orchestrator.py", "_on_crypto_bar", "submit_order"),
            # FULL D8: the ONE shutdown DELETE, exposure-REDUCING, behind the
            # attempt lease (site 4), a durable D8 PREPARED, one-shot token
            # and revoke-before-release (nested `mutate`; owner = outer fn).
            ("order_executor.py", "run_d8_attempt", "cancel_order"),
            # latent -- zero production callers
            # D8-A: `cancel_all` raises on its own; it no longer delegates.
            # F17 RAW-CANCEL CONTAINMENT REMOVED TWO SITES HERE:
            # `cancel_order` and `cancel_order_by_id` no longer name
            # `_trading.cancel_order_by_id` -- both refuse unconditionally.
            # A restored raw DELETE in either reappears here and fails.
            # F17 CLOSE-POSITION CONTAINMENT REMOVED ONE SITE HERE:
            # `close_position` refuses unconditionally and no longer names
            # `_mutate_once`. A restored raw close send reappears here as
            # ("order_executor.py", "close_position", "_mutate_once") and
            # fails.
            # F17 LEGACY-SUBMISSION CONTAINMENT REMOVED FIVE SITES HERE:
            # `execute_rebalance`, `submit_bracket_order` (its send AND its
            # raw timeout `cancel_order_by_id`), `submit_limit_order` and
            # `submit_market_order` refuse unconditionally and name no
            # mutator. Any of them reappearing fails here.
        }, sorted(ungated)


class TestShutdownIsNotStranded:
    """
    D8 REMAINS SEPARATE DEBT, and this slice must not make it worse. The
    shutdown cancel-all is ungated, so a revoked authority cannot strand
    it -- proved structurally rather than by running teardown.

    D8-A UPDATE: the bulk route is now RETIRED -- it refuses before any
    gate or broker contact -- and shutdown no longer calls it. "Not
    stranded" now means a halt cannot block teardown, which still holds.
    """

    def test_shutdown_cancel_all_does_not_pass_through_the_gate(self):
        tree = _core_tree("core/order_executor.py")
        klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fn = next(f for f in klass.body if isinstance(f, ast.FunctionDef)
                  and f.name == "cancel_all_orders")
        names = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        assert not (names & {"acquire", "_mutation_lease_manager",
                             "_require_cancel_capabilities"})

    def test_a_revoked_authority_still_permits_the_shutdown_cancel(self,
                                                                   runtime):
        """
        INVERTED FOR D8-A. There is no shutdown cancel left to strand: the
        executor bulk routes refuse unconditionally -- revoked authority or
        not -- and send nothing. Shutdown itself no longer calls them; that
        it still completes under revoked authority is pinned in
        tests/test_d8a_shutdown_containment.py.
        """
        from core.order_executor import LegacyBulkCancellationRefused
        client = _client(answer=ACK)
        ex = _executor(runtime, client)
        _reconcile(ex)
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        before = (client.mutate_calls, client.cancel_calls)
        for route in ("cancel_all_orders", "cancel_all"):
            with pytest.raises(LegacyBulkCancellationRefused):
                getattr(ex, route)()
        assert (client.mutate_calls, client.cancel_calls) == before


class TestReadOnlyOperationsSurviveRevocation:

    def test_reads_are_unaffected_by_a_revoked_authority(self, runtime):
        client = _client(answer=ACK)
        ex = _executor(runtime, client)
        _reconcile(ex)
        before = client.mutate_calls + client.cancel_calls
        assert ex._read_order(TARGET) is not None
        assert (client.mutate_calls + client.cancel_calls) == before


class TestSettledCancelRestartDebt:
    """
    THE RESTART HALF OF THE SAME INVARIANT, now closed.

    This class began as a tripwire asserting that `ACKNOWLEDGED` and
    `REJECTED` were still non-blocking on replay, so that a same-process
    completion report could not read as though the restart hole were shut.
    The settled-cancel journal slice inverted it: an answered cancellation
    request still owes the target read after a restart, and it leaves only
    by the two edges that read can earn.
    """

    def test_acknowledged_and_rejected_are_restart_blocking(self):
        from core.mutation_journal_record import CancelJournalState as CS
        from core.mutation_journal_replay import CANCEL_RECONCILIATION_STATES
        assert CS.ACKNOWLEDGED in CANCEL_RECONCILIATION_STATES
        assert CS.REJECTED in CANCEL_RECONCILIATION_STATES
        assert CS.TARGET_RESOLVED not in CANCEL_RECONCILIATION_STATES
        assert CANCEL_RECONCILIATION_STATES == frozenset(
            {CS.PREPARED, CS.ACKNOWLEDGED, CS.REJECTED, CS.AMBIGUOUS,
             CS.UNRESOLVED})

    def test_answered_cancels_have_exactly_the_earned_edges(self):
        from core.mutation_journal_record import (CANCEL_LEGAL_TRANSITIONS,
                                                  CancelJournalState as CS)
        earned = frozenset({CS.UNRESOLVED, CS.TARGET_RESOLVED})
        assert CANCEL_LEGAL_TRANSITIONS[CS.ACKNOWLEDGED] == earned
        assert CANCEL_LEGAL_TRANSITIONS[CS.REJECTED] == earned


class TestRevocationIsOneWay:

    def test_the_executor_offers_no_way_to_restore_authority(self):
        src = pathlib.Path("core/order_executor.py").read_text()
        tree = ast.parse(src)
        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        for forbidden in ("grant", "restore", "resume", "reset", "allow",
                          "rearm"):
            assert forbidden not in called, forbidden

    def test_revoke_callers_are_exactly_these(self):
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        owners = set()
        for fn in klass.body:
            if isinstance(fn, ast.FunctionDef) and any(
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr == "revoke" for n in ast.walk(fn)):
                owners.add(fn.name)
        # F17 RC-1 INTENTIONAL CENSUS ADDITION (review 2b51e330,
        # disposition 3): the single-call helper the unproven-submission
        # triggers use. Nothing else gains a `revoke` call.
        # FULL D8: `run_d8_attempt` revokes (post-DELETE durability /
        # AMBIGUOUS / unrecognised) inside its lease, before release.
        assert owners == {"_protected_submit", "_protected_cancel",
                          "_revoke_for_unresolved_cancel_target",
                          "_revoke_for_unproven_submission",
                          "run_d8_attempt"}


# ===========================================================================
# F17 RC-1: UNPROVEN SUBMISSION CONTAINMENT (R-1; R3 §2, §8.2.4)
# ===========================================================================

class TestUnprovenSubmissionContainment:
    """
    R-1: AFTER ITS FILL TIMEOUT, A SUBMITTED ORDER WHOSE STATE CANNOT BE
    ESTABLISHED REVOKES AUTHORITY BEFORE ANYTHING IS REPORTED.

    The post-timeout pre-read is the only evidence reconciliation has. If it
    failed (T-1) or answered about a different order (T-2), no cancellation
    can be decided and the order may still be working -- so the process must
    create no exposure that could overlap it. Revocation is the FIRST thing
    that branch does (review 2b51e330; R3 O-1): the incident log and its
    possibly synchronous alert run only after admission is closed. An
    interrupt anywhere in the initial post-acknowledgement region (T-6/T-7)
    revokes and re-raises the original exception unchanged.

    Diagnostics never undo containment: an ordinary failure while reporting
    is absorbed as "diagnostics incomplete", an interrupt propagates after
    the revocation it can no longer prevent, and nothing restores authority.
    """

    CID = "cid-r1-0001"

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _reader(*answers):
        """Successive reads; a BaseException instance is raised."""
        seq = list(answers)
        calls = {"n": 0}

        def read():
            calls["n"] += 1
            item = seq[min(calls["n"], len(seq)) - 1]
            if isinstance(item, BaseException):
                raise item
            return item
        return read

    @staticmethod
    def _foreign(status="filled"):
        order = _Order(status=status, qty="10", filled="10")
        order.id = "ffffffff-0000-4000-8000-000000000000"
        return order

    def _r1(self, ex, record=None):
        return ex._reconcile_for_retry(TARGET, record or _record(), 10.0,
                                       client_order_id=self.CID)

    @staticmethod
    def _incident_spy(ex, runtime):
        seen = []
        real = ex._log_execution_incident

        def _spy(symbol, detail, *, alert):
            seen.append(runtime.mutation_authority.state)
            return real(symbol, detail, alert=alert)
        ex._log_execution_incident = _spy
        return seen

    @staticmethod
    def _submit_executor(rt, read, monkeypatch, *, alerts=None):
        """
        A real `submit_order` through the protected initial send: the venue
        echoes the stamped identity (so the send is ACKNOWLEDGED) and answers
        every read from `read`. Only evidence/pricing helpers ahead of the
        boundary are stubbed, as `test_position_identity` 66c does.
        """
        class _Venue:
            def __init__(self):
                self.submitted = []

            def submit_order(self, order_data=None):
                self.submitted.append(order_data)
                order = _Order(status="new")
                order.client_order_id = getattr(order_data,
                                                "client_order_id", None)
                return order

            def get_order_by_id(self, oid):
                return read()

        client = _client(answer=ACK)
        client._trading = _Venue()
        ex = OrderExecutor(
            client, _Risk(),
            config={"broker": {"paper_trading": True,
                               "order_timeout_seconds": 0,
                               "retry_as_market": True}},
            dry_run=False, now_fn=lambda: NOW, alert_manager=alerts,
            submission_boundary=rt.submission_boundary,
            cancel_boundary=rt.cancel_boundary,
            mutation_lease_manager=rt.mutation_lease_manager)
        monkeypatch.setattr(ex, "_refuse_if_stale_for_new_exposure",
                            lambda *a, **k: None)
        monkeypatch.setattr(ex, "_resolve_shares", lambda s, d: 10.0)
        monkeypatch.setattr(ex, "_initial_buy_limit_from_evidence",
                            lambda *a, **k: (100.5, None))
        monkeypatch.setattr(ex, "_crypto_quantity_refusal",
                            lambda *a, **k: None)
        return ex, client

    @staticmethod
    def _submit(ex):
        from types import SimpleNamespace

        import pandas as pd

        from tests.conftest import entry_intent
        signal = SimpleNamespace(
            symbol="SPY", side="buy", entry_price=100.0, stop_loss=95.0,
            regime_name="low_vol", confidence=0.8,
            market_data_asof=pd.Timestamp(NOW), regime_asof=pd.Timestamp(NOW))
        from core.risk_manager import DecisionAction
        return ex.submit_order(
            signal, SimpleNamespace(approved=True, action=DecisionAction.ENTRY),
            intent=entry_intent())

    # -- R-1 triggers ------------------------------------------------------

    def test_r1_unreadable_preread_revokes_before_diagnostics(self, runtime):
        from core.order_executor import (REVOKE_REASON_SUBMISSION_UNPROVEN,
                                         _UNPROVEN_REPORT)
        client = _client(answer=ACK, post_read=self._reader(None))
        ex = _executor(runtime, client)
        seen = self._incident_spy(ex, runtime)
        record = _record()

        plan = self._r1(ex, record)

        assert seen == [MutationAuthorityState.REVOKED], (
            "the incident was reported before authority was revoked")
        assert plan.reason == "order_unreadable" and plan.unproven
        assert not plan.allowed and not plan.already_filled
        assert record.status is OrderStatus.PENDING
        assert "unreadable_after_timeout" in record.error
        assert _UNPROVEN_REPORT in record.error
        snap = runtime.mutation_authority.snapshot()
        assert snap.reason == REVOKE_REASON_SUBMISSION_UNPROVEN
        assert snap.client_order_id == self.CID
        assert (client.cancel_calls, client.mutate_calls,
                client.lookup_calls) == (0, 0, 0), "nothing was cancelled"

    def test_r1_identity_mismatch_preread_revokes(self, runtime):
        client = _client(answer=ACK,
                         post_read=self._reader(self._foreign("filled")))
        ex = _executor(runtime, client)
        finalized = []
        ex._finalize_fill = lambda *a, **k: finalized.append(a)
        record = _record()

        plan = self._r1(ex, record)

        assert plan.reason == "identity_ID_MISMATCH"
        assert not plan.already_filled, "another order's fill was trusted"
        assert finalized == []
        assert record.filled_qty == 0.0 and record.status is (
            OrderStatus.PENDING)
        assert "identity_ID_MISMATCH" in record.error
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)
        assert client.cancel_calls == 0

    def test_r1_interrupt_from_preread_revokes_then_propagates(
            self, runtime, monkeypatch):
        from core.order_executor import REVOKE_REASON_SUBMISSION_UNPROVEN
        interrupt = KeyboardInterrupt("operator")
        ex, client = self._submit_executor(
            runtime, self._reader(interrupt), monkeypatch)

        with pytest.raises(KeyboardInterrupt) as raised:
            self._submit(ex)

        assert raised.value is interrupt, "the original must propagate"
        snap = runtime.mutation_authority.snapshot()
        assert snap.state is MutationAuthorityState.REVOKED
        assert snap.reason == REVOKE_REASON_SUBMISSION_UNPROVEN
        sent = client._trading.submitted
        assert len(sent) == 1 and snap.client_order_id == (
            sent[0].client_order_id)
        assert client.cancel_calls == 0

    # -- the helper --------------------------------------------------------

    def test_helper_makes_exactly_one_revoke_call(self, runtime):
        calls = []
        authority = runtime.mutation_authority
        real = authority.revoke
        authority.revoke = lambda **kw: (calls.append(kw), real(**kw))[1]
        ex = _executor(runtime, _client(answer=ACK,
                                        post_read=self._reader(None)))

        self._r1(ex)

        assert len(calls) == 1, calls
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        helper = next(f for f in klass.body
                      if isinstance(f, ast.FunctionDef)
                      and f.name == "_revoke_for_unproven_submission")
        revokes = [n for n in ast.walk(helper) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute)
                   and n.func.attr == "revoke"]
        assert len(revokes) == 1
        assert not any(isinstance(n, (ast.For, ast.While, ast.Try))
                       for n in ast.walk(helper)), (
            "no loop, retry or except in the revocation helper")

    def test_helper_without_lease_manager_raises_and_runs_no_diagnostics(
            self, runtime):
        ex = _executor(runtime, _client(answer=ACK,
                                        post_read=self._reader(None)),
                       capabilities=False)
        reported = []
        ex._log_execution_incident = lambda *a, **k: reported.append(a)
        record = _record()

        with pytest.raises(ProtectedSubmissionError):
            self._r1(ex, record)

        assert reported == []
        assert record.status is OrderStatus.SUBMITTED and record.error is None
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.ALLOWED), "a different runtime"

    def test_helper_exception_propagates_and_no_success_result(
            self, runtime):
        class _Broken(Exception):
            pass

        def _raise(**_kw):
            raise _Broken("revoke failed")
        runtime.mutation_authority.revoke = _raise
        ex = _executor(runtime, _client(answer=ACK,
                                        post_read=self._reader(None)))
        reported = []
        ex._log_execution_incident = lambda *a, **k: reported.append(a)
        record = _record()

        with pytest.raises(_Broken):
            self._r1(ex, record)
        assert reported == [], "diagnostics ran after a failed revocation"
        assert record.status is OrderStatus.SUBMITTED

    def test_already_revoked_keeps_first_reason(self, runtime):
        runtime.mutation_authority.revoke(reason="an earlier event")
        record = _record()
        plan = self._r1(_executor(runtime, _client(
            answer=ACK, post_read=self._reader(None))), record)
        assert plan.unproven and record.status is OrderStatus.PENDING
        assert runtime.mutation_authority.snapshot().reason == (
            "an earlier event")

    def test_diagnostic_failure_cannot_undo_revocation(self, runtime):
        from core.order_executor import _DIAGNOSTICS_INCOMPLETE
        ex = _executor(runtime, _client(answer=ACK,
                                        post_read=self._reader(None)))

        def _fails(*_a, **_k):
            raise RuntimeError("logging backend down")
        ex._log_execution_incident = _fails
        record = _record()

        plan = self._r1(ex, record)

        assert plan.unproven and plan.reason == "order_unreadable"
        assert record.error.endswith(_DIAGNOSTICS_INCOMPLETE)
        assert record.status is OrderStatus.PENDING
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

        interrupt = KeyboardInterrupt()
        ex2 = _executor(runtime, _client(answer=ACK,
                                         post_read=self._reader(None)))
        ex2._log_execution_incident = lambda *a, **k: (_ for _ in ()).throw(
            interrupt)
        with pytest.raises(KeyboardInterrupt) as raised:
            self._r1(ex2)
        assert raised.value is interrupt
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

    def test_alert_failure_returns_revoked_pending_result(
            self, runtime, monkeypatch):
        class _Alerts:
            def __init__(self):
                self.calls = 0

            def system_error(self, *a, **k):
                self.calls += 1
                raise RuntimeError("smtp down")
        alerts = _Alerts()
        ex, client = self._submit_executor(
            runtime, self._reader(None), monkeypatch, alerts=alerts)

        result = self._submit(ex)

        assert alerts.calls == 1
        assert result.success is False
        assert "order_unreadable" in result.message
        assert "mutation authority revoked" in result.message
        assert result.order_record.status is OrderStatus.PENDING
        assert runtime.mutation_authority.state is (
            MutationAuthorityState.REVOKED)

    def test_revoke_precedes_diagnostics_structurally(self):
        tree = ast.parse(pathlib.Path("core/order_executor.py").read_text())
        klass = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "OrderExecutor")
        fns = {f.name: f for f in klass.body
               if isinstance(f, ast.FunctionDef)}

        def is_helper_call(stmt):
            return (isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Attribute)
                    and stmt.value.func.attr
                    == "_revoke_for_unproven_submission")

        # R-1: the FIRST branch on the pre-read's result revokes first.
        recon = fns["_reconcile_for_retry"]
        branch = next(n for n in ast.walk(recon) if isinstance(n, ast.If)
                      and "_UnmatchedRead" in ast.unparse(n.test))
        assert is_helper_call(branch.body[0]), ast.unparse(branch.body[0])

        # T-6/T-7 and T-3..T-5: every `except BaseException` region guard
        # starts with the helper and re-raises; each retry's statement after
        # its guarded poll is the helper.
        for name in ("submit_order", "_submit_bounded_retry",
                     "_submit_market_retry", "submit_reduction"):
            guards = [h for n in ast.walk(fns[name])
                      if isinstance(n, ast.Try) for h in n.handlers
                      if isinstance(h.type, ast.Name)
                      and h.type.id == "BaseException"
                      and "_poll_for_fill" in ast.unparse(n)]
            assert len(guards) == 1, name
            handler = guards[0]
            assert is_helper_call(handler.body[0]), name
            assert isinstance(handler.body[-1], ast.Raise)
            assert handler.body[-1].exc is None, "a bare raise, unchanged"
        for name in ("_submit_bounded_retry", "_submit_market_retry"):
            body = fns[name].body
            idx = next(i for i, s in enumerate(body)
                       if isinstance(s, ast.Try)
                       and "_poll_for_fill" in ast.unparse(s))
            assert is_helper_call(body[idx + 1]), name

    def test_later_submission_halts_after_r1(self, runtime):
        client = _client(answer=ACK, post_read=self._reader(None))
        ex = _executor(runtime, client)
        self._r1(ex)
        assert _later_submission_attempt(ex, client) == 0
