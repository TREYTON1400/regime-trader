"""
R-W1 (OD-2) through the REAL callers, with mock broker counters.

A journal fault inside a real boundary must never let a later operation --
same identity or different -- reach the broker through that journal. Each
case proves its injection fired, counts the actual broker calls, and checks
the writer is left ARMED (refusing) rather than READY.

Covered callers: `SubmissionBoundary.submit`, `CancelBoundary.cancel`,
`LiquidationBoundary.execute` (real runtime, authorizer, permit and lease)
and `OrderExecutor._protected_initial_submit` (real runtime, authority and
lease).

THE REVOKE CASE IS NOT AN AUTHORITY TEST. Its wrapper raises when the
executor CALLS `revoke`, before production `MutationAuthority.revoke` is
entered. It shows the ARMED writer contains later journal-backed mutation
even when no revocation ran; it makes no claim about revocation itself.
"""
from __future__ import annotations

import pathlib

import pytest

import core.mutation_journal as J
import tests.journal_fault_injection as FI
import tests.test_cancel_boundary as CT
import tests.test_liquidation_boundary as LT
import tests.test_protected_submit as PS
import tests.test_submission_boundary as ST
from core.mutation_authority import MutationAuthorityState
from core.mutation_journal import JournalPoisonedError, WriterState
from tests.conftest import journal_session

WINDOWS = ("I5_post_barrier_poison_interrupted", "I6_publication")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)


def _faulted(writer, window, method, call):
    """Run *call* under the window's fault; return the fired proof."""
    with FI.PoisonFault(writer):
        if window == "I5_post_barrier_poison_interrupted":
            fault = FI.BarrierFault()
            with pytest.raises(FI.Inject):
                with fault:
                    call()
            return fault.returned
        fault = FI.LineFault(getattr(J.MutationJournalWriter, method).__code__,
                             FI.publication_line(method))
        with pytest.raises(FI.Inject):
            with fault:
                call()
        return fault.fired


# ---------------------------------------------------------------------------
# Controls: the real callers reach the broker exactly once when healthy
# ---------------------------------------------------------------------------

def test_controls_reach_the_broker_exactly_once(tmp_path):
    for name in ("s", "c", "l", "e"):
        (tmp_path / name).mkdir(mode=0o700)
    with journal_session(tmp_path / "s") as session:
        counter = ST._Counter()
        out = ST._boundary(session).submit(ST._entry(), ST._Request(),
                                           mutate=counter, **ST._params())
        assert counter.count == 1 and out.state.value == "acknowledged"
    with journal_session(tmp_path / "c") as session:
        broker = CT._Broker()
        CT._boundary(session).cancel(
            target_broker_order_id=CT.O_TARGET, now=CT.NOW,
            lookup=CT._Lookup(CT._active(CT.O_TARGET)), mutate=broker)
        assert broker.calls == [CT.O_TARGET]
    rt, client = LT.build(tmp_path / "l", client=LT.FakeClient(result=()))
    try:
        rt.liquidation_boundary.execute(capability=LT.cap(rt))
        assert client.calls == 1
    finally:
        rt.close()
    rt, _ = PS._runtime(tmp_path / "e")
    try:
        client = PS._Client(PS._Trading())
        PS._executor(rt, client=client)._protected_initial_submit(
            intent=PS._intent(), order_req=PS._request())
        assert client.mutate_calls == 1
    finally:
        rt.close()


# ---------------------------------------------------------------------------
# Faults inside the real boundaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("window", WINDOWS)
def test_submission_boundary_fault_contains_every_later_send(tmp_path,
                                                             window):
    with journal_session(tmp_path) as session:
        boundary, counter, w = ST._boundary(session), ST._Counter(), \
            session.writer
        fired = _faulted(w, window, "append_prepared_at_next_seq",
                         lambda: boundary.submit(
                             ST._entry(), ST._Request(), mutate=counter,
                             **ST._params()))
        assert fired is True
        assert counter.count == 0
        assert w.state is WriterState.ARMED
        for entry in (ST._entry(), ST._entry(ST.TRADE_B)):
            with pytest.raises(JournalPoisonedError):
                boundary.submit(entry, ST._Request(), mutate=counter,
                                **ST._params())
        assert counter.count == 0


@pytest.mark.parametrize("window", WINDOWS)
def test_cancel_boundary_fault_contains_every_later_delete(tmp_path, window):
    with journal_session(tmp_path) as session:
        boundary, broker, w = CT._boundary(session), CT._Broker(), \
            session.writer
        lookup = CT._Lookup(CT._active(CT.O_TARGET))
        fired = _faulted(w, window, "append_cancel_prepared_at_next_seq",
                         lambda: boundary.cancel(
                             target_broker_order_id=CT.O_TARGET, now=CT.NOW,
                             lookup=lookup, mutate=broker))
        assert fired is True
        assert broker.count == 0
        assert w.state is WriterState.ARMED
        with pytest.raises(JournalPoisonedError):
            boundary.cancel(target_broker_order_id=CT.O_TARGET, now=CT.NOW,
                            lookup=lookup, mutate=broker)
        assert broker.count == 0


@pytest.mark.parametrize("window", WINDOWS)
def test_liquidation_fault_contains_every_later_attempt(tmp_path, window):
    rt, client = LT.build(pathlib.Path(tmp_path),
                          client=LT.FakeClient(result=()))
    try:
        w = rt.session.writer
        fired = _faulted(w, window, "append_liquidation_prepared_at_next_seq",
                         lambda: rt.liquidation_boundary.execute(
                             capability=LT.cap(rt)))
        assert fired is True
        assert client.calls == 0
        assert w.state is WriterState.ARMED
        # The boundary's existing `finally` revokes when the writer is not
        # READY; that is existing behaviour, observed here, not new.
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rt.mutation_lease_manager.active is False
        with pytest.raises(Exception):
            rt.liquidation_boundary.execute(capability=LT.cap(rt))
        assert client.calls == 0
    finally:
        rt.close()


@pytest.mark.parametrize("window", WINDOWS)
def test_executor_prepared_fault_contains_the_next_intent(tmp_path, window):
    rt, path = PS._runtime(pathlib.Path(tmp_path))
    try:
        client = PS._Client(PS._Trading())
        executor, w = PS._executor(rt, client=client), rt.session.writer
        fired = _faulted(w, window, "append_prepared_at_next_seq",
                         lambda: executor._protected_initial_submit(
                             intent=PS._intent(), order_req=PS._request()))
        assert fired is True
        assert client.mutate_calls == 0
        assert w.state is WriterState.ARMED
        assert rt.mutation_lease_manager.active is False
        with pytest.raises(JournalPoisonedError):
            executor._protected_initial_submit(
                intent=PS._intent(ordinal=2), order_req=PS._request())
        assert client.mutate_calls == 0
    finally:
        rt.close()


def test_executor_post_send_fault_with_revoke_call_faulted_before_entry(
        tmp_path):
    """The transition after a real send is faulted after its barrier, its
    poisoning is interrupted, and the executor's call to `revoke` raises
    before production revoke is entered. The writer alone must then refuse
    the next intent."""
    rt, path = PS._runtime(pathlib.Path(tmp_path))
    try:
        client = PS._Client(PS._Trading())
        executor, w = PS._executor(rt, client=client), rt.session.writer
        authority = rt.mutation_lease_manager.authority
        calls = []

        def revoke_call_faulted(*a, **k):
            calls.append(1)
            raise FI.Inject("revoke call faulted before entry")
        authority.revoke = revoke_call_faulted
        try:
            with FI.PoisonFault(w):
                fault = FI.BarrierFault(on_call=2)    # PREPARED ok, then
                with pytest.raises(FI.Inject):        # the transition
                    with fault:
                        executor._protected_initial_submit(
                            intent=PS._intent(), order_req=PS._request())
        finally:
            authority.__dict__.pop("revoke", None)
        assert fault.returned is True and calls == [1]
        assert client.mutate_calls == 1               # the one real send
        assert w.state is WriterState.ARMED
        assert rt.mutation_lease_manager.active is False
        with pytest.raises(JournalPoisonedError):
            executor._protected_initial_submit(
                intent=PS._intent(ordinal=2), order_req=PS._request())
        assert client.mutate_calls == 1               # nothing further
    finally:
        rt.close()
