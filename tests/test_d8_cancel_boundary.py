"""
FULL D8 (scratch discovery): the production `D8CancelBoundary` through
`run_d8_attempt` -- DA-1/2/5/6/7, B-step failures, one-shot tokens.
A REAL `MutationLeaseManager` competitor thread drives DA-2.
"""
from __future__ import annotations

import threading
import time

import pytest

from core.d8_shutdown import (D8AdmissionError, D8AppendGate,
                              D8AppendSuppressed, D8BoundaryError,
                              D8PassPhase, _D8BudgetExpired)
from core.mutation_lease import MutationLeaseError
from tests.test_d8_epoch import (  # noqa: F401
    D8Client, _no_network, broker, executor_for, fresh_runtime, open_epoch,
    records, write_acknowledged)
from tests.test_d8_pass_states import Clock, run, setup


def _opened(tmp_path, client=None, n=2, deadline=None):
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    for i in range(1, n + 1):
        write_acknowledged(rt.session.writer, i)
    client = client or D8Client()
    ex = executor_for(rt, client)
    coord = rt.d8_coordinator
    scope = coord.pass_scope(deadline=deadline or time.monotonic() + 3600)
    scope.__enter__()
    handle = coord.open_pass(coord.selection_snapshot(), budget_seconds=30.0)
    return rt, ex, coord, handle, scope, client


def _types(tmp_path):
    return [r["record_type"] for r in records(tmp_path)]


def test_da1_expiry_before_wait_requests_no_lease(tmp_path, monkeypatch):
    rt, ex, coord, handle, scope, client = _opened(tmp_path)
    coord._clock = Clock(1e9)
    calls = []
    real = type(rt.mutation_lease_manager).acquire
    monkeypatch.setattr(type(rt.mutation_lease_manager), "acquire",
                        lambda self, **k: calls.append(k) or real(self, **k))
    with pytest.raises(_D8BudgetExpired):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert calls == [] and client.looked_up == []
    assert coord._send_unresolved is False
    scope.__exit__(None, None, None)
    rt.close()


def test_da2_real_lease_held_past_remaining_times_out(tmp_path):
    rt, ex, coord, handle, scope, client = _opened(
        tmp_path, deadline=time.monotonic() + 0.3)
    held, release = threading.Event(), threading.Event()

    def competitor():
        with rt.mutation_lease_manager.acquire():
            held.set()
            release.wait(5)
    t = threading.Thread(target=competitor)
    t.start()
    assert held.wait(5)
    try:
        with pytest.raises(MutationLeaseError):
            ex.run_d8_attempt(coord, handle, handle.targets[0])
    finally:
        release.set()
        t.join(5)
    assert client.looked_up == [] and coord._send_unresolved is False
    assert "d8_target_admitted_v1" not in _types(tmp_path)
    scope.__exit__(None, None, None)
    rt.close()


def test_da5_gate_not_open_refuses_before_the_deadline_check(tmp_path):
    rt, ex, coord, handle, scope, client = _opened(tmp_path)
    coord._append_gate = D8AppendGate.UNCERTAIN
    coord._clock = Clock(1e9)
    before = _types(tmp_path)
    with pytest.raises(D8AppendSuppressed):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert _types(tmp_path) == before
    coord._append_gate = D8AppendGate.OPEN
    scope.__exit__(None, None, None)
    rt.close()


def test_da6_one_admission_one_delete_per_target(tmp_path):
    rt, ex, coord, handle, scope, client = _opened(tmp_path)
    ex.run_d8_attempt(coord, handle, handle.targets[0])
    with pytest.raises(D8AdmissionError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])   # D-5
    assert client.cancelled == [handle.targets[0]]
    scope.__exit__(None, None, None)
    rt.close()


def test_da7_deadline_is_bound_once_and_never_reset(tmp_path):
    rt, ex, coord, handle, scope, client = _opened(tmp_path)
    first = coord._deadline
    scope.__exit__(None, None, None)
    assert coord._deadline == first
    with pytest.raises(D8AdmissionError):
        with coord.pass_scope(deadline=first + 1000):
            pass
    assert coord._deadline == first
    rt.close()


def test_lookup_contradiction_skips_raises_and_keeps_the_latch(tmp_path):
    from core.alpaca_client import BrokerOrderLookupResult, OrderLookupOutcome

    class Liar(D8Client):
        def lookup_order_by_broker_order_id(self, order_id):
            self.looked_up.append(order_id)
            return BrokerOrderLookupResult(
                outcome=OrderLookupOutcome.FOUND, broker_order_id=broker(9),
                order={"id": broker(9), "status": "new"})
    rt, ex, coord, handle, scope, client = _opened(tmp_path, Liar())
    with pytest.raises(D8BoundaryError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert client.cancelled == []
    assert coord._send_unresolved is True               # C-2 conservative
    assert [r["disposition"] for r in records(tmp_path)
            if r["record_type"] == "d8_target_skip_v1"] == [
        "lookup_contradiction"]
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_prepared_refused_before_write_skips_and_keeps_latch(tmp_path,
                                                             monkeypatch):
    import core.mutation_journal as MJ
    rt, ex, coord, handle, scope, client = _opened(tmp_path)
    real = MJ.d8_record_error

    def refuse_prepared(state, record, ctx):
        if type(record).__name__ == "D8CancelPreparedRecord":
            return "binding changed since the snapshot"
        return real(state, record, ctx)
    monkeypatch.setattr(MJ, "d8_record_error", refuse_prepared)
    with pytest.raises(MJ.MutationJournalError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert client.cancelled == []
    assert coord._append_gate is D8AppendGate.OPEN
    assert coord._send_unresolved is True
    assert [r["disposition"] for r in records(tmp_path)
            if r["record_type"] == "d8_target_skip_v1"] == [
        "prepared_refused_before_write"]
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_tokens_are_one_shot_and_unforgeable(tmp_path):
    from core.d8_shutdown import _Token
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    with rt.mutation_lease_manager.acquire(timeout=1.0) as lease:
        with coord.admit(handle, handle.targets[0], lease=lease) as token:
            with pytest.raises(D8BoundaryError):
                coord.consume_prepared_token(token)                   # before PREPARED
            forged = _Token()
            forged.owner = object()
            with pytest.raises(D8BoundaryError):
                coord.consume_prepared_token(forged)
        assert token.state == "expired"
        with pytest.raises(D8BoundaryError):
            coord.consume_prepared_token(token)
    scope.__exit__(None, None, None)
    rt.close()


def test_dry_run_executor_refuses_before_any_admission(tmp_path):
    from core.order_executor import DryRunMutationError
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    ex._dry_run = True
    with pytest.raises(DryRunMutationError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert client.looked_up == [] and not coord._admitted
    scope.__exit__(None, None, None)
    rt.close()


# ===========================================================================
# DELETE / sentinel / durable PREPARED / post-send (discovery-corrections),
# and CORRECTION 5: capability-neutral helper separation (exact AST census).
# ===========================================================================

import ast as _ast
import contextlib as _ctx
import json as _json
import pathlib as _pathlib

import core.mutation_journal as _MJ
from core.d8_shutdown import D8CancelState, D8SendUnresolvedError
from core.mutation_authority import MutationAuthorityState as _AS
from tests.test_d8_epoch import Status, journal_path


def _release_spy(rt):
    """Record the authority state at the moment each lease is released
    (inner finally runs before the real release)."""
    lm = rt.mutation_lease_manager
    real = type(lm).acquire
    at_release = []

    @_ctx.contextmanager
    def spy(self, *, timeout=None):
        with real(self, timeout=timeout) as lease:
            try:
                yield lease
            finally:
                at_release.append(self.authority.state)
    return real, spy, at_release


def test_durable_prepared_precedes_the_one_delete(tmp_path):
    seen = []

    class Checking(D8Client):
        def cancel_order(self, order_id):
            last = _json.loads(journal_path(tmp_path).read_bytes()
                               .splitlines()[-1])["payload"]
            seen.append((last["record_type"],
                         last["target_broker_order_id"]))
            return super().cancel_order(order_id)
    rt, ex, coord, handle, scope, client = _opened(tmp_path, Checking())
    for t in handle.targets:
        ex.run_d8_attempt(coord, handle, t)
    assert seen == [("d8_cancel_prepared_v1", t) for t in handle.targets]
    assert client.cancelled == list(handle.targets)        # exactly once each
    types = [r["record_type"] for r in records(tmp_path)]
    assert types.count("d8_cancel_prepared_v1") == len(handle.targets)
    assert coord.report()["consumed"] == len(handle.targets)
    scope.__exit__(None, None, None)
    rt.close()


def test_sentinel_is_false_until_mutate_and_failure_before_send_revokes_nothing(
        tmp_path, monkeypatch):
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    fired = []

    def refuse(state, record, ctx, _real=_MJ.d8_record_error):
        if type(record).__name__ == "D8CancelPreparedRecord":
            fired.append(1)
            return "injected refusal"
        return _real(state, record, ctx)
    monkeypatch.setattr(_MJ, "d8_record_error", refuse)
    with pytest.raises(_MJ.MutationJournalError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert fired == [1]
    assert coord._delete_sentinel.entered is False
    assert client.cancelled == []
    assert rt.mutation_lease_manager.authority.state is _AS.ALLOWED
    assert coord.revocation_status() == "not required"
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_post_send_transport_failure_revokes_before_lease_release(
        tmp_path, monkeypatch):
    client = D8Client(cancel={broker(1): RuntimeError("connection reset")})
    rt, ex, coord, handle, scope, client = _opened(tmp_path, client, n=1)
    real, spy, at_release = _release_spy(rt)
    monkeypatch.setattr(type(rt.mutation_lease_manager), "acquire", spy)
    out = ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert out.state is D8CancelState.AMBIGUOUS
    assert coord._delete_sentinel.entered is True
    assert client.cancelled == [broker(1)]                 # never resent
    assert at_release == [_AS.REVOKED]                     # revoked BEFORE
    assert coord.report()["send_unresolved"] is True
    scope.__exit__(None, None, None)
    with pytest.raises(D8SendUnresolvedError):      # latch refuses close
        rt.close()
    coord._send_unresolved = False
    rt.close()


def test_post_send_outcome_not_durable_revokes_and_never_resends(
        tmp_path, monkeypatch):
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    real, spy, at_release = _release_spy(rt)
    monkeypatch.setattr(type(rt.mutation_lease_manager), "acquire", spy)
    fired = []

    def bad_barrier(fd, _real=_MJ._durability_barrier):
        if client.cancelled:                     # only after the DELETE
            fired.append(1)
            raise _MJ.JournalDurabilityError("injected post-send barrier")
        return _real(fd)
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    with pytest.raises(_MJ.JournalDurabilityError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert fired == [1]
    assert client.cancelled == [broker(1)]
    assert at_release == [_AS.REVOKED]
    assert coord.revocation_status() == "confirmed"
    assert coord.append_gate is D8AppendGate.UNCERTAIN
    with pytest.raises((D8AppendSuppressed, D8AdmissionError)):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert client.cancelled == [broker(1)]                 # no second DELETE
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.session.writer.close()
    rt._closed = True


def test_rejected_delete_is_recorded_and_does_not_revoke(tmp_path):
    client = D8Client(cancel={broker(1): Status(422)})
    rt, ex, coord, handle, scope, client = _opened(tmp_path, client, n=1)
    out = ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert out.state is D8CancelState.REJECTED and out.recorded is True
    assert client.cancelled == [broker(1)]
    assert rt.mutation_lease_manager.authority.state is _AS.ALLOWED
    assert coord.report()["send_unresolved"] is False
    scope.__exit__(None, None, None)
    rt.close()


_CORE = _pathlib.Path(__file__).resolve().parents[1] / "core"
_ALLOWED_FROM_CANCEL_BOUNDARY = {
    "CANCEL_REJECTED_STATUSES", "CancelTargetDisposition",
    "CancelTargetLookup", "_broker_code", "_http_status", "_note"}
_FORBIDDEN_NAMES = {
    "CancelBoundary", "CancelBoundaryError", "CancelPermitRegistry",
    "CancelPermit", "CancelDisposition", "CancelOutcome",
    "reconcile_cancellation_debt", "_require_canonical_uuid"}
_FORBIDDEN_MODULES = {"core.cancel_permit", "core.cancel_reconciler"}


def test_d8_cancel_helper_separation_exact_census():
    tree = _ast.parse((_CORE / "d8_shutdown.py").read_text())
    from_cb, modules, names = set(), set(), set()
    for node in _ast.walk(tree):
        if isinstance(node, _ast.ImportFrom) and node.module:
            modules.add(node.module)
            if node.module == "core.cancel_boundary":
                from_cb |= {a.name for a in node.names}
        elif isinstance(node, _ast.Import):
            modules |= {a.name for a in node.names}
        elif isinstance(node, _ast.Name):
            names.add(node.id)
        elif isinstance(node, _ast.Attribute):
            names.add(node.attr)
    assert from_cb == _ALLOWED_FROM_CANCEL_BOUNDARY, from_cb
    assert names & _FORBIDDEN_NAMES == set(), names & _FORBIDDEN_NAMES
    assert modules & _FORBIDDEN_MODULES == set()
    assert not any(n.startswith("reconcile") for n in names)


def test_lookup_contract_failures_are_d8_errors_not_legacy_errors(
        tmp_path):
    from core.d8_shutdown import _require_lookup
    from core.cancel_boundary import CancelTargetDisposition, CancelTargetLookup
    bad = CancelTargetLookup(disposition=CancelTargetDisposition.ACTIVE,
                             broker_order_id=broker(1).upper(),
                             observation=None)
    with pytest.raises(D8BoundaryError):
        _require_lookup(bad, broker(1))
    ok = CancelTargetLookup(disposition=CancelTargetDisposition.ACTIVE,
                            broker_order_id=broker(1), observation=None)
    assert _require_lookup(ok, broker(1)) is ok             # passing control


# ===========================================================================
# Coordinator-owned latch / revocation transitions (owner-approved): token
# discipline, one-way transitions, durable-proof clears, never-raising mark.
# ===========================================================================

from core.mutation_journal_record import (D8CancelTransitionRecord as _Tr,
                                          D8TargetSkipRecord as _Sk)
from core.d8_shutdown import D8SkipDisposition
from tests.test_d8_epoch import NOW


def _admitted(tmp_path, n=1):
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=n)
    lease_cm = rt.mutation_lease_manager.acquire(timeout=1.0)
    lease = lease_cm.__enter__()
    admit_cm = coord.admit(handle, handle.targets[0], lease=lease)
    token = admit_cm.__enter__()
    return rt, coord, handle, scope, lease, lease_cm, admit_cm, token


def _teardown(rt, coord, scope, lease_cm, admit_cm):
    admit_cm.__exit__(None, None, None)
    lease_cm.__exit__(None, None, None)
    scope.__exit__(None, None, None)
    coord._send_unresolved = False          # test teardown only
    rt.close()


def test_arm_requires_a_live_token_and_is_one_way(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    from core.d8_shutdown import _Token
    forged = _Token()
    with pytest.raises(D8BoundaryError):
        coord.arm_send_unresolved(forged)
    assert coord._send_unresolved is False          # refused: nothing armed
    coord.arm_send_unresolved(token)
    coord.arm_send_unresolved(token)                 # idempotent
    assert coord._send_unresolved is True
    assert not hasattr(coord, "disarm_send_unresolved")
    _teardown(rt, coord, scope, lcm, acm)


def test_arm_from_a_foreign_thread_is_refused(tmp_path):
    import threading as _t
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    box = {}

    def other():
        try:
            coord.arm_send_unresolved(token)
        except BaseException as exc:                 # noqa: BLE001
            box["exc"] = exc
    t = _t.Thread(target=other)
    t.start(); t.join(5)
    assert type(box["exc"]) is D8AdmissionError
    assert box["exc"].reason.value == "LEASE_FOREIGN"
    assert coord._send_unresolved is False
    _teardown(rt, coord, scope, lcm, acm)


def test_premature_token_use_is_refused(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.arm_send_unresolved(token)
    with pytest.raises(D8BoundaryError):             # before PREPARED bound
        coord.consume_prepared_token(token)
    fake = _Tr(1, 99, handle.process_epoch, handle.operation_id,
               token.attempt_id, token.target, D8CancelState.PREPARED,
               D8CancelState.ACKNOWLEDGED, NOW, None)
    # isolate the CONSUMED requirement: sentinel entered, proof otherwise
    # well-formed, token still ISSUED -> refused
    coord.new_delete_sentinel().entered = True
    with pytest.raises(D8BoundaryError):             # outcome before consume
        coord.clear_send_unresolved_after_durable_outcome(token, fake)
    assert coord._send_unresolved is True            # still armed
    _teardown(rt, coord, scope, lcm, acm)


def test_clears_require_a_matching_durable_record(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.arm_send_unresolved(token)
    unsaved = _Sk(1, 0, handle.process_epoch, handle.operation_id,
                  token.target, D8SkipDisposition.ABSENT, NOW, None)
    other = _Sk(1, 50, handle.process_epoch, handle.operation_id,
                broker(9), D8SkipDisposition.ABSENT, NOW, None)
    for bad in (unsaved, other, None, object()):
        with pytest.raises(D8BoundaryError):
            coord.clear_send_unresolved_after_durable_skip(token, bad)
    assert coord._send_unresolved is True
    good = unsaved._replace(seq=50)
    coord.clear_send_unresolved_after_durable_skip(token, good)   # control
    assert coord._send_unresolved is False
    _teardown(rt, coord, scope, lcm, acm)


def test_mark_revocation_never_raises_and_refuses_without_revoke(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.new_delete_sentinel().entered = True
    assert coord.mark_revocation_confirmed(lease=None) is False  # foreign
    assert coord.mark_revocation_confirmed(lease=lease) is False # not revoked
    assert coord.revocation_status() == "not required"
    rt.mutation_lease_manager.authority.revoke(reason="test revoke")
    assert coord.mark_revocation_confirmed(lease=lease) is True  # control
    assert coord.revocation_status() == "confirmed"
    _teardown(rt, coord, scope, lcm, acm)


def test_mark_revocation_before_delete_entry_is_refused(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.new_delete_sentinel()                       # entered stays False
    rt.mutation_lease_manager.authority.revoke(reason="test revoke")
    assert coord.mark_revocation_confirmed(lease=lease) is False
    assert coord.revocation_status() == "not required"
    _teardown(rt, coord, scope, lcm, acm)


def test_unopened_epoch_never_claims_a_pass(tmp_path):
    """Negative control for pass claims: without step 7a the selection
    admission refuses EPOCH_NOT_OPENED, nothing is admitted, no pass record
    or DELETE exists, and the report says epoch_not_opened."""
    from core.orchestrator import Orchestrator
    rt = fresh_runtime(tmp_path)
    write_acknowledged(rt.session.writer, 1)
    client = D8Client()
    ex = executor_for(rt, client)
    orch = object.__new__(Orchestrator)
    orch._dry_run, orch._mutation_runtime, orch.order_executor = False, rt, ex
    orch.session_id, orch._shutdown_deadline = "no-epoch", 1e9
    rt.d8_coordinator._clock = Clock(0.0)
    assert run(orch) is D8PassPhase.P7_ABORTED
    assert "epoch_not_opened" in orch._d8_pass_detail
    assert rt.d8_coordinator._selection_admitted is False
    assert [r["record_type"] for r in records(tmp_path)
            if r["record_type"].startswith("d8_")] == []
    assert client.looked_up == [] and client.cancelled == []
    rt.close()


def test_spent_tokens_cannot_arm_or_clear(tmp_path):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    acm.__exit__(None, None, None)                    # token -> EXPIRED
    assert token.state == "expired"
    with pytest.raises(D8BoundaryError):
        coord.arm_send_unresolved(token)
    assert coord._send_unresolved is False
    coord._send_unresolved = True                     # white-box: armed
    proof = _Sk(1, 50, handle.process_epoch, handle.operation_id,
                token.target, D8SkipDisposition.ABSENT, NOW, None)
    with pytest.raises(D8BoundaryError):
        coord.clear_send_unresolved_after_durable_skip(token, proof)
    assert coord._send_unresolved is True             # still armed
    lcm.__exit__(None, None, None)
    scope.__exit__(None, None, None)
    coord._send_unresolved = False                    # test teardown only
    rt.close()


def test_mark_revocation_never_raises_even_if_validation_fails(tmp_path,
                                                               monkeypatch):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.new_delete_sentinel().entered = True
    fired = []

    def boom(self):
        fired.append(1)
        raise RuntimeError("injected authority read failure")
    monkeypatch.setattr(type(rt.mutation_lease_manager.authority), "state",
                        property(boom))
    assert coord.mark_revocation_confirmed(lease=lease) is False
    assert fired == [1]
    monkeypatch.undo()
    assert coord.revocation_status() == "not required"
    _teardown(rt, coord, scope, lcm, acm)



# ===========================================================================
# A1 (owner-approved): mark_revocation_confirmed absorbs BaseException raised
# during validation / state inspection; containment and the ORIGINAL failure
# are preserved. Deterministic injections; honest limits stated in the
# production docstring (asynchronous exceptions outside the method are not
# covered).
# ===========================================================================

_ASYNC = [KeyboardInterrupt, SystemExit, GeneratorExit]


@pytest.mark.parametrize("exc_type", _ASYNC)
@pytest.mark.parametrize("where", ["lease_validation", "authority_state"])
def test_a1_mark_absorbs_base_exceptions_and_keeps_containment(
        tmp_path, monkeypatch, exc_type, where):
    rt, coord, handle, scope, lease, lcm, acm, token = _admitted(tmp_path)
    coord.arm_send_unresolved(token)
    coord.new_delete_sentinel().entered = True
    authority = rt.mutation_lease_manager.authority
    authority.revoke(reason="test revoke")
    fired = []

    def boom(*a, **k):
        fired.append(1)
        raise exc_type("injected %s" % where)
    if where == "lease_validation":
        monkeypatch.setattr(type(rt.mutation_lease_manager), "lease_matches",
                            boom)
    else:
        monkeypatch.setattr(type(authority), "state", property(boom))
    # an ESCAPING BaseException must fail THIS node by name (it would
    # otherwise abort the session and never be reported as a failure)
    try:
        result = coord.mark_revocation_confirmed(lease=lease)
    except BaseException as escaped:                       # noqa: BLE001
        monkeypatch.undo()
        pytest.fail("A1 violated: %r escaped mark_revocation_confirmed"
                    % (escaped,), pytrace=False)
    assert result is False                                  # absorbed
    assert fired == [1]
    monkeypatch.undo()
    assert authority.state is _AS.REVOKED
    assert coord._send_unresolved is True                     # still armed
    assert coord.revocation_status() == "revocation not confirmed"
    assert coord.mark_revocation_confirmed(lease=lease) is True  # control
    assert coord.revocation_status() == "confirmed"
    _teardown(rt, coord, scope, lcm, acm)


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_a1_interrupt_during_mark_never_replaces_the_original_failure(
        tmp_path, monkeypatch, exc_type):
    """Integrated through the executor's single H0 handler: the DELETE is
    sent, the outcome append fails (the ORIGINAL failure), H0 revokes, then
    the diagnostic mark is interrupted. The original exception object
    propagates unchanged; authority stays REVOKED; the latch stays armed;
    status is 'revocation not confirmed'; exactly one DELETE."""
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    original = {}

    def bad_barrier(fd, _real=_MJ._durability_barrier):
        if client.cancelled and "exc" not in original:
            original["exc"] = _MJ.JournalDurabilityError("injected original")
            raise original["exc"]
        return _real(fd)
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    fired = []
    real_mark = type(coord).mark_revocation_confirmed

    def interrupting_state(self):
        fired.append(1)
        raise exc_type("injected during mark")

    def mark_with_interrupt(self, *, lease):
        monkeypatch.setattr(type(rt.mutation_lease_manager.authority),
                            "state", property(interrupting_state))
        try:
            return real_mark(self, lease=lease)
        finally:
            monkeypatch.undo()
            monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    monkeypatch.setattr(type(coord), "mark_revocation_confirmed",
                        mark_with_interrupt)
    caught = None
    try:
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    except BaseException as exc:                            # noqa: BLE001
        caught = exc
    assert caught is original["exc"], (
        "original failure replaced by %r" % (caught,))       # identity
    assert fired == [1]
    assert rt.mutation_lease_manager.authority.state is _AS.REVOKED
    assert coord._send_unresolved is True
    assert coord.revocation_status() == "revocation not confirmed"
    assert client.cancelled == [broker(1)]                  # one DELETE
    monkeypatch.undo()
    scope.__exit__(None, None, None)
    coord._send_unresolved = False                          # teardown only
    rt.session.writer.close()
    rt._closed = True


# ===========================================================================
# R-34 per-attempt statements at their EXACT triggers (C-5 table; REV4
# S4..S15; consolidated 3.3; OC-1a), through the real executor attempt path,
# temporary journals, fault seams and exact mutation counts. Statements are
# derived from pre-armed facts -- never from a hold name.
# ===========================================================================

from core.d8_shutdown import (R34_DELETE_ENTRY_UNKNOWN, R34_MAY_HAVE_BEEN_SENT,
                              R34_NO_DELETE_SENT, R34_SENT_OUTCOME_UNRECORDED,
                              D8ShutdownCoordinator as _Coord)

_R34 = {R34_NO_DELETE_SENT, R34_DELETE_ENTRY_UNKNOWN, R34_MAY_HAVE_BEEN_SENT,
        R34_SENT_OUTCOME_UNRECORDED}


def _statements(coord):
    return [a["statement"] for a in coord.report()["attempts"]]


def _prepared_count(tmp_path):
    return sum(r["record_type"] == "d8_cancel_prepared_v1"
               for r in records(tmp_path))


def test_r34_exact_constants_are_the_approved_text():
    assert R34_NO_DELETE_SENT == "no DELETE sent by this process"
    assert R34_DELETE_ENTRY_UNKNOWN == "PREPARED; DELETE entry unknown"
    assert R34_MAY_HAVE_BEEN_SENT == (
        "DELETE may have been sent; authority revocation not confirmed")
    assert R34_SENT_OUTCOME_UNRECORDED == "SENT_OUTCOME_UNRECORDED"


def test_r34_skip_reports_no_delete_sent(tmp_path):
    client = D8Client(lookups={broker(1): ("ABSENT",)})
    rt, ex, coord, handle, scope, client = _opened(tmp_path, client, n=1)
    out = ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert out.kind == "SKIPPED"
    assert _statements(coord) == [R34_NO_DELETE_SENT]
    assert client.cancelled == [] and _prepared_count(tmp_path) == 0
    scope.__exit__(None, None, None)
    rt.close()


def test_r34_prepared_refused_reports_no_delete_sent(tmp_path, monkeypatch):
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    real = _MJ.d8_record_error
    monkeypatch.setattr(_MJ, "d8_record_error", lambda st, rec, ctx: (
        "injected" if type(rec).__name__ == "D8CancelPreparedRecord"
        else real(st, rec, ctx)))
    with pytest.raises(_MJ.MutationJournalError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert _statements(coord) == [R34_NO_DELETE_SENT]
    assert client.cancelled == [] and _prepared_count(tmp_path) == 0
    assert coord._send_unresolved is True                # latch preserved
    scope.__exit__(None, None, None)
    coord._send_unresolved = False                       # teardown only
    rt.close()


def test_r34_consume_completed_without_entry_is_entry_unknown(tmp_path,
                                                              monkeypatch):
    """E6/X1: consume completed, the sentinel was never set. Original
    exception propagates unchanged; nothing revoked; latch stays armed."""
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    real = _Coord.consume_prepared_token
    injected = RuntimeError("injected after consume")

    def consume_then_fail(self, token):
        real(self, token)
        raise injected
    monkeypatch.setattr(_Coord, "consume_prepared_token", consume_then_fail)
    with pytest.raises(RuntimeError) as err:
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert err.value is injected
    assert _statements(coord) == [R34_DELETE_ENTRY_UNKNOWN]
    assert client.cancelled == [] and _prepared_count(tmp_path) == 1
    assert coord.revocation_status() == "not required"
    assert rt.mutation_lease_manager.authority.state is _AS.ALLOWED
    assert coord._send_unresolved is True
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_r34_consume_failing_before_completion_is_no_delete(tmp_path,
                                                            monkeypatch):
    """S10 'else' branch: consume did NOT complete -> no DELETE sent."""
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    monkeypatch.setattr(_Coord, "consume_prepared_token",
                        lambda self, token: (_ for _ in ()).throw(
                            RuntimeError("injected before consume")))
    with pytest.raises(RuntimeError):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert _statements(coord) == [R34_NO_DELETE_SENT]
    assert client.cancelled == [] and _prepared_count(tmp_path) == 1
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_r34_sent_outcome_unrecorded(tmp_path, monkeypatch):
    """S14: the DELETE returned, the ACK append failed. Revocation
    CONFIRMED (H2 before release), latch armed, one DELETE."""
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=1)
    fired, original = [], {}

    def bad_barrier(fd, _real=_MJ._durability_barrier):
        if client.cancelled and not fired:
            fired.append(1)
            original["exc"] = _MJ.JournalDurabilityError("injected ACK")
            raise original["exc"]
        return _real(fd)
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    with pytest.raises(_MJ.JournalDurabilityError) as err:
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert err.value is original["exc"] and fired == [1]
    assert _statements(coord) == [R34_SENT_OUTCOME_UNRECORDED]
    assert client.cancelled == [broker(1)]
    assert coord.revocation_status() == "confirmed"
    assert coord._send_unresolved is True
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.session.writer.close()
    rt._closed = True


def test_r34_possible_send_with_unconfirmed_revocation(tmp_path,
                                                       monkeypatch):
    """OC-1a: the DELETE raised (AMBIGUOUS recorded), the executor revoked,
    but the CONFIRMED publication failed -> 'DELETE may have been sent;
    authority revocation not confirmed'."""
    client = D8Client(cancel={broker(1): RuntimeError("reset")})
    rt, ex, coord, handle, scope, client = _opened(tmp_path, client, n=1)
    real_mark = _Coord.mark_revocation_confirmed
    fired = []

    def mark_with_failure(self, *, lease):
        fired.append(1)
        monkeypatch.setattr(type(rt.mutation_lease_manager.authority),
                            "state", property(lambda s: (_ for _ in ()).throw(
                                RuntimeError("injected"))))
        try:
            return real_mark(self, lease=lease)
        finally:
            monkeypatch.undo()
    monkeypatch.setattr(_Coord, "mark_revocation_confirmed",
                        mark_with_failure)
    out = ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert out.state is D8CancelState.AMBIGUOUS and out.recorded is True
    assert fired == [1]
    assert _statements(coord) == [R34_MAY_HAVE_BEEN_SENT]
    assert coord.revocation_status() == "revocation not confirmed"
    assert rt.mutation_lease_manager.authority.state is _AS.REVOKED
    assert client.cancelled == [broker(1)]
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


@pytest.mark.parametrize("script,expected", [
    (None, "acknowledged"), (Status(422), "rejected"),
    (RuntimeError("reset"), "ambiguous")])
def test_r34_recorded_outcomes_report_their_state(tmp_path, script,
                                                  expected):
    cancel = {} if script is None else {broker(1): script}
    rt, ex, coord, handle, scope, client = _opened(
        tmp_path, D8Client(cancel=cancel), n=1)
    ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert _statements(coord) == [expected]
    assert client.cancelled == [broker(1)]
    if expected == "ambiguous":
        assert coord.revocation_status() == "confirmed"
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()


def test_r34_statements_are_per_attempt_never_cross_contaminated(
        tmp_path, monkeypatch):
    """Attempt 1 ACKed (latch cleared); attempt 2 sent and unrecorded. The
    report keeps attempt 1 'acknowledged' and attempt 2 unrecorded; exactly
    one statement each, from one approved vocabulary."""
    rt, ex, coord, handle, scope, client = _opened(tmp_path, n=2)
    ex.run_d8_attempt(coord, handle, handle.targets[0])
    fired = []

    def bad_barrier(fd, _real=_MJ._durability_barrier):
        if len(client.cancelled) == 2 and not fired:
            fired.append(1)
            raise _MJ.JournalDurabilityError("injected")
        return _real(fd)
    monkeypatch.setattr(_MJ, "_durability_barrier", bad_barrier)
    with pytest.raises(_MJ.JournalDurabilityError):
        ex.run_d8_attempt(coord, handle, handle.targets[1])
    assert _statements(coord) == ["acknowledged",
                                  R34_SENT_OUTCOME_UNRECORDED]
    assert [a["target"] for a in coord.report()["attempts"]] == \
        list(handle.targets)
    assert client.cancelled == list(handle.targets)
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.session.writer.close()
    rt._closed = True
