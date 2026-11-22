"""
FULL D8 (scratch discovery) RS-F1 on the PRODUCTION `D8CancelBoundary` and
`OrderExecutor.run_d8_attempt`: interrupts after DELETE entry, around
`revoke()`, and the derived revocation report (R-29). G3 exit evidence;
RL-1 stays ACCEPT-SCOPED only.
"""
from __future__ import annotations

import time

import pytest

from core.d8_shutdown import (D8AdmissionError, D8AdmissionReason,
                              D8SendUnresolvedError)
from core.mutation_authority import MutationAuthorityState
from tests.test_d8_epoch import (  # noqa: F401
    D8Client, _no_network, broker, executor_for, fresh_runtime, open_epoch,
    records, write_acknowledged)


def _opened(tmp_path, client, n=2):
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    for i in range(1, n + 1):
        write_acknowledged(rt.session.writer, i)
    ex = executor_for(rt, client)
    coord = rt.d8_coordinator
    scope = coord.pass_scope(deadline=time.monotonic() + 3600.0)
    scope.__enter__()
    handle = coord.open_pass(coord.selection_snapshot(), budget_seconds=30.0)
    return rt, ex, coord, handle, scope


class _KI(KeyboardInterrupt):
    pass


def test_interrupt_from_delete_records_ambiguous_revokes_and_reraises(
        tmp_path):
    client = D8Client(cancel={broker(1): _KI("during DELETE")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client)
    with pytest.raises(_KI):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert client.cancelled == [broker(1)]
    assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
    assert coord.revocation_status() == "confirmed"
    assert coord._send_unresolved is True
    assert [r["state"] for r in records(tmp_path)
            if r["record_type"] == "d8_cancel_transition_v1"] == ["ambiguous"]
    with pytest.raises(D8AdmissionError) as err:
        ex.run_d8_attempt(coord, handle, handle.targets[1])
    assert err.value.reason is D8AdmissionReason.SEND_UNRESOLVED
    assert client.cancelled == [broker(1)]                  # no second DELETE
    scope.__exit__(None, None, None)
    with pytest.raises(D8SendUnresolvedError):
        rt.close()


def test_interrupt_before_revoke_first_instruction_reports_not_confirmed(
        tmp_path):
    client = D8Client(cancel={broker(1): RuntimeError("transport reset")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client)
    auth = rt.mutation_authority

    def preempted(**kwargs):
        raise _KI("before revoke's first instruction")
    auth.revoke = preempted
    try:
        with pytest.raises(_KI):
            ex.run_d8_attempt(coord, handle, handle.targets[0])
    finally:
        del auth.revoke
    assert auth.state is MutationAuthorityState.ALLOWED     # RL-1 window
    assert coord.revocation_status() == "revocation not confirmed"
    assert coord.report()["delete_entered"] is True
    assert client.cancelled == [broker(1)]
    scope.__exit__(None, None, None)
    with pytest.raises(D8SendUnresolvedError):
        rt.close()


def test_revoke_failing_after_its_latch_chains_the_original(tmp_path):
    client = D8Client(cancel={broker(1): RuntimeError("transport reset")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client)
    auth = rt.mutation_authority
    real = type(auth).revoke

    def latched_then_fails(**kwargs):
        real(auth, **kwargs)
        raise OSError("revoke publication failed")
    auth.revoke = latched_then_fails
    try:
        # AMBIGUOUS normal path (N0) revokes; its failure propagates.
        with pytest.raises(OSError):
            ex.run_d8_attempt(coord, handle, handle.targets[0])
    finally:
        del auth.revoke
    assert auth.state is MutationAuthorityState.REVOKED
    assert coord.revocation_status() == "revocation not confirmed"
    assert coord._send_unresolved is True
    scope.__exit__(None, None, None)
    with pytest.raises(D8SendUnresolvedError):
        rt.close()


def test_handler_revoke_failure_keeps_original_as_context(tmp_path):
    client = D8Client(cancel={broker(1): _KI("during DELETE")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client)
    auth = rt.mutation_authority

    def fails(**kwargs):
        raise OSError("revoke failed")
    auth.revoke = fails
    try:
        with pytest.raises(OSError) as err:
            ex.run_d8_attempt(coord, handle, handle.targets[0])
    finally:
        del auth.revoke
    assert isinstance(err.value.__context__, _KI)            # C-3
    assert coord._send_unresolved is True
    scope.__exit__(None, None, None)
    with pytest.raises(D8SendUnresolvedError):
        rt.close()


def test_pre_send_refusal_never_revokes_and_report_is_not_required(
        tmp_path):
    client = D8Client(lookups={broker(1): ("FOUND", "filled")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client, n=1)
    out = ex.run_d8_attempt(coord, handle, handle.targets[0])
    assert out.kind == "SKIPPED"
    assert rt.mutation_authority.state is MutationAuthorityState.ALLOWED
    assert coord.revocation_status() == "not required"
    assert coord._send_unresolved is False
    scope.__exit__(None, None, None)
    rt.close()


def test_report_never_contains_private_error_names(tmp_path):
    client = D8Client(cancel={broker(1): _KI("x")})
    rt, ex, coord, handle, scope = _opened(tmp_path, client)
    with pytest.raises(_KI):
        ex.run_d8_attempt(coord, handle, handle.targets[0])
    text = repr(coord.report())
    for private in ("D8AppendSuppressed", "D8BoundaryError",
                    "D8SnapshotRefused", "_D8BudgetExpired"):
        assert private not in text
    assert coord.report()["containment_class"] == \
        "lifecycle-scoped (not global lease blocking)"
    scope.__exit__(None, None, None)
    coord._send_unresolved = False
    rt.close()
