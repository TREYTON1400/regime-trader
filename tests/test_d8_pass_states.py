"""
FULL D8 (scratch discovery): the 4c pass driven through the REAL
`Orchestrator._run_d8_pass_once`, a real runtime and a real temporary
journal. P-states, outcomes, deadline cases DL-* / DA-*, and the gate.
"""
from __future__ import annotations

import threading

import pytest

from core.d8_shutdown import D8PassPhase
from core.mutation_authority import MutationAuthorityState
from core.mutation_journal_record import D8CancelState
from core.mutation_journal_replay import replay_inventory
from core.mutation_replay_gate import ReplayEligibility, d8_startup_refusal
from core.orchestrator import Orchestrator
from tests.test_d8_epoch import (  # noqa: F401  (fixture re-export)
    D8Client, Status, _no_network, broker, executor_for, fresh_runtime,
    open_epoch, record_types, records, replay, write_acknowledged)


class Clock:
    """Scripted monotonic clock: returns values in order, then the last."""

    def __init__(self, *values):
        self.values = list(values)
        self.reads = 0

    def __call__(self):
        self.reads += 1
        if len(self.values) > 1:
            return self.values.pop(0)
        return self.values[0]


def setup(tmp_path, n=2, *, client=None):
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    for i in range(1, n + 1):
        write_acknowledged(rt.session.writer, i)
    client = client or D8Client()
    ex = executor_for(rt, client)
    orch = object.__new__(Orchestrator)
    orch._dry_run = False
    orch._mutation_runtime = rt
    orch.order_executor = ex
    orch.session_id = "d8-test"
    orch._shutdown_deadline = 10_000.0
    ex.close_ordinary_admission()
    return orch, rt, ex, client


def run(orch, *, quiescent=True):
    orch._run_d8_pass_once(quiescent)
    return orch._d8_pass_state


def finish(rt):
    try:
        rt.close()
    except Exception:
        pass


class TestFullPass:

    def test_two_targets_acknowledged_complete_and_blocking(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        coord._clock = Clock(0.0)
        state = run(orch)
        assert state is D8PassPhase.P4_FINISHED
        assert client.cancelled == sorted([broker(1), broker(2)])
        assert coord.report()["send_unresolved"] is False
        rt.close()
        types = record_types(tmp_path)
        assert types.count("d8_pass_opened_v1") == 1
        assert types.count("d8_target_admitted_v1") == 2
        assert types.count("d8_cancel_prepared_v1") == 2
        assert types.count("d8_cancel_transition_v1") == 2
        closed = [r for r in records(tmp_path)
                  if r["record_type"] == "d8_pass_closed_v1"]
        assert closed[0]["result"] == "complete"
        result = replay(tmp_path)
        assert len(result.d8_cancel_reconciliation) == 2
        assert result.mutation_reconciliation_required is True
        rt2 = fresh_runtime(tmp_path)
        try:
            v = rt2.replay_verdict
            assert v.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
            assert v.blocking_d8_attempt_ids == \
                result.d8_cancel_reconciliation
            assert d8_startup_refusal(v).startswith(
                "Startup refused: D8 cancellation debt for attempt(s) ")
            assert rt2.mutation_authority is None
        finally:
            rt2.close()

    def test_ambiguous_revokes_inside_lease_and_stops_the_pass(self,
                                                               tmp_path):
        client = D8Client(cancel={broker(1): Status(503)})
        orch, rt, ex, client = setup(tmp_path, client=client)
        rt.d8_coordinator._clock = Clock(0.0)
        assert run(orch) is D8PassPhase.P4_FINISHED
        assert client.cancelled == [broker(1)]          # one DELETE, then stop
        assert rt.mutation_authority.state is MutationAuthorityState.REVOKED
        assert rt.d8_coordinator.revocation_status() == "confirmed"
        with pytest.raises(Exception) as err:
            rt.close()
        assert type(err.value).__name__ == "D8SendUnresolvedError"
        rt.d8_coordinator._send_unresolved = False   # test teardown only
        rt.close()
        recs = records(tmp_path)
        tr = [r for r in recs if r["record_type"] == "d8_cancel_transition_v1"]
        assert [r["state"] for r in tr] == ["ambiguous"]
        skips = [r for r in recs if r["record_type"] == "d8_target_skip_v1"]
        assert [(s["target_broker_order_id"], s["disposition"])
                for s in skips] == [(broker(2),
                                     "not_admitted_pass_terminated")]
        closed = [r for r in recs if r["record_type"] == "d8_pass_closed_v1"]
        assert (closed[0]["result"], closed[0]["reason"]) == (
            "incomplete", "ambiguous_revoked")

    def test_rejected_recorded_clears_latch_and_continues(self, tmp_path):
        client = D8Client(cancel={broker(1): Status(422)})
        orch, rt, ex, client = setup(tmp_path, client=client)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        assert client.cancelled == [broker(1), broker(2)]
        assert rt.mutation_authority.state is MutationAuthorityState.ALLOWED
        rt.close()

    @pytest.mark.parametrize("status,disposition", [
        ("filled", "terminal"), ("canceled", "terminal")])
    def test_terminal_lookup_skips_without_delete(self, tmp_path, status,
                                                  disposition):
        client = D8Client(lookups={broker(1): ("FOUND", status)})
        orch, rt, ex, client = setup(tmp_path, n=1, client=client)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        assert client.cancelled == []
        rt.close()
        skips = [r["disposition"] for r in records(tmp_path)
                 if r["record_type"] == "d8_target_skip_v1"]
        assert skips == [disposition]
        assert replay(tmp_path).d8_cancel_reconciliation == ()

    def test_absent_is_a_skip_never_terminality(self, tmp_path):
        client = D8Client(lookups={broker(1): ("ABSENT",)})
        orch, rt, ex, client = setup(tmp_path, n=1, client=client)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        assert client.cancelled == []
        rt.close()
        assert [r["disposition"] for r in records(tmp_path)
                if r["record_type"] == "d8_target_skip_v1"] == ["absent"]

    def test_lookup_error_skips_and_continues(self, tmp_path):
        client = D8Client(lookups={broker(1): RuntimeError("down")})
        orch, rt, ex, client = setup(tmp_path, client=client)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        assert client.cancelled == [broker(2)]
        rt.close()
        closed = [r for r in records(tmp_path)
                  if r["record_type"] == "d8_pass_closed_v1"][0]
        assert closed["result"] == "incomplete"

    def test_retry_only_logs_and_never_reruns(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        n = len(client.cancelled)
        run(orch)
        assert len(client.cancelled) == n
        rt.close()
        assert record_types(tmp_path).count("d8_pass_opened_v1") == 1


class TestPassStates:

    def test_dry_run_is_p6_and_touches_nothing(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        orch._dry_run = True
        before = record_types(tmp_path)
        assert run(orch) is D8PassPhase.P6_NOT_APPLICABLE
        assert orch._d8_pass_detail == "DRY_RUN_LOCAL_ONLY"
        assert record_types(tmp_path) == before
        assert client.looked_up == [] and client.cancelled == []
        finish(rt)

    def test_worker_not_quiescent_defers_without_setting_the_flag(
            self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        rt.d8_coordinator._clock = Clock(0.0)
        assert run(orch, quiescent=False) is D8PassPhase.P1_DEFERRED_WORKER
        assert not orch.__dict__.get("_d8_pass_started")
        assert run(orch) is D8PassPhase.P4_FINISHED
        finish(rt)

    def test_no_eligible_targets_is_a_durable_not_run(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path, n=0)
        rt.d8_coordinator._clock = Clock(0.0)
        assert run(orch) is D8PassPhase.P5_NOT_RUN
        rt.close()
        nr = [r for r in records(tmp_path)
              if r["record_type"] == "d8_pass_not_run_v1"]
        assert [r["reason"] for r in nr] == ["no_eligible_targets"]


class TestSelectionDeadline:
    """DL-1, DL-3, DL-5, DL-8 (contract REV4 §4)."""

    def test_dl1_expiry_before_wait(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        rt.d8_coordinator._clock = Clock(10_000.0)
        assert run(orch) is D8PassPhase.P5_NOT_RUN
        assert client.looked_up == [] and client.cancelled == []
        rt.close()
        assert [r["reason"] for r in records(tmp_path)
                if r["record_type"] == "d8_pass_not_run_v1"] == [
            "budget_expired_before_selection"]
        assert "d8_pass_opened_v1" not in record_types(tmp_path)

    def test_dl3_expiry_immediately_before_admission(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        # remaining() pre-wait, acquire timeout, then check 9 reads expired
        coord._clock = Clock(0.0, 0.0, 10_000.0)
        assert run(orch) is D8PassPhase.P5_NOT_RUN
        assert coord._selection_admitted is False
        assert client.looked_up == [] and client.cancelled == []
        rt.close()
        assert "d8_pass_opened_v1" not in record_types(tmp_path)

    def test_dl5_gate_not_open_writes_nothing(self, tmp_path):
        from core.d8_shutdown import D8AppendGate
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        coord._clock = Clock(10_000.0)
        coord._append_gate = D8AppendGate.UNCERTAIN
        before = record_types(tmp_path)
        assert run(orch) is D8PassPhase.P7_ABORTED
        assert record_types(tmp_path) == before
        finish(rt)

    def test_dl8_authority_check_precedes_deadline(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        coord._clock = Clock(0.0, 0.0, 10_000.0)
        lm = rt.mutation_lease_manager
        real = lm.authority.require_allowed
        calls = {"n": 0}

        def revoke_after_acquire():
            calls["n"] += 1
            if calls["n"] == 2:              # inside check 8, not acquire
                lm.authority.revoke(reason="test")
            return real()
        lm.authority.require_allowed = revoke_after_acquire
        try:
            assert run(orch) is D8PassPhase.P5_NOT_RUN
        finally:
            del lm.authority.require_allowed
        rt.close()
        assert [r["reason"] for r in records(tmp_path)
                if r["record_type"] == "d8_pass_not_run_v1"] == [
            "authority_revoked_before_pass"]


class TestAttemptDeadline:
    """DA-1, DA-3, DA-4, DA-8 (contract REV4 §4a)."""

    def test_da3_expiry_between_wait_and_grant(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        # selection: pre-wait, acquire timeout, check 9 -> live;
        # target 1: precheck live, acquire timeout, admit 3.6 EXPIRED.
        coord._clock = Clock(0.0, 0.0, 0.0, 0.0, 0.0, 10_000.0)
        assert run(orch) is D8PassPhase.P4_FINISHED
        assert client.looked_up == [] and client.cancelled == []
        assert coord._send_unresolved is False
        assert rt.mutation_authority.state is MutationAuthorityState.ALLOWED
        rt.close()
        recs = records(tmp_path)
        assert "d8_target_admitted_v1" not in [r["record_type"] for r in recs]
        assert [r["disposition"] for r in recs
                if r["record_type"] == "d8_target_skip_v1"] == [
            "not_admitted_budget_expired"] * 2
        closed = [r for r in recs if r["record_type"] == "d8_pass_closed_v1"]
        assert closed[0]["reason"] == "budget_expired"

    def test_da4_expiry_after_grant_completes_the_attempt(self, tmp_path):
        orch, rt, ex, client = setup(tmp_path)
        coord = rt.d8_coordinator
        coord._clock = Clock(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10_000.0)
        run(orch)
        assert client.cancelled == [broker(1)]            # exactly one
        rt.close()
        recs = records(tmp_path)
        assert [r["disposition"] for r in recs
                if r["record_type"] == "d8_target_skip_v1"] == [
            "not_admitted_budget_expired"]

    def test_da8_latch_checked_before_deadline(self, tmp_path):
        from core.d8_shutdown import D8AdmissionError, D8AdmissionReason
        orch, rt, ex, client = setup(tmp_path, n=1)
        coord = rt.d8_coordinator
        coord._clock = Clock(0.0)
        with coord.pass_scope(deadline=1.0):
            inv = coord._writer.d8_inventory_snapshot()
            handle = coord.open_pass(inv, budget_seconds=30.0)
            coord._send_unresolved = True
            coord._clock = Clock(5.0)
            with pytest.raises(D8AdmissionError) as err:
                coord.precheck(handle, handle.targets[0])
            assert err.value.reason is D8AdmissionReason.SEND_UNRESOLVED
            coord._send_unresolved = False
        finish(rt)


class TestReplayParity:

    def test_writer_inventory_equals_replay_inventory(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        open_epoch(rt)
        for i in range(1, 4):
            write_acknowledged(rt.session.writer, i)
        writer_inv = rt.session.writer.d8_inventory_snapshot()
        seq = rt.session.writer.next_seq
        rt.close()
        assert replay_inventory(replay(tmp_path), as_of_seq=seq) == writer_inv

    def test_prior_epoch_intents_are_excluded_never_adopted(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        write_acknowledged(rt.session.writer, 1)
        open_epoch(rt)
        rt.close()
        rt2 = fresh_runtime(tmp_path)
        try:
            open_epoch(rt2)
            inv = rt2.session.writer.d8_inventory_snapshot()
            assert inv.targets == ()
            assert [r for _c, r in inv.excluded] == ["prior_epoch"]
        finally:
            rt2.close()
