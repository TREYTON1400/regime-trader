"""
FULL D8 (scratch discovery): selection (site 5) outcomes E-A..E-K and the
journal-only inventory exclusions. Real runtime, real temporary journal.
"""
from __future__ import annotations

import uuid

import pytest

import core.mutation_journal_record as R
from core.d8_shutdown import (D8AdmissionError, D8AdmissionReason,
                              D8AppendGate, D8PassPhase)
from tests.test_d8_epoch import (  # noqa: F401
    NOW, _no_network, broker, fresh_runtime, journal_path, open_epoch,
    records, write_acknowledged)
from tests.test_d8_pass_states import Clock, run, setup


def _not_run(tmp_path):
    return [r["reason"] for r in records(tmp_path)
            if r["record_type"] == "d8_pass_not_run_v1"]


def test_over_64_targets_refuses_the_whole_pass_before_opened(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=65)
    rt.d8_coordinator._clock = Clock(0.0)
    assert run(orch) is D8PassPhase.P5_NOT_RUN
    assert client.looked_up == []
    rt.close()
    assert _not_run(tmp_path) == ["target_set_over_limit"]
    assert "d8_pass_opened_v1" not in [r["record_type"]
                                       for r in records(tmp_path)]


def test_liquidation_attempt_in_journal_is_conflicting_debt(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=1)
    rt.d8_coordinator._clock = Clock(0.0)
    rt.session.writer._liquidation_attempt = object()   # white-box fixture
    assert run(orch) is D8PassPhase.P5_NOT_RUN
    rt.session.writer._liquidation_attempt = None
    rt.close()
    assert _not_run(tmp_path) == ["conflicting_liquidation_debt"]


def test_armed_writer_refuses_snapshot_and_writes_nothing(tmp_path):
    from core.mutation_journal import WriterState
    orch, rt, ex, client = setup(tmp_path, n=1)
    rt.d8_coordinator._clock = Clock(0.0)
    before = records(tmp_path)
    rt.session.writer._state = WriterState.ARMED
    assert run(orch) is D8PassPhase.P7_ABORTED
    assert records(tmp_path) == before
    rt.session.writer._state = WriterState.READY
    rt.close()


def test_selection_admission_is_one_shot_and_refuses_after_close(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    lm = rt.mutation_lease_manager
    coord._clock = Clock(0.0)
    with coord.pass_scope(deadline=1.0):
        with lm.acquire(timeout=1.0) as lease:
            coord.require_selection_admissible(lease=lease)
            with pytest.raises(D8AdmissionError) as err:
                coord.require_selection_admissible(lease=lease)
            assert err.value.reason is D8AdmissionReason.PASS_ALREADY_RUN
    with pytest.raises(D8AdmissionError) as err:
        with coord.pass_scope(deadline=1.0):
            pass
    assert err.value.reason is D8AdmissionReason.PASS_ALREADY_RUN
    rt.close()


def test_foreign_lease_evidence_is_refused(tmp_path):
    from core.mutation_lease import MutationLease
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    coord._clock = Clock(0.0)
    with coord.pass_scope(deadline=1.0):
        with rt.mutation_lease_manager.acquire(timeout=1.0) as lease:
            forged = MutationLease(owner_ident=lease.owner_ident,
                                   acquired_at=lease.acquired_at + 1.0)
            with pytest.raises(D8AdmissionError) as err:
                coord.require_selection_admissible(lease=forged)
            assert err.value.reason is D8AdmissionReason.LEASE_FOREIGN
    rt.close()


def test_epoch_not_opened_is_an_in_memory_outcome_only(tmp_path):
    rt = fresh_runtime(tmp_path)
    coord = rt.d8_coordinator
    coord._clock = Clock(0.0)
    with coord.pass_scope(deadline=1.0):
        with rt.mutation_lease_manager.acquire(timeout=1.0) as lease:
            with pytest.raises(D8AdmissionError) as err:
                coord.require_selection_admissible(lease=lease)
            assert err.value.reason is D8AdmissionReason.EPOCH_NOT_OPENED
    from core.d8_shutdown import D8NotRunWrite
    size = journal_path(tmp_path).stat().st_size
    assert coord.record_not_run(R.D8NotRunReason.DRAIN_INCOMPLETE) \
        is D8NotRunWrite.EPOCH_ABSENT
    assert journal_path(tmp_path).stat().st_size == size   # nothing written
    assert coord.append_gate is D8AppendGate.OPEN          # not uncertainty
    rt.close()


def test_inventory_excludes_legacy_cancel_and_holder_conflicts(tmp_path):
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    w = rt.session.writer
    write_acknowledged(w, 1)
    write_acknowledged(w, 2)
    w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
        journal_schema=1, cancel_id=str(uuid.UUID(int=99)),
        target_broker_order_id=broker(1),
        account_fingerprint=w.fingerprint, mode=w.mode, created_at=NOW,
        seq=1))
    inv = w.d8_inventory_snapshot()
    assert [t.broker_order_id for t in inv.targets] == [broker(2)]
    assert sorted(r for _c, r in inv.excluded) == ["legacy_cancel_conflict"]
    rt.close()


# ===========================================================================
# CORRECTION 1 (discovery-corrections): lease ownership is validated by the
# lease manager's own exact-type, lock-protected `lease_matches`, evaluated
# BEFORE the coordinator lock (L5). Deterministic synchronisation only.
# ===========================================================================

import threading as _th

from core.mutation_lease import MutationLease as _Lease


def _opened_rt(tmp_path, n=1):
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    for i in range(1, n + 1):
        write_acknowledged(rt.session.writer, i)
    rt.d8_coordinator._clock = Clock(0.0)
    return rt


def _run_in_thread(fn):
    box = {}

    def body():
        try:
            box["value"] = fn()
        except BaseException as exc:            # noqa: BLE001
            box["exc"] = exc
    t = _th.Thread(target=body)
    t.start()
    t.join(5)
    assert not t.is_alive(), "helper thread did not finish"
    return box


def test_lease_matches_passing_control_inside_the_body(tmp_path):
    rt = _opened_rt(tmp_path)
    lm = rt.mutation_lease_manager
    with lm.acquire(timeout=1.0) as lease:
        assert lm.lease_matches(lease=lease) is True
    rt.close()


def test_foreign_thread_lease_is_refused_and_the_owner_still_matches(
        tmp_path):
    rt = _opened_rt(tmp_path)
    lm, coord = rt.mutation_lease_manager, rt.d8_coordinator
    size = journal_path(tmp_path).stat().st_size
    with coord.pass_scope(deadline=1.0):
        with lm.acquire(timeout=1.0) as lease:
            foreign = _run_in_thread(
                lambda: coord.require_selection_admissible(lease=lease))
            assert type(foreign["exc"]) is D8AdmissionError
            assert foreign["exc"].reason is D8AdmissionReason.LEASE_FOREIGN
            assert _run_in_thread(
                lambda: lm.lease_matches(lease=lease))["value"] is False
            # passing control: the owning thread is admitted afterwards
            assert coord._selection_admitted is False
            coord.require_selection_admissible(lease=lease)
            assert coord._selection_admitted is True
    assert journal_path(tmp_path).stat().st_size == size
    rt.close()


def test_stale_and_equal_valued_forged_leases_are_refused(tmp_path):
    rt = _opened_rt(tmp_path)
    lm, coord = rt.mutation_lease_manager, rt.d8_coordinator
    with lm.acquire(timeout=1.0) as old:
        pass
    assert lm.lease_matches(lease=old) is False           # body ended
    with coord.pass_scope(deadline=1.0):
        with lm.acquire(timeout=1.0) as lease:
            forged = _Lease(owner_ident=lease.owner_ident,
                            acquired_at=lease.acquired_at)
            assert forged == lease and forged is not lease
            for bad in (old, forged, tuple(lease), None, object()):
                assert lm.lease_matches(lease=bad) is False
                with pytest.raises(D8AdmissionError) as err:
                    coord.require_selection_admissible(lease=bad)
                assert err.value.reason is D8AdmissionReason.LEASE_FOREIGN
            assert coord._selection_admitted is False
            coord.require_selection_admissible(lease=lease)   # control
    rt.close()


def test_a_lease_subclass_is_refused_by_exact_type(tmp_path):
    rt = _opened_rt(tmp_path)
    lm = rt.mutation_lease_manager

    class _Sub(_Lease):
        pass
    with lm.acquire(timeout=1.0) as lease:
        sub = _Sub(*lease)
        assert lm.lease_matches(lease=sub) is False
        assert lm.lease_matches(lease=lease) is True
    rt.close()


def test_ownership_race_never_matches_a_lease_owned_by_another_thread(
        tmp_path):
    """50 deterministic hand-offs: A acquires, B checks A's lease while A
    is inside the body, A releases, B checks again. B never matches; A
    always matches while inside; the stale lease never matches after."""
    rt = _opened_rt(tmp_path)
    lm = rt.mutation_lease_manager
    rounds = 50
    inside, checked, released, checked_after = (
        _th.Event(), _th.Event(), _th.Event(), _th.Event())
    shared = {}
    seen = {"b_inside": [], "b_after": [], "a_inside": []}

    def owner():
        for _ in range(rounds):
            with lm.acquire(timeout=5.0) as lease:
                shared["lease"] = lease
                seen["a_inside"].append(lm.lease_matches(lease=lease))
                inside.set()
                assert checked.wait(5)
                checked.clear()
            released.set()
            assert checked_after.wait(5)
            checked_after.clear()

    def other():
        for _ in range(rounds):
            assert inside.wait(5)
            inside.clear()
            seen["b_inside"].append(lm.lease_matches(lease=shared["lease"]))
            checked.set()
            assert released.wait(5)
            released.clear()
            seen["b_after"].append(lm.lease_matches(lease=shared["lease"]))
            checked_after.set()
    ta, tb = _th.Thread(target=owner), _th.Thread(target=other)
    ta.start(); tb.start()
    ta.join(30); tb.join(30)
    assert not ta.is_alive() and not tb.is_alive()
    assert seen["a_inside"] == [True] * rounds
    assert seen["b_inside"] == [False] * rounds
    assert seen["b_after"] == [False] * rounds
    assert lm.active is False
    rt.close()


def test_ownership_is_validated_before_l5_never_under_it(tmp_path):
    """Lock order: every `lease_matches` call made by the coordinator
    during a full real pass runs with L5 FREE (the manager's leaf lock
    never nests under L5). Fired-count checked."""
    orch, rt, ex, client = setup(tmp_path, n=2)
    coord = rt.d8_coordinator
    coord._clock = Clock(0.0)
    lm = rt.mutation_lease_manager
    real = type(lm).lease_matches
    calls = []

    def spy(self, *, lease):
        calls.append(coord._lock.locked())
        return real(self, lease=lease)
    type(lm).lease_matches = spy
    try:
        assert run(orch) is D8PassPhase.P4_FINISHED
    finally:
        type(lm).lease_matches = real
    # selection (1) + per target: admit, arm (A1), bind_prepared, arm (B7),
    # consume_prepared_token, clear-after-durable-outcome (6 x 2)
    assert len(calls) == 13, calls
    assert calls == [False] * 13
    assert client.cancelled == sorted([broker(1), broker(2)])
    rt.close()


def test_a_wedged_owner_lock_never_holds_l5(tmp_path):
    """Liveness: while the manager's leaf lock is held elsewhere, a
    coordinator selection check blocks in `lease_matches` BEFORE L5, so
    `report()` (which takes L5) stays available. Released
    deterministically; the blocked check then refuses (foreign thread) and
    the owning thread is admitted."""
    rt = _opened_rt(tmp_path)
    lm, coord = rt.mutation_lease_manager, rt.d8_coordinator
    with coord.pass_scope(deadline=1.0):
        with lm.acquire(timeout=1.0) as lease:
            lm._owner_lock.acquire()           # wedge the leaf lock
            box = {}

            def foreign_select():
                try:
                    coord.require_selection_admissible(lease=lease)
                except BaseException as exc:   # noqa: BLE001
                    box["exc"] = exc
            t = _th.Thread(target=foreign_select)
            try:
                t.start()
                t.join(0.3)
                assert t.is_alive(), "the check should block on the leaf lock"
                assert coord._lock.locked() is False      # L5 is FREE
                assert "value" in _run_in_thread(coord.report)
            finally:
                lm._owner_lock.release()
            t.join(5)
            assert not t.is_alive()
            assert box["exc"].reason is D8AdmissionReason.LEASE_FOREIGN
            assert coord._selection_admitted is False
            coord.require_selection_admissible(lease=lease)   # owner: admitted
            assert coord._selection_admitted is True
    rt.close()
