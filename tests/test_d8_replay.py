"""
FULL D8 (scratch discovery): replay folds -- positional cur(s), span
closure, D-5 ordering, forged outcomes, every PREPARED blocking forever,
and the orphan-epoch diagnostic (log only).
"""
from __future__ import annotations

import json
import uuid

import pytest

import core.mutation_journal as MJ
import core.mutation_journal_record as R
from core.mutation_journal_replay import JournalIntegrityError
from tests.test_d8_epoch import (  # noqa: F401
    NOW, _no_network, broker, fresh_runtime, journal_path, open_epoch,
    replay)
from tests.test_d8_pass_states import Clock, run, setup
from tests.test_d8_records import _append_raw


def _completed(tmp_path, **kw):
    orch, rt, ex, client = setup(tmp_path, n=1, **kw)
    rt.d8_coordinator._clock = Clock(0.0)
    run(orch)
    rt.d8_coordinator._send_unresolved = False
    rt.close()


def _last(tmp_path, record_type):
    lines = journal_path(tmp_path).read_bytes().splitlines()
    for line in reversed(lines):
        p = json.loads(line)["payload"]
        if p["record_type"] == record_type:
            return p
    raise AssertionError(record_type)


def _next(tmp_path):
    return json.loads(journal_path(tmp_path).read_bytes().splitlines()[-1]
                      )["payload"]["seq"] + 1


def test_every_prepared_blocks_whatever_followed(tmp_path):
    _completed(tmp_path)
    result = replay(tmp_path)
    assert len(result.d8_cancel_reconciliation) == 1
    assert result.mutation_reconciliation_required


def test_a_second_outcome_is_refused(tmp_path):
    _completed(tmp_path)
    tr = dict(_last(tmp_path, "d8_cancel_transition_v1"))
    tr.update(seq=_next(tmp_path), state="rejected")
    _append_raw(journal_path(tmp_path), tr)
    with pytest.raises(JournalIntegrityError):
        replay(tmp_path)


def test_a_record_after_a_new_epoch_for_the_old_operation_is_refused(
        tmp_path):
    _completed(tmp_path)
    rt = fresh_runtime(tmp_path)
    open_epoch(rt)
    rt.close()
    closed = dict(_last(tmp_path, "d8_pass_closed_v1"))
    closed.update(seq=_next(tmp_path))
    _append_raw(journal_path(tmp_path), closed)
    with pytest.raises(JournalIntegrityError):
        replay(tmp_path)


def test_forged_complete_is_refused(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    coord._clock = Clock(0.0)
    with coord.pass_scope(deadline=1.0):
        handle = coord.open_pass(coord.selection_snapshot(),
                                 budget_seconds=30.0)
    seq = rt.session.writer.next_seq
    epoch = handle.process_epoch
    rt.close()
    _append_raw(journal_path(tmp_path), R.serialize_d8_pass_closed(
        R.D8PassClosedRecord(1, seq, epoch, handle.operation_id,
                             R.D8CloseResult.COMPLETE,
                             R.D8CloseReason.ALL_TARGETS_DISPOSITIONED, NOW)))
    with pytest.raises(JournalIntegrityError):
        replay(tmp_path)


def test_transition_without_prepared_is_refused(tmp_path):
    orch, rt, ex, client = setup(tmp_path, n=1)
    coord = rt.d8_coordinator
    coord._clock = Clock(0.0)
    with coord.pass_scope(deadline=1.0):
        handle = coord.open_pass(coord.selection_snapshot(),
                                 budget_seconds=30.0)
    seq = rt.session.writer.next_seq
    rt.close()
    _append_raw(journal_path(tmp_path), R.serialize_d8_cancel_transition(
        R.D8CancelTransitionRecord(
            1, seq, handle.process_epoch, handle.operation_id,
            str(uuid.UUID(int=5)), handle.targets[0],
            R.D8CancelState.PREPARED, R.D8CancelState.ACKNOWLEDGED, NOW,
            None)))
    with pytest.raises(JournalIntegrityError):
        replay(tmp_path)


def test_orphan_epochs_are_a_diagnostic_count_only(tmp_path):
    for _ in range(3):
        rt = fresh_runtime(tmp_path)
        open_epoch(rt)
        rt.close()
    result = replay(tmp_path)
    assert R.d8_epochs_without_activity(result.d8_state) == 3
    assert result.d8_cancel_reconciliation == ()
    assert not result.mutation_reconciliation_required


def test_resumed_writer_refuses_what_replay_would_refuse(tmp_path):
    _completed(tmp_path)
    rt = fresh_runtime(tmp_path)
    try:
        w = rt.session.writer
        with pytest.raises(MJ.MutationJournalError):
            w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
                journal_schema=1, cancel_id=str(uuid.UUID(int=6)),
                target_broker_order_id=broker(1),
                account_fingerprint=w.fingerprint, mode=w.mode,
                created_at=NOW, seq=1))
    finally:
        rt.close()
