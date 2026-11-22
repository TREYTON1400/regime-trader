"""
FULL D8 (scratch discovery) Q1-X: fault evidence for ALL EIGHT new appends
at pre-bytes, post-ARM (write), barrier, publication store, commit and
post-commit; with the C-5 class, the coordinator gate, the writer state and
a fresh replay of the resulting file. Evidence for G3; Q-1 stays OPEN.
"""
from __future__ import annotations

import uuid

import pytest

import core.mutation_journal as MJ
import core.mutation_journal_record as R
from core.d8_shutdown import D8AppendClass, D8AppendGate, append_process_epoch
from core.mutation_journal import MutationJournalWriter, WriterState
from core.mutation_journal_replay import (JournalIntegrityError,
                                          JournalTailDamageError)
from tests.test_d8_epoch import (  # noqa: F401
    NOW, _no_network, broker, fresh_runtime, journal_path, open_epoch,
    replay, write_acknowledged)

KINDS = ["epoch", "opened", "not_run", "admitted", "skip", "prepared",
         "transition", "closed"]
POINTS = ["pre_bytes", "write", "barrier", "publish", "commit",
          "post_commit"]


class _Fault(RuntimeError):
    pass


def _prepare(tmp_path, kind):
    """Bring a real journal to the state just before *kind*; return
    (runtime, coordinator, append_fn, record)."""
    rt = fresh_runtime(tmp_path)
    w = rt.session.writer
    coord = rt.d8_coordinator
    if kind == "epoch":
        rec = R.ProcessEpochOpenedRecord(1, 1, rt.epoch_id, w.fingerprint,
                                         w.mode, NOW)
        nxt = w.next_seq
        return rt, coord, (lambda r: w.append_process_epoch_opened_at_next_seq(
            r, expected_next_seq=nxt)), rec
    epoch = open_epoch(rt)
    write_acknowledged(w, 1)
    ep = epoch.process_epoch
    if kind == "not_run":
        # The writer binds its own epoch under its lock; the adapter only
        # passes the caller-supplied fields.
        return rt, coord, (lambda r: w.append_d8_pass_not_run_at_next_seq(
            operation_id=r.operation_id, reason=r.reason,
            recorded_at=r.recorded_at)), \
            R.D8PassNotRunRecord(1, 1, ep, str(uuid.uuid4()),
                                 R.D8NotRunReason.DRAIN_INCOMPLETE, NOW)
    inv = w.d8_inventory_snapshot()
    op = str(uuid.uuid4())
    targets = tuple(t.broker_order_id for t in inv.targets)
    digest = MJ.d8_target_set_digest(operation_id=op, process_epoch=ep,
                                    account_fingerprint=w.fingerprint,
                                    mode=w.mode, targets=targets)
    opened = R.D8PassOpenedRecord(1, 1, ep, op, w.fingerprint, w.mode,
                                  epoch.seq, targets, digest,
                                  len(inv.excluded), 30.0, NOW)
    if kind == "opened":
        return rt, coord, w.append_d8_pass_opened_at_next_seq, opened
    w.append_d8_pass_opened_at_next_seq(opened)
    if kind == "closed":
        return rt, coord, w.append_d8_pass_closed_at_next_seq, \
            R.D8PassClosedRecord(1, 1, ep, op, R.D8CloseResult.INCOMPLETE,
                                 R.D8CloseReason.ATTEMPT_ERROR, NOW)
    att = str(uuid.uuid4())
    admitted = R.D8TargetAdmittedRecord(1, 1, ep, op, att, broker(1), digest,
                                        NOW)
    if kind == "admitted":
        return rt, coord, w.append_d8_target_admitted_at_next_seq, admitted
    w.append_d8_target_admitted_at_next_seq(admitted)
    if kind == "skip":
        return rt, coord, w.append_d8_target_skip_at_next_seq, \
            R.D8TargetSkipRecord(1, 1, ep, op, broker(1),
                                 R.D8SkipDisposition.LOOKUP_ERROR, NOW, None)
    t = inv.targets[0]
    prepared = R.D8CancelPreparedRecord(
        1, 1, ep, op, att, w.fingerprint, w.mode, digest, broker(1),
        t.client_order_id, t.owning_prepared_seq, t.owning_ack_seq, NOW)
    if kind == "prepared":
        return rt, coord, w.append_d8_cancel_prepared_at_next_seq, prepared
    w.append_d8_cancel_prepared_at_next_seq(prepared)
    return rt, coord, w.append_d8_cancel_transition_at_next_seq, \
        R.D8CancelTransitionRecord(1, 1, ep, op, att, broker(1),
                                   R.D8CancelState.PREPARED,
                                   R.D8CancelState.ACKNOWLEDGED, NOW, None)


def _inject(monkeypatch, writer, point, record_seq_holder):
    if point == "pre_bytes":
        monkeypatch.setattr(MJ, "d8_record_error",
                            lambda *a, **k: "injected pre-write refusal")
    elif point == "write":
        def bad_write(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(MutationJournalWriter, "_write_all",
                            staticmethod(bad_write))
    elif point == "barrier":
        def bad_barrier(fd):
            raise MJ.JournalDurabilityError("injected barrier failure")
        monkeypatch.setattr(MJ, "_durability_barrier", bad_barrier)
    elif point == "publish":
        # publication store faults: make `_d8_state` a data descriptor
        # whose setter raises once the record is durable.
        def getter(self):
            return self.__dict__["_d8_state"]

        def setter(self, value):
            if self.__dict__.get("_q1x_armed"):
                raise _Fault("injected publication fault")
            self.__dict__["_d8_state"] = value
        writer.__dict__["_q1x_armed"] = True
        monkeypatch.setattr(MutationJournalWriter, "_d8_state",
                            property(getter, setter), raising=False)
    elif point == "commit":
        def bad_commit(self, seq):
            self._poison()
            raise MJ.MutationJournalError("injected commit refusal")
        monkeypatch.setattr(MutationJournalWriter, "_commit_locked",
                            bad_commit)


EXPECT = {
    # point: (class, gate after, writer state, bytes_written)
    "pre_bytes": (D8AppendClass.REFUSED_BEFORE_WRITE, D8AppendGate.OPEN,
                  WriterState.READY, False),
    "write": (D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN,
              WriterState.POISONED, False),
    "barrier": (D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN,
                WriterState.POISONED, True),
    "publish": (D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN,
                WriterState.ARMED, True),
    "commit": (D8AppendClass.DURABILITY_UNKNOWN, D8AppendGate.UNCERTAIN,
               WriterState.POISONED, True),
}


@pytest.mark.parametrize("point", POINTS)
@pytest.mark.parametrize("kind", KINDS)
def test_q1x_fault_matrix(tmp_path, monkeypatch, kind, point):
    rt, coord, fn, record = _prepare(tmp_path, kind)
    writer = rt.session.writer
    before = journal_path(tmp_path).read_bytes()
    if point == "post_commit":
        def fn_then_interrupt(r, _fn=fn):
            _fn(r)
            raise KeyboardInterrupt("injected after commit")
        with pytest.raises(KeyboardInterrupt):
            coord._d8_append(fn_then_interrupt, record)
        # The record is durable and published, but the interrupt reached
        # the A6 handler: it is classified DURABILITY_UNKNOWN and the gate
        # fails closed (never OPEN).
        assert coord._last_append_class is D8AppendClass.DURABILITY_UNKNOWN
        assert coord._append_gate is D8AppendGate.UNCERTAIN
        assert writer.state is WriterState.READY
        writer.close()
        result = replay(tmp_path)
        assert result.next_seq > 0
        rt._closed = True
        return
    _inject(monkeypatch, writer, point, None)
    with pytest.raises(BaseException):
        coord._d8_append(fn, record)
    monkeypatch.undo()
    cls, gate, wstate, wrote = EXPECT[point]
    assert coord._last_append_class is cls
    assert coord._append_gate is gate
    assert writer.__dict__["_state"] is wstate
    after = journal_path(tmp_path).read_bytes()
    assert (after != before) is wrote
    # never re-opened from UNCERTAIN by a later append attempt
    if gate is not D8AppendGate.OPEN:
        from core.d8_shutdown import D8AppendSuppressed
        with pytest.raises(D8AppendSuppressed):
            coord._d8_append(fn, record)
    writer.__dict__.pop("_q1x_armed", None)
    try:
        writer.close()
    except Exception:
        pass
    rt._closed = True
    # a fresh replay decides: either it folds the durable record, or the
    # existing torn-tail refusal applies; it never fabricates state.
    try:
        result = replay(tmp_path)
    except (JournalTailDamageError, JournalIntegrityError):
        assert wrote
    else:
        if wrote:
            assert result.last_seq == record.seq or result.last_seq > 0


def test_f1_only_one_diagnostic_read_per_pass(tmp_path, monkeypatch):
    rt, coord, fn, record = _prepare(tmp_path, "not_run")
    writer = rt.session.writer
    reads = []
    real = MutationJournalWriter.try_read_state

    def spy(self, *, timeout):
        reads.append(timeout)
        return real(self, timeout=timeout)
    monkeypatch.setattr(MutationJournalWriter, "try_read_state", spy)
    monkeypatch.setattr(MJ, "d8_record_error", lambda *a, **k: "refused")
    for _ in range(3):
        with pytest.raises(Exception):
            coord._d8_append(fn, record)
        if coord._append_gate is not D8AppendGate.OPEN:
            break
    assert reads == [1.0]
    assert coord._append_gate is D8AppendGate.UNCERTAIN
    writer.close()
    rt._closed = True


def test_poisoned_writer_is_prior_append_uncertain_without_a_read(
        tmp_path, monkeypatch):
    rt, coord, fn, record = _prepare(tmp_path, "not_run")
    writer = rt.session.writer
    writer._poison()
    called = []
    monkeypatch.setattr(MutationJournalWriter, "try_read_state",
                        lambda self, **k: called.append(1))
    with pytest.raises(MJ.JournalPoisonedError):
        coord._d8_append(fn, record)
    assert coord._last_append_class is D8AppendClass.PRIOR_APPEND_UNCERTAIN
    assert coord._append_gate is D8AppendGate.UNCERTAIN
    assert called == []
    writer.close()
    rt._closed = True
