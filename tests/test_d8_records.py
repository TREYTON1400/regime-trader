"""
FULL D8 (scratch discovery): the eight record types -- exact keys both ways,
golden round trips, C-5 wire values, and replay integrity refusals.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

import pytest

import core.mutation_journal as MJ
import core.mutation_journal_record as R
from core.mutation_journal import canonical_bytes, payload_checksum
from core.mutation_journal_replay import JournalIntegrityError
from tests.test_d8_epoch import (  # noqa: F401
    ACCOUNT, NOW, _no_network, broker, fresh_runtime, journal_path,
    open_epoch, replay, write_acknowledged)

FP = "0" * 32
EPOCH = str(uuid.UUID(int=1))
OP = str(uuid.UUID(int=2))
ATT = str(uuid.UUID(int=3))
T1 = str(uuid.UUID(int=4))


def samples():
    digest = MJ.d8_target_set_digest(operation_id=OP, process_epoch=EPOCH,
                                    account_fingerprint=FP,
                                    mode=R.JournalMode.PAPER, targets=(T1,))
    obs = R.Observation(http_status=503, broker_code=None,
                        exception_type="E", note="n")
    return [
        R.ProcessEpochOpenedRecord(1, 2, EPOCH, FP, R.JournalMode.PAPER, NOW),
        R.D8PassOpenedRecord(1, 5, EPOCH, OP, FP, R.JournalMode.PAPER, 2,
                             (T1,), digest, 0, 30.0, NOW),
        R.D8PassNotRunRecord(1, 5, EPOCH, OP,
                             R.D8NotRunReason.LIQUIDATION_ACTIVE, NOW),
        R.D8TargetAdmittedRecord(1, 6, EPOCH, OP, ATT, T1, digest, NOW),
        R.D8TargetSkipRecord(1, 7, EPOCH, OP, T1,
                             R.D8SkipDisposition.ABSENT, NOW, obs),
        R.D8CancelPreparedRecord(1, 8, EPOCH, OP, ATT, FP,
                                 R.JournalMode.PAPER, digest, T1, "rt1-x",
                                 3, 4, NOW),
        R.D8CancelTransitionRecord(1, 9, EPOCH, OP, ATT, T1,
                                   R.D8CancelState.PREPARED,
                                   R.D8CancelState.AMBIGUOUS, NOW, obs),
        R.D8PassClosedRecord(1, 10, EPOCH, OP, R.D8CloseResult.INCOMPLETE,
                             R.D8CloseReason.BUDGET_EXPIRED, NOW),
    ]


KEYS = {
    R.ProcessEpochOpenedRecord: R.PROCESS_EPOCH_OPENED_KEYS,
    R.D8PassOpenedRecord: R.D8_PASS_OPENED_KEYS,
    R.D8PassNotRunRecord: R.D8_PASS_NOT_RUN_KEYS,
    R.D8TargetAdmittedRecord: R.D8_TARGET_ADMITTED_KEYS,
    R.D8TargetSkipRecord: R.D8_TARGET_SKIP_KEYS,
    R.D8CancelPreparedRecord: R.D8_CANCEL_PREPARED_KEYS,
    R.D8CancelTransitionRecord: R.D8_CANCEL_TRANSITION_KEYS,
    R.D8PassClosedRecord: R.D8_PASS_CLOSED_KEYS,
}


class TestWireSchema:

    @pytest.mark.parametrize("record", samples(),
                             ids=lambda r: type(r).__name__)
    def test_golden_round_trip_and_exact_keys(self, record):
        payload = R.D8_SERIALIZERS[type(record)](record)
        assert set(payload) == KEYS[type(record)]
        parsed = R.D8_DESERIALIZERS[payload["record_type"]](
            json.loads(json.dumps(payload)))
        assert parsed == record
        assert R.D8_SERIALIZERS[type(record)](parsed) == payload

    @pytest.mark.parametrize("record", samples(),
                             ids=lambda r: type(r).__name__)
    def test_extra_and_missing_keys_are_refused(self, record):
        payload = R.D8_SERIALIZERS[type(record)](record)
        parse = R.D8_DESERIALIZERS[payload["record_type"]]
        with pytest.raises(R.JournalRecordError):
            parse(dict(payload, extra=1))
        for key in payload:
            if key == "record_type":
                continue
            broken = dict(payload)
            del broken[key]
            with pytest.raises(R.JournalRecordError):
                parse(broken)

    def test_c5_wire_values_are_exact(self):
        assert [m.value for m in R.D8NotRunReason] == [
            "drain_incomplete", "authority_revoked_before_pass",
            "no_eligible_targets", "conflicting_liquidation_debt",
            "budget_expired_before_selection",
            "lease_unavailable_before_selection", "target_set_over_limit",
            "liquidation_active"]
        assert "epoch_not_opened" not in {m.value for m in R.D8NotRunReason}
        assert len(R.D8SkipDisposition) == 11
        assert [m.value for m in R.D8CancelState] == [
            "prepared", "acknowledged", "rejected", "ambiguous", "not_sent"]
        assert [m.value for m in R.D8CloseResult] == ["complete",
                                                       "incomplete"]
        assert len(R.D8CloseReason) == 7

    def test_no_discharge_edge_exists(self):
        for state, nxt in R.D8_LEGAL_TRANSITIONS.items():
            if state is not R.D8CancelState.PREPARED:
                assert nxt == frozenset()

    def test_complete_requires_all_targets_dispositioned_reason(self):
        bad = R.D8PassClosedRecord(1, 10, EPOCH, OP, R.D8CloseResult.COMPLETE,
                                   R.D8CloseReason.BUDGET_EXPIRED, NOW)
        with pytest.raises(R.JournalRecordError):
            R.serialize_d8_pass_closed(bad)

    def test_digest_mismatch_is_detected_by_the_storage_layer(self):
        rec = samples()[1]._replace(target_set_digest="f" * 64)
        assert MJ.d8_pass_digest_error(rec) is not None
        assert MJ.d8_pass_digest_error(samples()[1]) is None

    def test_pass_opened_line_with_64_targets_fits_the_frame_limit(self):
        from core.mutation_journal import MAX_RECORD_BYTES, frame_record
        targets = tuple(sorted(str(uuid.UUID(int=10 ** 30 + i))
                               for i in range(64)))
        digest = MJ.d8_target_set_digest(
            operation_id=OP, process_epoch=EPOCH, account_fingerprint=FP,
            mode=R.JournalMode.PAPER, targets=targets)
        rec = R.D8PassOpenedRecord(1, 5, EPOCH, OP, FP, R.JournalMode.PAPER,
                                   2, targets, digest, 0, 30.0, NOW)
        assert len(frame_record(R.serialize_d8_pass_opened(rec))) <= \
            MAX_RECORD_BYTES


def _append_raw(path, payload):
    line = json.dumps({"checksum": payload_checksum(payload),
                       "payload": payload},
                      sort_keys=True, separators=(",", ":")).encode() + b"\n"
    with open(path, "ab") as fh:
        fh.write(line)


class TestReplayIntegrity:

    def _base(self, tmp_path):
        rt = fresh_runtime(tmp_path)
        epoch = open_epoch(rt)
        seq = rt.session.writer.next_seq
        rt.close()
        return epoch, seq

    def test_v2_or_unknown_record_type_fails_closed(self, tmp_path):
        epoch, seq = self._base(tmp_path)
        _append_raw(journal_path(tmp_path), {
            "journal_schema": 1, "record_type": "d8_pass_not_run_v2",
            "seq": seq, "process_epoch": epoch.process_epoch,
            "operation_id": OP, "reason": "drain_incomplete",
            "recorded_at": NOW.isoformat()})
        with pytest.raises(JournalIntegrityError):
            replay(tmp_path)

    def test_foreign_epoch_record_fails_closed(self, tmp_path):
        epoch, seq = self._base(tmp_path)
        _append_raw(journal_path(tmp_path), R.serialize_d8_pass_not_run(
            R.D8PassNotRunRecord(1, seq, EPOCH, OP,
                                 R.D8NotRunReason.DRAIN_INCOMPLETE, NOW)))
        with pytest.raises(JournalIntegrityError):
            replay(tmp_path)

    def test_second_span_outcome_fails_closed(self, tmp_path):
        epoch, seq = self._base(tmp_path)
        for i in range(2):
            _append_raw(journal_path(tmp_path), R.serialize_d8_pass_not_run(
                R.D8PassNotRunRecord(
                    1, seq + i, epoch.process_epoch,
                    str(uuid.UUID(int=100 + i)),
                    R.D8NotRunReason.DRAIN_INCOMPLETE, NOW)))
        with pytest.raises(JournalIntegrityError):
            replay(tmp_path)

    def test_writer_refuses_a_second_span_outcome_before_write(self,
                                                               tmp_path):
        rt = fresh_runtime(tmp_path)
        try:
            epoch = open_epoch(rt)
            w = rt.session.writer
            first = w.append_d8_pass_not_run_at_next_seq(
                operation_id=OP, reason=R.D8NotRunReason.DRAIN_INCOMPLETE,
                recorded_at=NOW)
            assert first.process_epoch == epoch.process_epoch  # writer-bound
            size = journal_path(tmp_path).stat().st_size
            from core.mutation_journal import MutationJournalError
            with pytest.raises(MutationJournalError):
                w.append_d8_pass_not_run_at_next_seq(
                    operation_id=str(uuid.UUID(int=9)),
                    reason=R.D8NotRunReason.DRAIN_INCOMPLETE,
                    recorded_at=NOW)
            assert journal_path(tmp_path).stat().st_size == size
            assert w.state.value == "ready"
        finally:
            rt.close()

    def test_legacy_cancel_for_a_d8_target_is_refused(self, tmp_path):
        from tests.test_d8_pass_states import setup, run, Clock
        orch, rt, ex, client = setup(tmp_path, n=1)
        rt.d8_coordinator._clock = Clock(0.0)
        run(orch)
        w = rt.session.writer
        with pytest.raises(Exception) as err:
            w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
                journal_schema=1, cancel_id=str(uuid.UUID(int=77)),
                target_broker_order_id=broker(1),
                account_fingerprint=w.fingerprint, mode=w.mode,
                created_at=NOW, seq=1))
        assert "D8" in str(err.value)
        rt.d8_coordinator._send_unresolved = False
        rt.close()
