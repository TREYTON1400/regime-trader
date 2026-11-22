"""
FULL D8 (scratch discovery): CE-3 allowlist v2 = 28 records / 27 enums /
62 fields / 6 containers, v1 entries identical by identity and order, and
F-4 option (a): exactly eight mirrored observation paths.
"""
from __future__ import annotations

import enum
import uuid

import pytest

import core.mutation_journal as MJ
import core.mutation_journal_record as R
from tests.test_d8_epoch import NOW  # noqa: F401

V1_RECORDS = 20
V1_ENUMS = 22


def test_version_and_counts():
    assert MJ._RW1_ALLOWLIST_VERSION == 2
    assert len(MJ._RW1_RECORD_TYPES) == 28
    assert len(MJ._RW1_ENUM_TYPES) == 27
    assert len(MJ._RW1_CANON_FIELDS) == 62
    assert len(MJ._RW1_CANON_CONTAINERS) == 6


def test_v2_appends_after_v1_in_order():
    assert MJ._RW1_RECORD_TYPES[V1_RECORDS:] == (
        R.ProcessEpochOpenedRecord, R.D8PassOpenedRecord,
        R.D8PassNotRunRecord, R.D8TargetAdmittedRecord, R.D8TargetSkipRecord,
        R.D8CancelPreparedRecord, R.D8CancelTransitionRecord,
        R.D8PassClosedRecord)
    assert MJ._RW1_ENUM_TYPES[V1_ENUMS:] == (
        R.D8NotRunReason, R.D8SkipDisposition, R.D8CancelState,
        R.D8CloseResult, R.D8CloseReason)
    assert MJ._RW1_RECORD_TYPES[0] is R.Observation
    assert MJ._RW1_RECORD_TYPES[V1_RECORDS - 1].__name__ == "OrderIntent"


def test_exactly_eight_d8_observation_paths():
    d8 = {p for p in MJ._RW1_CANON_FIELDS if p[0].startswith("D8")}
    assert d8 == {(rec, "last_observation." + f)
                  for rec in ("D8CancelTransitionRecord", "D8TargetSkipRecord")
                  for f in ("broker_code", "exception_type", "http_status",
                            "note")}
    assert not any(c.startswith(("D8", "ProcessEpoch"))
                   for c in MJ._RW1_CANON_CONTAINERS)


class _Code(enum.IntEnum):
    NOT_FOUND = 40410000


def _transition(obs):
    return R.D8CancelTransitionRecord(
        1, 1, str(uuid.UUID(int=1)), str(uuid.UUID(int=2)),
        str(uuid.UUID(int=3)), str(uuid.UUID(int=4)),
        R.D8CancelState.PREPARED, R.D8CancelState.AMBIGUOUS, NOW, obs)


def test_intenum_broker_code_is_converted_at_a_listed_path():
    rec = _transition(R.Observation(broker_code=_Code.NOT_FOUND))
    out = MJ._rw1_canonical_record(rec, R.D8CancelTransitionRecord)
    assert type(out.last_observation.broker_code) is int
    assert out.last_observation.broker_code == 40410000


def test_a_subclass_at_an_unlisted_d8_path_is_refused_before_the_lock():
    class Sub(str):
        pass
    rec = _transition(None)._replace(attempt_id=Sub(str(uuid.UUID(int=3))))
    with pytest.raises(MJ.JournalInputTypeError):
        MJ._rw1_canonical_record(rec, R.D8CancelTransitionRecord)


def test_a_d8_record_subclass_is_refused():
    class Sub(R.D8PassClosedRecord):
        pass
    rec = Sub(1, 1, str(uuid.UUID(int=1)), str(uuid.UUID(int=2)),
              R.D8CloseResult.INCOMPLETE, R.D8CloseReason.ATTEMPT_ERROR, NOW)
    with pytest.raises(MJ.JournalInputTypeError):
        MJ._rw1_canonical_record(rec, R.D8PassClosedRecord)


def test_exact_v1_records_are_returned_identically():
    rec = R.CancelPreparedRecord(
        journal_schema=1, cancel_id=str(uuid.UUID(int=5)),
        target_broker_order_id=str(uuid.UUID(int=6)),
        account_fingerprint="0" * 32, mode=R.JournalMode.PAPER,
        created_at=NOW, seq=2)
    assert MJ._rw1_canonical_record(rec, R.CancelPreparedRecord) is rec
