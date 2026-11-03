"""
tests/test_submission_determination_journal.py -- F17 S1 Stage 1.

The CHECK-ONLY `submission_determination` record against real, test-local
journals with fake data and no network (contract Revision 3, sha256
67202a08...): the writer's one atomic append, replay, writer/replay parity,
pre-write refusal leaving the writer usable, durability and poisoning, torn
tails, hydration, and the non-discharge invariants (state, debt, gate,
HALT and authority inputs unchanged).

Also the shared builders the other S1 suites import.

NOTHING HERE READS A BROKER, and nothing here is wired to production.
"""
import datetime as dt
import hashlib
import pathlib

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal import (
    JournalPoisonedError,
    MutationJournalError,
    WriterState,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    SubmissionDeterminationReason as Reason,
    SubmissionDeterminationRecord as DetRec,
    SubmissionObservationKind as K,
    SubmissionOrderStatus as St,
)
from core.mutation_journal_replay import (
    JournalIntegrityError,
    JournalTailDamageError,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from tests.test_submission_observation_journal import (  # noqa: F401
    ACCOUNT,
    FP,
    PAPER,
    S,
    T0,
    T1,
    X,
    Y,
    Z,
    _line,
    _open,
    _path,
    _prep,
    _sha,
    _tr,
    append_raw,
    debt,
    digest_of,
    obs,
    resume,
    to_state,
    with_prepared,
)

BLOCKING = (S.PREPARED, S.AMBIGUOUS, S.UNRESOLVED, S.LOOKUP_REPORTED_ABSENT)
ROW = "submission_determination"
C1 = "0f6b8d2e-3c41-4a7e-9b55-2d8e1f4a6c90"
C2 = "1a7c9e3f-4d52-4b8f-8c66-3e9f2a5b7d01"
W = "d4e5f6a7-8192-4d0e-9f2a-3b4c5d6e7f80"


# ---------------------------------------------------------------------------
# Shared builders (imported by the other S1 suites)
# ---------------------------------------------------------------------------

def det(prepared, *, state=S.PREPARED, cand=X, status=St.CANCELED,
        refs=(), unexplained=False, sweep=False, at=T1, **over):
    """A determination for *prepared*, carrying SEQ_UNASSIGNED."""
    fields = dict(
        journal_schema=JOURNAL_SCHEMA,
        client_order_id=prepared.client_order_id,
        prepared_seq=prepared.seq, prepared_digest=digest_of(prepared),
        determined_state=state, account_fingerprint=FP, mode=PAPER,
        candidate_broker_order_id=cand, order_status=status,
        filled_quantity=0.0, filled_qty_reported=True,
        fields_consistent=True, order_class="simple",
        replaces_present=False, replaced_by_present=False,
        legs_present=False, referencing_cancel_ids=tuple(refs),
        cancel_reference_unexplained=unexplained,
        liquidation_sweep_present=sweep, policy_id="S1-v1",
        observed_at=at, seq=SEQ_UNASSIGNED)
    fields.update(over)
    return DetRec(**fields)


def placed(prepared, *, seq=50, **kw):
    """A determination with a concrete seq, for record-layer-only tests."""
    return det(prepared, **kw)._replace(seq=seq)


def payload_of(prepared, *, seq, **kw):
    return R.serialize_submission_determination(
        det(prepared, **kw)._replace(seq=seq))


def cancel(w, cancel_id, target):
    """Append a cancellation PREPARED naming *target*."""
    return w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
        journal_schema=1, cancel_id=cancel_id,
        target_broker_order_id=target, account_fingerprint=w.fingerprint,
        mode=PAPER, created_at=T0, seq=SEQ_UNASSIGNED))


def liquidation(w, *, order_id=None):
    """
    Append an accepted trip and a liquidation PREPARED (cancel_open_orders),
    and -- when *order_id* is given -- an ACKNOWLEDGED outcome whose one
    SUCCEEDED entry is that close order.
    """
    from tests.test_liquidation_journal import prepared_for, trip_record
    from tests.test_liquidation_outcome import outcome_for, succ
    trip = w.append_risk_trip_accepted_at_next_seq(
        trip_record(account=ACCOUNT)._replace(
            account_fingerprint=FP, source_trip_key=J.risk_trip_source_key(
                account_fingerprint=FP, mode=PAPER,
                status=R.RiskTripStatus.HALTED_DAILY, daily_dd=-0.04,
                weekly_dd=0.0, peak_dd=-0.035, trip_at=1790000000.25)))
    attempt = w.append_liquidation_prepared_at_next_seq(prepared_for(trip))
    if order_id is not None:
        w.append_liquidation_outcome_at_next_seq(
            outcome_for(attempt, observations=(succ(order_id=order_id),)))
    return attempt


def _snapshot(w):
    return (w.next_seq, w.submission_determinations,
            w.submission_observations, dict(w._submission_states),
            {k: frozenset(v) for k, v in w._transition_holders.items()})


def refused(w, base, record, reason):
    """Pre-write refusal: nothing written, no seq, nothing published,
    the writer still READY and usable. Returns the error."""
    before_bytes, before = _sha(base), _snapshot(w)
    with pytest.raises(MutationJournalError) as info:
        w.append_submission_determination_at_next_seq(record)
    assert not isinstance(info.value, JournalPoisonedError)
    assert "(%s)" % reason.value in str(info.value), str(info.value)
    assert _sha(base) == before_bytes
    assert _snapshot(w) == before
    assert w.state is WriterState.READY
    return info.value


def det_views(state):
    return (state.latest, dict(state.candidates), dict(state.by_intent))


# ===========================================================================
# 1. Append, replay and parity
# ===========================================================================

class TestAppendAndReplay:

    @pytest.mark.parametrize("state", BLOCKING)
    def test_01_append_is_durable_and_replays_identically(self, tmp_path,
                                                          state):
        s, (p,) = with_prepared(tmp_path, _prep(), states=[to_state(state)])
        w = s.writer
        written = w.append_submission_determination_at_next_seq(
            det(p, state=state))
        assert written.seq == p.seq + 1 + len(to_state(state))
        held = det_views(w.submission_determinations)
        s.close()
        r = resume(tmp_path)
        try:
            assert det_views(r.result.submission_determinations) == held
            assert det_views(r.writer.submission_determinations) == held
            assert r.result.submission_determinations.latest == (written,)
        finally:
            r.writer.close()

    def test_02_the_candidate_index_is_check_only(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        before = (dict(w.submission_observations.owners),
                  dict(w.submission_observations.reservations),
                  {k: set(v) for k, v in w._transition_holders.items()})
        w.append_submission_determination_at_next_seq(det(p))
        state = w.submission_determinations
        assert dict(state.candidates) == {X: frozenset({p.client_order_id})}
        assert dict(state.by_intent) == {p.client_order_id: frozenset({X})}
        assert (dict(w.submission_observations.owners),
                dict(w.submission_observations.reservations),
                {k: set(v) for k, v in w._transition_holders.items()}) \
            == before
        s.close()

    def test_03_exact_repeat_is_idempotent_for_the_indexes(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        first = w.append_submission_determination_at_next_seq(det(p))
        idx = (dict(w.submission_determinations.candidates),
               dict(w.submission_determinations.by_intent))
        second = w.append_submission_determination_at_next_seq(det(p))
        assert second.seq == first.seq + 1
        assert (dict(w.submission_determinations.candidates),
                dict(w.submission_determinations.by_intent)) == idx
        assert w.submission_determinations.latest == (second,)
        s.close()

    def test_04_reopen_cycles_preserve_both_indexes(self, tmp_path):
        s, (p, q) = with_prepared(tmp_path, _prep(1), _prep(2))
        s.writer.append_submission_observation_at_next_seq(
            obs(q, K.INCONSISTENT_FIELDS, candidate_broker_order_id=Y))
        s.writer.append_submission_determination_at_next_seq(det(p))
        s.close()
        for _ in range(3):
            r = resume(tmp_path)
            assert dict(r.writer.submission_observations.candidates) == {
                Y: frozenset({q.client_order_id})}
            assert dict(r.writer.submission_determinations.candidates) == {
                X: frozenset({p.client_order_id})}
            r.writer.close()


# ===========================================================================
# 2. Pre-write refusal (P2, P3) leaves the writer usable
# ===========================================================================

class TestPreWriteRefusal:

    def test_10_wrong_account_or_mode_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        refused(s.writer, tmp_path, det(p, account_fingerprint="f" * 32),
                Reason.JOURNAL_CONTEXT_MISMATCH)
        s.close()

    def test_11_no_prepared_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        ghost = _prep(9)._replace(seq=p.seq)
        refused(s.writer, tmp_path, det(ghost),
                Reason.PREPARED_BINDING_MISMATCH)
        s.close()

    @pytest.mark.parametrize("over", [{"prepared_seq": 3},
                                      {"prepared_digest": "0" * 64}],
                             ids=["seq", "digest"])
    def test_12_binding_mismatch_refuses(self, tmp_path, over):
        # Two intents, so seq 3 is a real PREPARED -- just not p's.
        s, (p, _q) = with_prepared(tmp_path, _prep(1), _prep(2))
        refused(s.writer, tmp_path, det(p, **over),
                Reason.PREPARED_BINDING_MISMATCH)
        s.close()

    def test_13_claimed_state_must_equal_current(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        refused(s.writer, tmp_path, det(p, state=S.PREPARED),
                Reason.STATE_NOT_ELIGIBLE)
        s.close()

    @pytest.mark.parametrize("steps", [
        ((S.PREPARED, S.ACKNOWLEDGED, X),),
        ((S.PREPARED, S.REJECTED, None),)], ids=["acknowledged", "rejected"])
    def test_14_non_blocking_intent_refuses(self, tmp_path, steps):
        s, (p,) = with_prepared(tmp_path, _prep(), states=[steps])
        # Claiming a blocking state the intent is not in.
        refused(s.writer, tmp_path, det(p, state=S.PREPARED),
                Reason.STATE_NOT_ELIGIBLE)
        s.close()

    def test_15_notional_prepared_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep(qty=None, notional=500.0))
        refused(s.writer, tmp_path, det(p), Reason.NOTIONAL_INTENT)
        s.close()

    def test_16_timestamp_before_prepared_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        refused(s.writer, tmp_path,
                det(p, at=T0 - dt.timedelta(seconds=1)),
                Reason.RECORD_INVALID)
        s.close()

    def test_17_malformed_record_refuses_before_any_byte(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        before = _sha(tmp_path)
        with pytest.raises(MutationJournalError, match="record_invalid"):
            s.writer.append_submission_determination_at_next_seq(
                det(p, filled_quantity=1.0))
        assert _sha(tmp_path) == before
        assert s.writer.state is WriterState.READY
        # Still usable: a valid determination is then accepted.
        s.writer.append_submission_determination_at_next_seq(det(p))
        s.close()

    def test_18_wrong_snapshot_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        cancel(s.writer, C1, X)
        refused(s.writer, tmp_path, det(p), Reason.RECORD_INVALID)
        refused(s.writer, tmp_path, det(p, refs=(C1,), unexplained=False),
                Reason.RECORD_INVALID)
        s.writer.append_submission_determination_at_next_seq(
            det(p, refs=(C1,), unexplained=True))
        s.close()

    def test_19_sweep_disclosure_must_equal_the_prefix(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        liquidation(s.writer)
        refused(s.writer, tmp_path, det(p), Reason.RECORD_INVALID)
        s.writer.append_submission_determination_at_next_seq(
            det(p, sweep=True))
        s.close()


# ===========================================================================
# 3. Bounds: refusal before writing, never truncation
# ===========================================================================

class TestBounds:

    def test_20_cancel_reference_limit_refuses_insufficient(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        ids = sorted("%08x-0000-4000-8000-%012x" % (i, i)
                     for i in range(R.MAX_S1_REFERENCING_CANCEL_IDS + 1))
        for cid in ids:
            cancel(s.writer, cid, X)
        refs = tuple(ids[:R.MAX_S1_REFERENCING_CANCEL_IDS])
        err = refused(s.writer, tmp_path,
                      det(p, refs=refs, unexplained=True),
                      Reason.CANCEL_REFERENCES_EXCEED_LIMIT)
        assert Reason.CANCEL_REFERENCES_EXCEED_LIMIT in \
            R.S1_INSUFFICIENT_REASONS
        assert "17" in str(err)
        s.close()

    def test_21_exactly_the_limit_is_accepted_and_frames_within_bound(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        ids = sorted("%08x-0000-4000-8000-%012x" % (i, i)
                     for i in range(R.MAX_S1_REFERENCING_CANCEL_IDS))
        for cid in ids:
            cancel(s.writer, cid, X)
        written = s.writer.append_submission_determination_at_next_seq(
            det(p, refs=tuple(ids), unexplained=True))
        line = J.frame_record(R.serialize_submission_determination(written))
        assert len(line) <= R.MAX_SUBMISSION_DETERMINATION_FRAME_BYTES
        s.close()


# ===========================================================================
# 4. Durability, publication and poisoning
# ===========================================================================

class TestDurability:

    def test_30_barrier_failure_poisons(self, tmp_path, monkeypatch):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        before = w.submission_determinations

        def _fail(fd):
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", _fail)
        with pytest.raises(Exception):
            w.append_submission_determination_at_next_seq(det(p))
        assert w.state is WriterState.POISONED
        assert w.submission_determinations is before
        with pytest.raises(MutationJournalError):
            w.append_submission_determination_at_next_seq(det(p))
        s.close()

    def test_31_failure_after_durability_before_publication_poisons(
            self, tmp_path, monkeypatch):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        real = J.MutationJournalWriter._append_payload_locked

        def _durable_then_fail(self, payload, seq):
            real(self, payload, seq)
            raise KeyboardInterrupt("after durability")
        monkeypatch.setattr(J.MutationJournalWriter,
                            "_append_payload_locked", _durable_then_fail)
        before = w.submission_determinations
        with pytest.raises(KeyboardInterrupt):
            w.append_submission_determination_at_next_seq(det(p))
        assert w.state is WriterState.POISONED
        assert w.submission_determinations is before
        monkeypatch.undo()
        s.close()
        # The durable record replays: it was written, never published.
        r = resume(tmp_path)
        assert len(r.result.submission_determinations.latest) == 1
        assert r.result.reconciliation == (p.client_order_id,)
        r.writer.close()

    def test_32_torn_determination_tail_is_refused_not_repaired(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        line = _line(payload_of(p, seq=3))
        with open(_path(tmp_path), "ab") as f:
            f.write(line[: len(line) // 2])
        before = _sha(tmp_path)
        with pytest.raises(JournalTailDamageError):
            resume(tmp_path)
        assert _sha(tmp_path) == before


# ===========================================================================
# 5. Replay parity: forged records are refused, never repaired
# ===========================================================================

class TestReplayParity:

    def _forge(self, base, *build):
        """Seed, then append crafted lines; return the replay error."""
        with pytest.raises(JournalIntegrityError) as info:
            resume(base)
        return info.value

    def test_40_forged_state_claim_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        s.close()
        append_raw(tmp_path, payload_of(p, seq=4, state=S.PREPARED))
        err = self._forge(tmp_path)
        assert "state_not_eligible" in str(err)

    def test_41_forged_terminal_determined_state_is_refused(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        bad = payload_of(p, seq=3)
        bad["determined_state"] = "closed"
        append_raw(tmp_path, bad)
        self._forge(tmp_path)

    def test_42_forged_binding_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        bad = payload_of(p, seq=3)
        bad["prepared_digest"] = "0" * 64
        append_raw(tmp_path, bad)
        assert "prepared_binding_mismatch" in str(self._forge(tmp_path))

    def test_43_forged_owned_by_other_intent_refuses(self, tmp_path):
        s, (p, q) = with_prepared(
            tmp_path, _prep(1), _prep(2),
            states=[(), ((S.PREPARED, S.ACKNOWLEDGED, X),)])
        s.close()
        append_raw(tmp_path, payload_of(p, seq=5))
        assert "owned_by_other_intent" in str(self._forge(tmp_path))

    def test_44_forged_candidate_collision_refuses(self, tmp_path):
        s, (p, q) = with_prepared(tmp_path, _prep(1), _prep(2))
        s.writer.append_submission_determination_at_next_seq(det(q))
        s.close()
        append_raw(tmp_path, payload_of(p, seq=5))
        assert "identity_ambiguous_at_venue" in str(self._forge(tmp_path))

    def test_45_forged_liquidation_created_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        liquidation(s.writer, order_id=X)
        nxt = s.writer.next_seq
        s.close()
        append_raw(tmp_path, payload_of(p, seq=nxt, sweep=True))
        assert "created_by_other_operation" in str(self._forge(tmp_path))

    def test_46_forged_snapshot_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        cancel(s.writer, C1, X)
        s.close()
        append_raw(tmp_path, payload_of(p, seq=4))
        assert "record_invalid" in str(self._forge(tmp_path))

    def test_47_unknown_extra_key_refuses(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        bad = payload_of(p, seq=3)
        bad["release"] = True
        append_raw(tmp_path, bad)
        self._forge(tmp_path)


# ===========================================================================
# 6. Hydration
# ===========================================================================

class TestHydration:

    def test_50_adopt_requires_the_determination_family(self, tmp_path):
        import os
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            with pytest.raises(MutationJournalError,
                               match="submission_determinations is required"):
                J.MutationJournalWriter._adopt(
                    path=_path(tmp_path), mode=PAPER, fingerprint=FP, fd=fd,
                    next_seq=2, submission_states={}, prepared_digests={},
                    submission_observations=R.EMPTY_SUBMISSION_OBSERVATIONS)
        finally:
            os.close(fd)

    def test_51_init_refuses_a_non_member_state_object(self, tmp_path):
        import os
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            with pytest.raises(MutationJournalError,
                               match="SubmissionDeterminationState"):
                J.MutationJournalWriter._adopt(
                    path=_path(tmp_path), mode=PAPER, fingerprint=FP, fd=fd,
                    next_seq=2, submission_states={}, prepared_digests={},
                    submission_observations=R.EMPTY_SUBMISSION_OBSERVATIONS,
                    submission_determinations=())
        finally:
            os.close(fd)

    def test_52_adopted_writer_refuses_what_replay_refuses(self, tmp_path):
        s, (p, q) = with_prepared(tmp_path, _prep(1), _prep(2))
        s.writer.append_submission_determination_at_next_seq(det(q))
        s.close()
        r = resume(tmp_path)
        try:
            refused(r.writer, tmp_path, det(p),
                    Reason.IDENTITY_AMBIGUOUS_AT_VENUE)
        finally:
            r.writer.close()


# ===========================================================================
# 7. Non-discharge: state, debt, gate, HALT and authority inputs unchanged
# ===========================================================================

def _journal(base, *, determine):
    s = _open(base)
    w = s.writer
    preps = [w.append_prepared_at_next_seq(_prep(i)) for i in range(1, 5)]
    a, b, c, d = preps
    w.append_transition_at_next_seq(
        _tr(b.client_order_id, S.PREPARED, S.AMBIGUOUS, None))
    w.append_transition_at_next_seq(
        _tr(c.client_order_id, S.PREPARED, S.UNRESOLVED, None))
    w.append_transition_at_next_seq(
        _tr(d.client_order_id, S.PREPARED, S.LOOKUP_REPORTED_ABSENT, None))
    cancel(w, C1, Z)
    liquidation(w)
    if determine:
        cands = (X, Y, W, "e5f60718-293a-4e1f-8a3b-4c5d6e7f8091")
        for p, state, cand in zip(preps, BLOCKING, cands):
            w.append_submission_determination_at_next_seq(
                det(p, state=state, cand=cand, sweep=True))
    s.close()
    return preps


class TestNonDischarge:

    def test_60_determinations_change_no_debt_gate_or_halt(self, tmp_path):
        _journal(tmp_path / "plain", determine=False)
        _journal(tmp_path / "det", determine=True)
        plain = _open(tmp_path / "plain", create=False)
        seen = _open(tmp_path / "det", create=False)
        try:
            assert len(seen.replay.submission_determinations.latest) == 4
            assert debt(seen.replay) == debt(plain.replay)
            assert seen.replay.accepted_risk_trip.status is \
                plain.replay.accepted_risk_trip.status
            v_plain = classify_replay_eligibility(plain)
            v_seen = classify_replay_eligibility(seen)
            assert v_seen.eligibility is v_plain.eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert v_seen.blocking_client_order_ids == \
                v_plain.blocking_client_order_ids
            assert v_seen.blocking_cancel_ids == v_plain.blocking_cancel_ids
        finally:
            plain.close()
            seen.close()

    def test_61_reconciliation_states_and_graph_are_unchanged(self):
        assert R.RECONCILIATION_STATES == frozenset({
            S.PREPARED, S.AMBIGUOUS, S.UNRESOLVED,
            S.LOOKUP_REPORTED_ABSENT})
        assert [s.value for s in S] == [
            "prepared", "acknowledged", "rejected", "ambiguous",
            "lookup_reported_absent", "unresolved", "closed"]

    def test_62_observer_completeness_and_observation_still_hold(
            self, tmp_path):
        from core.submission_recovery_observer import _validate_batch
        s, (p,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_determination_at_next_seq(det(p))
        s.close()
        r = resume(tmp_path)
        try:
            assert _validate_batch(r.result) == (
                (p.client_order_id, r.result.intents[p.client_order_id]),)
            # An observation of the determined intent is still accepted.
            r.writer.append_submission_observation_at_next_seq(obs(p))
        finally:
            r.writer.close()

    def test_63_halt_lock_file_still_refuses_startup(self):
        src = pathlib.Path(__file__).resolve().parent.parent.joinpath(
            "core", "orchestrator.py").read_text()
        assert 'Path("trading_halted.lock")' in src
        det_src = pathlib.Path(R.__file__).parent.joinpath(
            "submission_determination.py").read_text()
        assert "trading_halted" not in det_src

    def test_64_a_journal_with_only_determined_debt_is_not_safe(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_determination_at_next_seq(det(p))
        s.close()
        session = _open(tmp_path, create=False)
        try:
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert verdict.blocking_client_order_ids == (p.client_order_id,)
        finally:
            session.close()


def test_digest_helper_is_independent():
    p = _prep()._replace(seq=2)
    assert digest_of(p) == hashlib.sha256(
        b"regime-trader/submission-prepared-digest/v1\x00"
        + J.canonical_bytes(R.serialize_prepared(p))).hexdigest()
