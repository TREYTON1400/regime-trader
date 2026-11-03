"""
tests/test_submission_determination_order.py -- F17 S1 Stage 1.

The contract's record-order matrix (Revision 3 §4.5, rows 1-23 plus 12b and
19b) for a determination D(C, X), against real test-local journals:

  * the writer's decision for the LATER record, and the identical replay
    decision on the same bytes (a refused D is forged onto the file and
    replay must refuse it for the same reason);
  * a determination never changes owners, reservations or transition
    holders (G1), and later existing-family records are accepted by their
    UNCHANGED writers (G2, S3);
  * the exact derived suitability of D afterwards (G5).

And the differential tests S1-S3: the existing observation and transition
writers decide identically with and without determinations in the history.
"""
import pytest

import core.mutation_journal_record as R
from core.mutation_journal import MutationJournalError
from core.mutation_journal_record import (
    DeterminationStaleReason as Stale,
    DeterminationSuitability as Suit,
    SubmissionDeterminationReason as Reason,
    SubmissionObservationKind as K,
)
from core.mutation_journal_replay import JournalIntegrityError
from tests.test_submission_determination_journal import (
    C1,
    S,
    X,
    Y,
    _prep,
    _tr,
    append_raw,
    cancel,
    det,
    liquidation,
    obs,
    refused,
    resume,
    to_state,
    with_prepared,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _owner_views(w):
    o = w.submission_observations
    return (dict(o.owners), dict(o.reservations),
            {k: frozenset(v) for k, v in w._transition_holders.items()})


def accept_det(w, record):
    """Append D; assert it changed no ownership index (G1)."""
    before = _owner_views(w)
    written = w.append_submission_determination_at_next_seq(record)
    assert _owner_views(w) == before
    return written


def suitability_of(result, cid):
    """Derived suitability of the latest determination for *cid*, from a
    fresh replay -- the same inputs the pass and a future release read."""
    latest = [d for d in result.submission_determinations.latest
              if d.client_order_id == cid]
    assert latest, "no determination for %s" % cid
    intent = result.intents[cid]
    holders = {}
    for key, it in result.intents.items():
        if it.broker_order_id is not None:
            holders.setdefault(it.broker_order_id, set()).add(key)
    return R.determination_suitability(
        latest[0], current_state=intent.state,
        transition_broker_order_id=intent.broker_order_id,
        transition_holders=holders,
        observations=result.submission_observations,
        determinations=result.submission_determinations,
        cancel_targets={c: e.target_broker_order_id
                        for c, e in result.cancel_states.items()},
        liquidation_created=R.liquidation_created_order_ids(
            result.liquidation_outcome,
            result.liquidation_recovery_observations),
        liquidation_sweep=R.liquidation_sweep_present(
            result.liquidation_attempt))


def refused_both(base, s, record, reason):
    """The writer refuses D before any byte; replay refuses the same D
    forged onto the same bytes, for the same reason (parity)."""
    w = s.writer
    refused(w, base, record, reason)
    seq = w.next_seq
    s.close()
    append_raw(base, R.serialize_submission_determination(
        record._replace(seq=seq)))
    with pytest.raises(JournalIntegrityError) as info:
        resume(base)
    assert "(%s)" % reason.value in str(info.value), str(info.value)


def stale(base, cid, *reasons):
    r = resume(base)
    try:
        suit, got = suitability_of(r.result, cid)
    finally:
        r.writer.close()
    if not reasons:
        assert (suit, got) == (Suit.CURRENT, ())
    else:
        assert suit is Suit.STALE
        assert set(got) == {x.value for x in reasons}, got


def two(base, *, states=None):
    return with_prepared(base, _prep(1), _prep(2), states=states)


# ===========================================================================
# Transitions (rows 1-5)
# ===========================================================================

class TestTransitions:

    def test_row01_own_transition_without_id_or_with_x(self, tmp_path):
        s, (c,) = with_prepared(tmp_path / "a", _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        accept_det(s.writer, det(c, state=S.AMBIGUOUS))
        s.close()
        stale(tmp_path / "a", c.client_order_id)
        s, (c,) = with_prepared(tmp_path / "b", _prep(),
                                states=[((S.PREPARED, S.UNRESOLVED, X),)])
        accept_det(s.writer, det(c, state=S.UNRESOLVED))
        s.close()
        stale(tmp_path / "b", c.client_order_id)

    def test_row02_own_transition_with_another_id(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep(),
                                states=[((S.PREPARED, S.UNRESOLVED, Y),)])
        refused_both(tmp_path, s, det(c, state=S.UNRESOLVED),
                     Reason.INTENT_ID_CHANGED)

    def test_row03_other_intent_holds_x_including_legacy(self, tmp_path):
        s, (c, b) = two(tmp_path / "a",
                        states=[(), ((S.PREPARED, S.ACKNOWLEDGED, X),)])
        refused_both(tmp_path / "a", s, det(c), Reason.OWNED_BY_OTHER_INTENT)
        # Legacy transition-only duplicate: two others hold X.
        s, preps = with_prepared(
            tmp_path / "b", _prep(1), _prep(2), _prep(3),
            states=[(), ((S.PREPARED, S.ACKNOWLEDGED, X),),
                    ((S.PREPARED, S.ACKNOWLEDGED, X),)])
        refused_both(tmp_path / "b", s, det(preps[0]),
                     Reason.OWNED_BY_OTHER_INTENT)

    def test_row04_own_transition_after(self, tmp_path):
        s, (c,) = with_prepared(tmp_path / "a", _prep())
        accept_det(s.writer, det(c))
        s.writer.append_transition_at_next_seq(
            _tr(c.client_order_id, S.PREPARED, S.AMBIGUOUS, None))
        s.close()
        stale(tmp_path / "a", c.client_order_id, Stale.STATE_CHANGED)
        s, (c,) = with_prepared(tmp_path / "b", _prep())
        accept_det(s.writer, det(c))
        s.writer.append_transition_at_next_seq(
            _tr(c.client_order_id, S.PREPARED, S.ACKNOWLEDGED, Y))
        s.close()
        stale(tmp_path / "b", c.client_order_id, Stale.STATE_CHANGED,
              Stale.INTENT_ID_CHANGED)

    def test_row05_other_intent_takes_x_after(self, tmp_path):
        s, (c, b) = two(tmp_path)
        accept_det(s.writer, det(c))
        # The unchanged transition writer accepts it (G2): D reserves nothing.
        s.writer.append_transition_at_next_seq(
            _tr(b.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        s.close()
        stale(tmp_path, c.client_order_id, Stale.OWNED_BY_OTHER_INTENT)


# ===========================================================================
# Observations (rows 6-14, 12b)
# ===========================================================================

class TestObservations:

    def test_row06_own_consistent_x_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(obs(c, broker=X))
        accept_det(s.writer, det(c))
        s.close()
        stale(tmp_path, c.client_order_id)

    def test_row07_own_consistent_y_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(obs(c, broker=Y))
        refused_both(tmp_path, s, det(c), Reason.INTENT_ID_CHANGED)

    def test_row08_other_consistent_x_before(self, tmp_path):
        s, (c, b) = two(tmp_path)
        s.writer.append_submission_observation_at_next_seq(obs(b, broker=X))
        refused_both(tmp_path, s, det(c), Reason.OWNED_BY_OTHER_INTENT)

    def test_row09_own_consistent_x_after(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c))
        s.writer.append_submission_observation_at_next_seq(obs(c, broker=X))
        s.close()
        stale(tmp_path, c.client_order_id, Stale.LATER_EVIDENCE)

    def test_row10_own_consistent_y_after(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c))
        s.writer.append_submission_observation_at_next_seq(obs(c, broker=Y))
        s.close()
        stale(tmp_path, c.client_order_id, Stale.LATER_EVIDENCE,
              Stale.INTENT_ID_CHANGED)

    def test_row11_other_consistent_x_after(self, tmp_path):
        s, (c, b) = two(tmp_path)
        accept_det(s.writer, det(c))
        s.writer.append_submission_observation_at_next_seq(obs(b, broker=X))
        s.close()
        stale(tmp_path, c.client_order_id, Stale.OWNED_BY_OTHER_INTENT)

    def test_row12_other_inconsistent_x_before(self, tmp_path):
        s, (c, b) = two(tmp_path)
        s.writer.append_submission_observation_at_next_seq(
            obs(b, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        # Superseded in `latest` -- IDX-a still remembers the candidate.
        s.writer.append_submission_observation_at_next_seq(obs(b, K.ABSENT))
        refused_both(tmp_path, s, det(c), Reason.IDENTITY_AMBIGUOUS_AT_VENUE)

    def test_row12b_own_inconsistent_y_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(
            obs(c, K.INCONSISTENT_FIELDS, candidate_broker_order_id=Y))
        s.writer.append_submission_observation_at_next_seq(obs(c, K.ABSENT))
        refused_both(tmp_path, s, det(c), Reason.IDENTITY_UNSTABLE_AT_VENUE)

    def test_row13_other_inconsistent_x_after(self, tmp_path):
        s, (c, b) = two(tmp_path)
        accept_det(s.writer, det(c))
        s.writer.append_submission_observation_at_next_seq(
            obs(b, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        s.close()
        stale(tmp_path, c.client_order_id,
              Stale.IDENTITY_AMBIGUOUS_AT_VENUE)

    def test_row14_any_own_observation_after(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c))
        s.writer.append_submission_observation_at_next_seq(obs(c, K.ABSENT))
        s.close()
        stale(tmp_path, c.client_order_id, Stale.LATER_EVIDENCE)


# ===========================================================================
# Determinations (rows 15-18)
# ===========================================================================

class TestDeterminations:

    def test_row15_own_same_candidate_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        first = accept_det(s.writer, det(c))
        accept_det(s.writer, det(c))
        s.close()
        stale(tmp_path, c.client_order_id)       # the latest is current
        r = resume(tmp_path)
        try:
            suit, got = R.determination_suitability(
                first, current_state=S.PREPARED,
                transition_broker_order_id=None, transition_holders={},
                observations=r.result.submission_observations,
                determinations=r.result.submission_determinations,
                cancel_targets={}, liquidation_created=frozenset(),
                liquidation_sweep=False)
            assert (suit, got) == (Suit.STALE, ("later_evidence",))
        finally:
            r.writer.close()

    def test_row16_own_other_candidate_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c, cand=Y))
        refused_both(tmp_path, s, det(c), Reason.IDENTITY_UNSTABLE_AT_VENUE)

    def test_row17_other_intent_same_candidate_before(self, tmp_path):
        s, (c, b) = two(tmp_path)
        accept_det(s.writer, det(b))
        refused_both(tmp_path, s, det(c), Reason.IDENTITY_AMBIGUOUS_AT_VENUE)

    def test_row18_later_determination_is_decided_against_d(self, tmp_path):
        s, (c, b) = two(tmp_path / "a")
        accept_det(s.writer, det(c))
        refused_both(tmp_path / "a", s, det(b),
                     Reason.IDENTITY_AMBIGUOUS_AT_VENUE)
        s, (c, b) = two(tmp_path / "b")
        accept_det(s.writer, det(c))
        refused_both(tmp_path / "b", s, det(c, cand=Y),
                     Reason.IDENTITY_UNSTABLE_AT_VENUE)


# ===========================================================================
# Cancellations and liquidation (rows 19-23, 19b)
# ===========================================================================

class TestCrossFamily:

    def test_row19_cancel_reference_before_is_disclosed(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        cancel(s.writer, C1, X)
        written = accept_det(s.writer, det(c, refs=(C1,), unexplained=True))
        assert written.referencing_cancel_ids == (C1,)
        s.close()
        stale(tmp_path, c.client_order_id)

    def test_row19b_cancel_references_over_limit(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        ids = sorted("%08x-0000-4000-8000-%012x" % (i, i) for i in range(17))
        for cid in ids:
            cancel(s.writer, cid, X)
        refused_both(tmp_path, s, det(c, refs=tuple(ids[:16]),
                                      unexplained=True),
                     Reason.CANCEL_REFERENCES_EXCEED_LIMIT)

    def test_row20_cancel_after_is_accepted_and_disclosed(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c))
        cancel(s.writer, C1, X)                  # unchanged cancel writer
        s.close()
        stale(tmp_path, c.client_order_id, Stale.REFERENCES_CHANGED)

    def test_row21_liquidation_created_x_before(self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        liquidation(s.writer, order_id=X)
        refused_both(tmp_path, s, det(c, sweep=True),
                     Reason.CREATED_BY_OTHER_OPERATION)

    def test_row22_liquidation_created_x_after_is_never_suppressed(
            self, tmp_path):
        s, (c,) = with_prepared(tmp_path, _prep())
        accept_det(s.writer, det(c))
        liquidation(s.writer, order_id=X)        # unchanged writers accept
        s.close()
        # No integrity error: the historical determination stays valid.
        stale(tmp_path, c.client_order_id,
              Stale.CREATED_BY_OTHER_OPERATION, Stale.REFERENCES_CHANGED)

    def test_row23_sweep_before_and_after(self, tmp_path):
        s, (c,) = with_prepared(tmp_path / "a", _prep())
        liquidation(s.writer)
        accept_det(s.writer, det(c, sweep=True))
        s.close()
        stale(tmp_path / "a", c.client_order_id)
        s, (c,) = with_prepared(tmp_path / "b", _prep())
        accept_det(s.writer, det(c))
        liquidation(s.writer)
        s.close()
        stale(tmp_path / "b", c.client_order_id, Stale.REFERENCES_CHANGED)


# ===========================================================================
# Differential S1-S3: existing writers decide identically with/without D
# ===========================================================================

def _later_append(w, kind, c, b):
    """One later existing-family append; returns 'accepted' or the error
    class name. Identical calls are made on both journals."""
    try:
        if kind == "transition_b_x":
            w.append_transition_at_next_seq(
                _tr(b.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        elif kind == "transition_c_y":
            w.append_transition_at_next_seq(
                _tr(c.client_order_id, S.PREPARED, S.ACKNOWLEDGED, Y))
        elif kind == "obs_c_x":
            w.append_submission_observation_at_next_seq(obs(c, broker=X))
        elif kind == "obs_c_y":
            w.append_submission_observation_at_next_seq(obs(c, broker=Y))
        elif kind == "obs_b_x":
            w.append_submission_observation_at_next_seq(obs(b, broker=X))
        elif kind == "inconsistent_b_x":
            w.append_submission_observation_at_next_seq(
                obs(b, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        elif kind == "obs_b_x_then_transition_c_x":
            w.append_submission_observation_at_next_seq(obs(b, broker=X))
            w.append_transition_at_next_seq(
                _tr(c.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        elif kind == "cancel_x":
            cancel(w, C1, X)
        else:
            raise AssertionError(kind)
        return "accepted"
    except MutationJournalError as exc:
        return type(exc).__name__


LATER = ["transition_b_x", "transition_c_y", "obs_c_x", "obs_c_y",
         "obs_b_x", "inconsistent_b_x", "obs_b_x_then_transition_c_x",
         "cancel_x"]


class TestDifferential:

    @pytest.mark.parametrize("kind", LATER)
    def test_s1_s2_s3_existing_writers_decide_identically(self, tmp_path,
                                                          kind):
        outcomes, views = {}, {}
        for label, with_det in (("plain", False), ("det", True)):
            base = tmp_path / label
            s, (c, b) = two(base)
            if with_det:
                accept_det(s.writer, det(c))
            outcomes[label] = _later_append(s.writer, kind, c, b)
            views[label] = _owner_views(s.writer)
            s.close()
            r = resume(base)                      # replay agrees (S1)
            r.writer.close()
        assert outcomes["det"] == outcomes["plain"]          # S1
        assert views["det"] == views["plain"]                # S2
        if kind != "obs_b_x_then_transition_c_x":
            assert outcomes["det"] == "accepted"             # S3
        else:
            # The existing rule refuses C's transition to X because B's
            # OBSERVATION reserved X -- with or without D.
            assert outcomes["det"] == "MutationJournalError"
