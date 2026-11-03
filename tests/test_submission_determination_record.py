"""
tests/test_submission_determination_record.py -- F17 S1 Stage 1.

The `submission_determination` record layer (contract Revision 3, sha256
67202a08...): the exact 23-key schema, field domains one step either side,
the S1 constants, the domain-derived frame bound, the pure checks P2-P10
(P8b included) in their contract order, the check-only apply rule with
exact-repeat idempotence, derived suitability, the IDX-a observation
candidate history, and source pins proving the existing ownership helpers
are unchanged. Pure: no journal, no broker, no network.
"""
import ast
import datetime as dt
import hashlib
import json
import pathlib

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
from core.mutation_journal_record import (
    DeterminationStaleReason as Stale,
    DeterminationSuitability as Suit,
    JournalRecordError,
    SubmissionDeterminationReason as Reason,
    SubmissionObservationKind as K,
    SubmissionOrderStatus as St,
)
from tests.test_submission_determination_journal import (
    C1,
    C2,
    FP,
    PAPER,
    S,
    T0,
    T1,
    W,
    X,
    Y,
    Z,
    det,
    digest_of,
    placed,
)
from tests.test_submission_observation_journal import (
    obs,
    standalone,
)

REPO = pathlib.Path(__file__).resolve().parent.parent
INT64_MAX = 2 ** 63 - 1


def _check(record, prep, **over):
    """Run the pure P2-P10 rule with an empty, consistent context."""
    ctx = dict(
        record=record, journal_fingerprint=FP, journal_mode=PAPER,
        prepared=prep, prepared_digest=digest_of(prep),
        current_state=record.determined_state,
        transition_broker_order_id=None, transition_holders={},
        observations=R.EMPTY_SUBMISSION_OBSERVATIONS,
        determinations=R.EMPTY_SUBMISSION_DETERMINATIONS,
        cancel_targets={}, liquidation_created=frozenset(),
        liquidation_sweep=False)
    ctx.update(over)
    return R.submission_determination_error(**ctx)


def _obs_state(*records):
    state = R.EMPTY_SUBMISSION_OBSERVATIONS
    for rec in records:
        state = R.apply_submission_observation(state, rec)
    return state


def _det_state(*records):
    state = R.EMPTY_SUBMISSION_DETERMINATIONS
    for rec in records:
        state = R.apply_submission_determination(state, rec)
    return state


# ===========================================================================
# 1. Schema, constants and pins
# ===========================================================================

class TestSchemaAndConstants:

    def test_01_exact_keys_and_round_trip(self):
        p = standalone()
        rec = placed(p, seq=3)
        payload = R.serialize_submission_determination(rec)
        assert set(payload) == R.SUBMISSION_DETERMINATION_KEYS
        assert len(payload) == 23
        assert payload["record_type"] == "submission_determination"
        assert "broker_order_id" not in payload
        assert R.deserialize_submission_determination(
            json.loads(json.dumps(payload))) == rec

    def test_02_no_release_or_ownership_field_exists(self):
        for word in ("release", "clear", "discharge", "authority",
                     "authoriz", "broker_order_id\"", "admission"):
            assert not any(word in k for k in R.SUBMISSION_DETERMINATION_KEYS
                           if k != "candidate_broker_order_id"), word
        assert "broker_order_id" not in R.SUBMISSION_DETERMINATION_KEYS

    def test_03_constants(self):
        assert R.MAX_S1_REFERENCING_CANCEL_IDS == 16
        assert R.MAX_SUBMISSION_DETERMINATION_FRAME_BYTES == 1587
        assert R.S1_ORDER_CLASSES == frozenset({"simple"})
        assert R.S1_DETERMINATION_POLICY_ID == "S1-v1"
        assert R.S1_INSUFFICIENT_REASONS == frozenset({
            Reason.IDENTITY_AMBIGUOUS_AT_VENUE,
            Reason.IDENTITY_UNSTABLE_AT_VENUE,
            Reason.CANCEL_REFERENCES_EXCEED_LIMIT})

    def test_04_dead_statuses_are_the_executors(self):
        from core.order_executor import _TERMINAL_DEAD_STATUSES
        assert {s.value for s in R.S1_DEAD_STATUSES} == set(
            _TERMINAL_DEAD_STATUSES)

    def test_05_reason_vocabulary_is_closed_and_exact(self):
        assert [r.value for r in Reason] == [
            "lookup_absent", "lookup_inconclusive",
            "lookup_permanent_failure", "identity_unattributed",
            "field_mismatch", "notional_intent", "status_not_dead",
            "fill_not_reported", "fill_not_zero", "order_class_not_simple",
            "replacement_present", "legs_present", "state_not_eligible",
            "prepared_binding_mismatch", "journal_context_mismatch",
            "record_invalid", "intent_id_changed", "owned_by_other_intent",
            "created_by_other_operation", "identity_ambiguous_at_venue",
            "identity_unstable_at_venue", "cancel_references_exceed_limit",
            "evidence_unrepresentable"]

    def test_06_existing_helpers_are_source_identical_to_parent(self):
        src = (REPO / "core" / "mutation_journal_record.py").read_text()
        tree = ast.parse(src)
        pins = {
            "broker_ownership_error":
                "1d2a169b6ecece1d285b99d8ad75e8ec0357fdf42241b887d1e4ca65b3f19469",
            "submission_observation_error":
                "fdc6e2948619d5aef77fe415c90008293c391287f6ceda3645403e15134755fa",
        }
        seen = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in pins:
                seen[node.name] = hashlib.sha256(
                    ast.get_source_segment(src, node).encode()).hexdigest()
        assert seen == pins

    def test_07_record_module_imports_are_unchanged(self):
        tree = ast.parse((REPO / "core" /
                          "mutation_journal_record.py").read_text())
        mods = sorted({(n.module if isinstance(n, ast.ImportFrom) else
                        a.name).split(".")[0]
                       for n in ast.walk(tree)
                       if isinstance(n, (ast.Import, ast.ImportFrom))
                       for a in n.names})
        assert mods == ["__future__", "core", "datetime", "enum", "math",
                        "types", "typing", "uuid"]


# ===========================================================================
# 2. Field domains, one step either side (P1)
# ===========================================================================

BAD = [
    ("filled_quantity", 1.0), ("filled_quantity", -0.0),
    ("filled_quantity", 0), ("filled_quantity", float("nan")),
    ("filled_qty_reported", False), ("filled_qty_reported", 1),
    ("fields_consistent", False), ("order_class", ""),
    ("order_class", "bracket"), ("order_class", "Simple"),
    ("replaces_present", True), ("replaced_by_present", True),
    ("legs_present", True), ("legs_present", 0),
    ("order_status", St.FILLED), ("order_status", St.NEW),
    ("order_status", St.REPLACED), ("order_status", St.UNRECOGNIZED),
    ("determined_state", S.ACKNOWLEDGED), ("determined_state", S.CLOSED),
    ("mode", R.JournalMode.LIVE), ("policy_id", "S1-v2"),
    ("candidate_broker_order_id", X.upper()),
    ("candidate_broker_order_id", "not-a-uuid"),
    ("account_fingerprint", "F" * 32), ("client_order_id", "A" * 3),
    ("client_order_id", "a" * 129), ("prepared_digest", "0" * 63),
    ("prepared_seq", 1), ("prepared_seq", True),
    ("referencing_cancel_ids", [C1]),
    ("referencing_cancel_ids", (C2, C1)),
    ("referencing_cancel_ids", (C1, C1)),
    ("referencing_cancel_ids", ("x",)),
    ("cancel_reference_unexplained", True),
    ("liquidation_sweep_present", None),
    ("observed_at", dt.datetime(2026, 10, 22, 14, 30)),
    ("journal_schema", 2),
]


class TestDomains:

    @pytest.mark.parametrize("field,value", BAD,
                             ids=["%s=%r" % fv for fv in BAD])
    def test_10_out_of_domain_is_refused(self, field, value):
        rec = placed(standalone(), seq=3)._replace(**{field: value})
        with pytest.raises(JournalRecordError):
            R.serialize_submission_determination(rec)

    def test_11_each_dead_status_and_state_is_accepted(self):
        p = standalone()
        for status in R.S1_DEAD_STATUSES:
            for state in R.RECONCILIATION_STATES:
                R.serialize_submission_determination(
                    placed(p, seq=3, status=status, state=state))

    def test_12_seq_must_follow_prepared(self):
        p = standalone(seq=5)
        with pytest.raises(JournalRecordError, match="must follow"):
            R.serialize_submission_determination(placed(p, seq=5))
        R.serialize_submission_determination(placed(p, seq=6))

    def test_13_reference_limit_one_step_either_side(self):
        ids = sorted("%08x-0000-4000-8000-%012x" % (i, i) for i in range(17))
        p = standalone()
        R.serialize_submission_determination(placed(
            p, seq=3, refs=tuple(ids[:16]), unexplained=True))
        with pytest.raises(JournalRecordError, match="never truncated"):
            R.serialize_submission_determination(placed(
                p, seq=3, refs=tuple(ids), unexplained=True))

    def test_14_deserialize_refuses_non_canonical_text(self):
        payload = R.serialize_submission_determination(
            placed(standalone(), seq=3))
        bad = dict(payload, observed_at="2026-10-22T14:30:07.123456Z")
        with pytest.raises(JournalRecordError):
            R.deserialize_submission_determination(bad)
        bad = dict(payload, referencing_cancel_ids=(C1,))
        with pytest.raises(JournalRecordError):
            R.deserialize_submission_determination(bad)
        bad = dict(payload, filled_quantity=0)
        with pytest.raises(JournalRecordError):
            R.deserialize_submission_determination(bad)


# ===========================================================================
# 3. Frame bound (contract §5)
# ===========================================================================

def _derived_bound(n):
    """Re-derived from the declared domains, as §5.2 does."""
    def enc(v):
        return len(json.dumps(v, separators=(",", ":")))
    uuid_len = 36 + 2
    widest = {
        "journal_schema": enc(R.JOURNAL_SCHEMA),
        "record_type": enc("submission_determination"),
        "client_order_id": R._SUBMISSION_CLIENT_ORDER_ID_DOMAIN[3] + 2,
        "prepared_seq": enc(R.MAX_SUBMISSION_OBSERVATION_SEQ),
        "prepared_digest": R._SUBMISSION_DIGEST_DOMAIN[3] + 2,
        "determined_state": max(enc(s.value)
                                for s in R.RECONCILIATION_STATES),
        "account_fingerprint": R._FINGERPRINT_HEX_LENGTH + 2,
        "mode": enc(PAPER.value),
        "candidate_broker_order_id": uuid_len,
        "order_status": max(enc(s.value) for s in R.S1_DEAD_STATUSES),
        "filled_quantity": enc(0.0),
        "filled_qty_reported": enc(True),
        "fields_consistent": enc(True),
        "order_class": max(enc(c) for c in R.S1_ORDER_CLASSES),
        "replaces_present": enc(False),
        "replaced_by_present": enc(False),
        "legs_present": enc(False),
        "referencing_cancel_ids": 2 + n * uuid_len + max(n - 1, 0),
        "cancel_reference_unexplained": enc(False),
        "liquidation_sweep_present": enc(False),
        "policy_id": enc(R.S1_DETERMINATION_POLICY_ID),
        "observed_at": R.MAX_SUBMISSION_OBSERVED_AT_TEXT + 2,
        "seq": enc(R.MAX_SUBMISSION_OBSERVATION_SEQ),
    }
    assert set(widest) == R.SUBMISSION_DETERMINATION_KEYS
    payload = 2 + (len(widest) - 1) + sum(
        enc(k) + 1 + v for k, v in widest.items())
    envelope = len(J.canonical_bytes(
        {"checksum": "0" * J.CHECKSUM_HEX_LENGTH, "payload": {}})) - 2
    return payload + envelope + 1


def _maximal(n):
    ids = tuple(sorted("%08x-ffff-4fff-bfff-%012x" % (i, i)
                       for i in range(n)))
    p = R.PreparedRecord(**{**standalone()._asdict(),
                            "seq": R.MAX_SUBMISSION_OBSERVATION_SEQ - 1})
    rec = det(p, state=S.LOOKUP_REPORTED_ABSENT, status=St.CANCELLED,
              cand="ffffffff-ffff-4fff-bfff-ffffffffffff", refs=ids,
              # `false` is the WIDER boolean encoding, so the maximal
              # instance carries it (shape-valid with references).
              unexplained=False,
              at=dt.datetime(9999, 12, 31, 23, 59, 59, 999999,
                             tzinfo=dt.timezone.utc),
              client_order_id="z" * 128)
    return rec._replace(seq=R.MAX_SUBMISSION_OBSERVATION_SEQ)


class TestFrameBound:

    def test_20_declared_bound_equals_the_derivation(self):
        assert _derived_bound(16) == \
            R.MAX_SUBMISSION_DETERMINATION_FRAME_BYTES == 1587
        assert _derived_bound(0) == 964
        assert _derived_bound(80) == 4083 <= J.MAX_RECORD_BYTES
        assert _derived_bound(81) > J.MAX_RECORD_BYTES

    @pytest.mark.parametrize("n", [0, 1, 8, 16])
    def test_21_maximal_records_frame_exactly_to_the_derivation(self, n):
        line = J.frame_record(R.serialize_submission_determination(
            _maximal(n)))
        assert len(line) == _derived_bound(n)
        assert len(line) <= R.MAX_SUBMISSION_DETERMINATION_FRAME_BYTES

    def test_22_no_permitted_text_needs_escaping(self):
        for text in ("z" * 128, "f" * 64, X, "S1-v1", "simple",
                     "lookup_reported_absent", "cancelled",
                     "9999-12-31T23:59:59.999999+00:00"):
            assert len(json.dumps(text)) == len(text) + 2


# ===========================================================================
# 4. The pure checks P2-P10, in contract order
# ===========================================================================

class TestPureChecks:

    def test_30_clean_context_passes(self):
        p = standalone()
        assert _check(placed(p, seq=3), p) is None

    def test_31_p2_context(self):
        p = standalone()
        assert _check(placed(p, seq=3), p, journal_fingerprint="0" * 32)[0] \
            is Reason.JOURNAL_CONTEXT_MISMATCH
        assert _check(placed(p, seq=3), p,
                      journal_mode=R.JournalMode.LIVE)[0] \
            is Reason.JOURNAL_CONTEXT_MISMATCH

    def test_32_p3_binding_state_notional_and_time(self):
        p = standalone()
        rec = placed(p, seq=3)
        assert _check(rec, p, prepared=None)[0] is \
            Reason.PREPARED_BINDING_MISMATCH
        assert _check(rec, p, prepared_digest="0" * 64)[0] is \
            Reason.PREPARED_BINDING_MISMATCH
        assert _check(rec, p, current_state=S.AMBIGUOUS)[0] is \
            Reason.STATE_NOT_ELIGIBLE
        assert _check(rec, p, current_state=S.ACKNOWLEDGED)[0] is \
            Reason.STATE_NOT_ELIGIBLE
        notional = standalone(qty=None, notional=5.0)
        assert _check(placed(notional, seq=3), notional)[0] is \
            Reason.NOTIONAL_INTENT
        early = placed(p, seq=3, at=T0 - dt.timedelta(microseconds=1))
        assert _check(early, p)[0] is Reason.RECORD_INVALID

    def test_33_p4_existing_ownership_rule(self):
        p = standalone()
        rec = placed(p, seq=3)
        cid = p.client_order_id
        assert _check(rec, p, transition_broker_order_id=Y)[0] is \
            Reason.INTENT_ID_CHANGED
        assert _check(rec, p, transition_broker_order_id=X) is None
        assert _check(rec, p, transition_holders={X: {"other"}})[0] is \
            Reason.OWNED_BY_OTHER_INTENT
        assert _check(rec, p, transition_holders={X: {"a", "b"}})[0] is \
            Reason.OWNED_BY_OTHER_INTENT
        q = standalone(2, seq=4)
        owned = _obs_state(obs(q, K.WORKING, broker=X)._replace(seq=5))
        assert _check(rec, p, observations=owned)[0] is \
            Reason.OWNED_BY_OTHER_INTENT
        mine_y = _obs_state(obs(p, K.WORKING, broker=Y)._replace(seq=5))
        assert _check(rec, p, observations=mine_y)[0] is \
            Reason.INTENT_ID_CHANGED
        mine_x = _obs_state(obs(p, K.WORKING, broker=X)._replace(seq=5))
        assert _check(rec, p, observations=mine_x) is None
        assert cid

    def test_34_p5_liquidation_created(self):
        p = standalone()
        assert _check(placed(p, seq=3), p,
                      liquidation_created=frozenset({X}))[0] is \
            Reason.CREATED_BY_OTHER_OPERATION

    def test_35_p6_p7_determination_history(self):
        p, q = standalone(1), standalone(2, seq=3)
        other = _det_state(placed(q, seq=4, cand=X))
        assert _check(placed(p, seq=5), p, determinations=other)[0] is \
            Reason.IDENTITY_AMBIGUOUS_AT_VENUE
        mine = _det_state(placed(p, seq=4, cand=Y))
        assert _check(placed(p, seq=5), p, determinations=mine)[0] is \
            Reason.IDENTITY_UNSTABLE_AT_VENUE
        same = _det_state(placed(p, seq=4))
        assert _check(placed(p, seq=5), p, determinations=same) is None

    def test_36_p8_p8b_observation_candidate_history(self):
        p, q = standalone(1), standalone(2, seq=3)
        other = _obs_state(obs(q, K.INCONSISTENT_FIELDS,
                               candidate_broker_order_id=X)._replace(seq=4))
        assert _check(placed(p, seq=5), p, observations=other)[0] is \
            Reason.IDENTITY_AMBIGUOUS_AT_VENUE
        mine_y = _obs_state(obs(p, K.INCONSISTENT_FIELDS,
                                candidate_broker_order_id=Y)._replace(seq=4))
        assert _check(placed(p, seq=5), p, observations=mine_y)[0] is \
            Reason.IDENTITY_UNSTABLE_AT_VENUE
        mine_x = _obs_state(obs(p, K.INCONSISTENT_FIELDS,
                                candidate_broker_order_id=X)._replace(seq=4))
        assert _check(placed(p, seq=5), p, observations=mine_x) is None
        # P8b holds even when a LATER consistent read superseded the
        # inconsistent one in `latest`: the history is grow-only.
        superseded = R.apply_submission_observation(
            mine_y, obs(p, K.WORKING, broker=X)._replace(seq=5))
        assert superseded.latest[0].kind is K.WORKING
        # (that consistent read reserved X for p, so P4 passes; P8b fires)
        assert _check(placed(p, seq=6), p, observations=superseded)[0] is \
            Reason.IDENTITY_UNSTABLE_AT_VENUE

    def test_37_p9_references_and_limit(self):
        p = standalone()
        targets = {C1: X, C2: Y}
        assert _check(placed(p, seq=3), p, cancel_targets=targets)[0] is \
            Reason.RECORD_INVALID
        assert _check(placed(p, seq=3, refs=(C1,), unexplained=True), p,
                      cancel_targets=targets) is None
        assert _check(placed(p, seq=3, refs=(C1,), unexplained=False), p,
                      cancel_targets=targets)[0] is Reason.RECORD_INVALID
        # Explained: a submission transition anywhere holds X.
        assert _check(placed(p, seq=3, refs=(C1,), unexplained=False), p,
                      cancel_targets=targets,
                      transition_broker_order_id=X,
                      transition_holders={X: {p.client_order_id}}) is None
        many = {"%08x-0000-4000-8000-%012x" % (i, i): X for i in range(17)}
        assert _check(placed(p, seq=3), p, cancel_targets=many)[0] is \
            Reason.CANCEL_REFERENCES_EXCEED_LIMIT

    def test_38_p10_sweep(self):
        p = standalone()
        assert _check(placed(p, seq=3), p, liquidation_sweep=True)[0] is \
            Reason.RECORD_INVALID
        assert _check(placed(p, seq=3, sweep=True), p,
                      liquidation_sweep=True) is None

    def test_39_order_of_checks_first_failure_decides(self):
        p, q = standalone(1), standalone(2, seq=3)
        rec = placed(p, seq=5)
        both = dict(liquidation_created=frozenset({X}),
                    determinations=_det_state(placed(q, seq=4, cand=X)))
        assert _check(rec, p, **both)[0] is Reason.CREATED_BY_OTHER_OPERATION
        assert _check(rec, p, transition_broker_order_id=Y, **both)[0] is \
            Reason.INTENT_ID_CHANGED


# ===========================================================================
# 5. Apply (check-only, idempotent) and IDX-a
# ===========================================================================

class TestApply:

    def test_40_exact_repeat_changes_only_latest(self):
        p = standalone()
        one = _det_state(placed(p, seq=3))
        two = R.apply_submission_determination(one, placed(p, seq=4))
        assert dict(two.candidates) == dict(one.candidates)
        assert dict(two.by_intent) == dict(one.by_intent)
        assert two.latest[0].seq == 4

    def test_41_skipped_checks_are_a_defect(self):
        p, q = standalone(1), standalone(2, seq=3)
        state = _det_state(placed(q, seq=4, cand=X))
        with pytest.raises(JournalRecordError, match="not applied first"):
            R.apply_submission_determination(state, placed(p, seq=5))
        mine = _det_state(placed(p, seq=4, cand=Y))
        with pytest.raises(JournalRecordError):
            R.apply_submission_determination(mine, placed(p, seq=5))

    def test_42_idx_a_retains_superseded_candidates(self):
        p, q = standalone(1), standalone(2, seq=3)
        state = _obs_state(
            obs(p, K.INCONSISTENT_FIELDS,
                candidate_broker_order_id=Y)._replace(seq=4),
            obs(p, K.ABSENT)._replace(seq=5),
            obs(q, K.INCONSISTENT_FIELDS,
                candidate_broker_order_id=Y)._replace(seq=6),
            obs(q, K.INCONSISTENT_FIELDS,
                candidate_broker_order_id=Y)._replace(seq=7))
        assert dict(state.candidates) == {
            Y: frozenset({p.client_order_id, q.client_order_id})}
        assert dict(state.owners) == {} and dict(state.reservations) == {}
        latest = {o.client_order_id: o.kind for o in state.latest}
        assert latest == {p.client_order_id: K.ABSENT,
                          q.client_order_id: K.INCONSISTENT_FIELDS}

    def test_43_found_kinds_do_not_enter_candidate_history(self):
        p = standalone()
        state = _obs_state(obs(p, K.WORKING, broker=X)._replace(seq=3))
        assert dict(state.candidates) == {}
        assert dict(state.owners) == {X: p.client_order_id}


# ===========================================================================
# 6. Derived suitability
# ===========================================================================

def _suit(rec, **over):
    ctx = dict(current_state=rec.determined_state,
               transition_broker_order_id=None, transition_holders={},
               observations=R.EMPTY_SUBMISSION_OBSERVATIONS,
               determinations=_det_state(rec), cancel_targets={},
               liquidation_created=frozenset(), liquidation_sweep=False)
    ctx.update(over)
    return R.determination_suitability(rec, **ctx)


class TestSuitability:

    def test_50_current(self):
        assert _suit(placed(standalone(), seq=3)) == (Suit.CURRENT, ())

    @pytest.mark.parametrize("over,reason", [
        ({"current_state": S.AMBIGUOUS}, Stale.STATE_CHANGED),
        ({"transition_broker_order_id": Y}, Stale.INTENT_ID_CHANGED),
        ({"transition_holders": {X: {"b"}}}, Stale.OWNED_BY_OTHER_INTENT),
        ({"liquidation_created": frozenset({X})},
         Stale.CREATED_BY_OTHER_OPERATION),
        ({"cancel_targets": {C1: X}}, Stale.REFERENCES_CHANGED),
        ({"liquidation_sweep": True}, Stale.REFERENCES_CHANGED),
    ])
    def test_51_each_stale_reason(self, over, reason):
        suit, reasons = _suit(placed(standalone(), seq=3), **over)
        assert suit is Suit.STALE and reason.value in reasons

    def test_52_later_evidence_and_venue_identity(self):
        p, q = standalone(1), standalone(2, seq=3)
        rec = placed(p, seq=4)
        later = _obs_state(obs(p, K.ABSENT)._replace(seq=5))
        assert Stale.LATER_EVIDENCE.value in _suit(
            rec, observations=later)[1]
        amb = _obs_state(obs(q, K.INCONSISTENT_FIELDS,
                             candidate_broker_order_id=X)._replace(seq=5))
        assert Stale.IDENTITY_AMBIGUOUS_AT_VENUE.value in _suit(
            rec, observations=amb)[1]
        unstable = _obs_state(obs(p, K.INCONSISTENT_FIELDS,
                                  candidate_broker_order_id=Y)._replace(
                                      seq=5))
        assert Stale.IDENTITY_UNSTABLE_AT_VENUE.value in _suit(
            rec, observations=unstable)[1]
        newer = R.apply_submission_determination(_det_state(rec),
                                                 placed(p, seq=6))
        assert Stale.LATER_EVIDENCE.value in _suit(
            rec, determinations=newer)[1]
        assert _suit(newer.latest[0], determinations=newer) == (
            Suit.CURRENT, ())

    def test_53_stale_reasons_are_sorted_values(self):
        _, reasons = _suit(placed(standalone(), seq=3),
                           current_state=S.UNRESOLVED,
                           liquidation_created=frozenset({X}))
        assert list(reasons) == sorted(reasons)
        assert all(isinstance(r, str) for r in reasons)


def test_shared_reference_helper():
    assert R.referencing_cancel_ids({C2: X, C1: X, "z": Y}, X) == (C1, C2)
    assert R.liquidation_sweep_present(None) is False
    assert R.liquidation_created_order_ids(None, ()) == frozenset()
    assert Z and W and T1 and K
