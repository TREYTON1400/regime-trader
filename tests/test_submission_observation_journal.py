"""
tests/test_submission_observation_journal.py -- F17 Slice D.

The durable SUBMISSION RECOVERY OBSERVATION record, its one atomic writer
append and its replay, against real temporary journals, fake data and no
network. Approved contract: final design `20_DESIGN_SIZE_FINAL.md` (sha256
e93cdfdb...), which incorporates `10_DESIGN_REVISED.md` (sha256 43c6aff1...).

  * the record: exact keys, exact types, closed vocabularies pinned to the
    observer and the client, the kind/field matrix, field bounds one step
    either side, booleans, huge integers, non-ASCII and escapes, canonical
    timestamps, the domain-derived frame bound and the shared frame check;
  * binding: PREPARED sequence AND content digest, writer == replay, and a
    transplant between two journals refused;
  * ownership: the permanent index survives ID-less observations, reopen
    and adoption; every conflict involving an observation is refused in both
    record orders by writer AND replay; legacy transition-only duplicates
    keep working; an inconsistent candidate is checked, never reserved;
  * durability: refusal writes nothing, consumes no sequence and publishes
    nothing; write, barrier and post-durability faults poison; torn tails
    refuse; partial multi-intent progress leaves every intent blocking;
  * invariance: no valid observation changes any intent, debt tuple, HALT,
    liquidation attempt or gate verdict; an older dispatch refuses the type.

NOTHING HERE READS A BROKER, and nothing here is wired to production.
"""
import datetime as dt
import hashlib
import json
import math
import pathlib
import socket
import struct
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal import (
    JournalMode,
    JournalPoisonedError,
    MutationJournalError,
    WriterState,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    SEQ_UNASSIGNED,
    JournalOrderType,
    JournalRecordError,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    SubmissionLookupEvidence as Ev,
    SubmissionObservationKind as K,
    SubmissionOrderStatus as St,
    SubmissionRecoveryObservationRecord as Rec,
    TransitionRecord,
    new_prepared_record,
)
from core.mutation_journal_replay import (
    JournalIntegrityError,
    JournalTailDamageError,
)
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (
    ReplayEligibility,
    classify_replay_eligibility,
)
from core.order_intent import IntentKind, new_intent

ACCOUNT = "acct-submission-observation-0001"
TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
OTHER_TRADE = "0c1d2e3f-4a5b-4c6d-8e7f-901a2b3c4d5e"
T0 = dt.datetime(2026, 10, 22, 14, 30, tzinfo=dt.timezone.utc)
T1 = T0 + dt.timedelta(seconds=7, microseconds=123456)
X = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
Y = "b2c3d4e5-6f70-4b8c-9d0e-1f2a3b4c5d6e"
Z = "c3d4e5f6-7081-4c9d-8e1f-2a3b4c5d6e7f"
S = JournalState
PAPER = JournalMode.PAPER
FP = J.account_fingerprint(PAPER, ACCOUNT)
BLOCKING = (S.PREPARED, S.AMBIGUOUS, S.UNRESOLVED, S.LOOKUP_REPORTED_ABSENT)
INT64_MAX, INT64_MIN = 2 ** 63 - 1, -(2 ** 63)
ROW = "submission_recovery_observation"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(socket, "create_connection", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _path(base):
    return str(pathlib.Path(base) / "mj" / "paper" / "journal.jsonl")


def _open(base, *, create=True):
    pathlib.Path(base).mkdir(mode=0o700, parents=True, exist_ok=True)
    return open_journal_session(mode=PAPER, account_id=ACCOUNT,
                                base=str(base), path=_path(base),
                                allow_create=create)


def _sha(base):
    return hashlib.sha256(pathlib.Path(_path(base)).read_bytes()).hexdigest()


def _rows(base, record_type=ROW):
    return pathlib.Path(_path(base)).read_text().count(
        '"record_type":"%s"' % record_type)


def _prep(ordinal=1, *, qty=1.0, notional=None, trade=TRADE,
          order_type=JournalOrderType.LIMIT):
    return new_prepared_record(
        new_intent(trade, IntentKind.ENTRY, ordinal), symbol="SPY",
        side=JournalSide.BUY, order_type=order_type,
        time_in_force=JournalTimeInForce.DAY, created_at=T0,
        seq=SEQ_UNASSIGNED, qty=qty, notional=notional,
        limit_price=100.0 if order_type is JournalOrderType.LIMIT else None)


def _tr(cid, prev, state, broker=None):
    """Built WITHOUT `new_transition_record`, so the writer is what checks."""
    return TransitionRecord(
        journal_schema=JOURNAL_SCHEMA, client_order_id=cid,
        seq=SEQ_UNASSIGNED, prev_state=prev, state=state, transition_at=T0,
        broker_order_id=broker, last_observation=None)


def digest_of(prepared):
    """Independent derivation: the payload the writer frames, digested."""
    return J.submission_prepared_digest(R.serialize_prepared(prepared))


#: Per-kind defaults: (order_status, filled_quantity rule, mismatched,
#: evidence). "qty" means "the PREPARED quantity".
KIND_DEFAULTS = {
    K.TERMINAL_FILLED: (St.FILLED, "qty", (), Ev()),
    K.TERMINAL_DEAD: (St.CANCELED, 0.0, (), Ev()),
    K.WORKING: (St.NEW, 0.0, (), Ev()),
    K.UNKNOWN_STATUS: (St.UNRECOGNIZED, 0.0, (), Ev()),
    K.INCONSISTENT_FIELDS: (None, None, ("qty",), Ev()),
    K.ABSENT: (None, None, (), Ev(404, 40410000, "APIError")),
    K.LOOKUP_INCONCLUSIVE: (None, None, (), Ev(503, None, "HTTPError")),
    K.LOOKUP_PERMANENT_FAILURE: (None, None, (),
                                 Ev(403, 40310000, "APIError")),
}
FOUND_KINDS = (K.TERMINAL_FILLED, K.TERMINAL_DEAD, K.WORKING,
               K.UNKNOWN_STATUS)
IDLESS_KINDS = (K.INCONSISTENT_FIELDS, K.ABSENT, K.LOOKUP_INCONCLUSIVE,
                K.LOOKUP_PERMANENT_FAILURE)


def obs(prepared, kind=K.WORKING, *, state=S.PREPARED, broker=X, **over):
    status, fq, mismatched, evidence = KIND_DEFAULTS[kind]
    if fq == "qty":
        fq = prepared.qty
    fields = dict(
        journal_schema=JOURNAL_SCHEMA,
        client_order_id=prepared.client_order_id,
        prepared_seq=prepared.seq, prepared_digest=digest_of(prepared),
        observed_state=state, account_fingerprint=FP, mode=PAPER, kind=kind,
        broker_order_id=broker if kind in FOUND_KINDS else None,
        candidate_broker_order_id=None, order_status=status,
        filled_quantity=fq, mismatched_fields=mismatched, evidence=evidence,
        observed_at=T1, seq=SEQ_UNASSIGNED)
    fields.update(over)
    return Rec(**fields)


def placed(prepared, kind=K.WORKING, *, seq=50, **kw):
    """A record carrying a concrete seq, for record-layer-only tests."""
    return obs(prepared, kind, **kw)._replace(seq=seq)


def standalone(ordinal=1, seq=2, **kw):
    """A PREPARED as the writer would hold it, without a journal."""
    return _prep(ordinal, **kw)._replace(seq=seq)


def _snapshot(w):
    return (w.next_seq, w.submission_observations,
            dict(w._submission_states), dict(w._submission_bindings),
            {k: frozenset(v) for k, v in w._transition_holders.items()})


def refused(w, base, record, match):
    """
    A23: refuse with nothing written, no seq consumed, nothing published,
    writer still READY.
    """
    before_bytes, before = _sha(base), _snapshot(w)
    with pytest.raises(MutationJournalError, match=match) as info:
        w.append_submission_observation_at_next_seq(record)
    assert not isinstance(info.value, JournalPoisonedError)
    assert _sha(base) == before_bytes
    assert _snapshot(w) == before
    assert w.submission_observations is before[1]
    assert w.state is WriterState.READY
    return info.value


def _line(payload):
    return J.canonical_bytes({"checksum": J.payload_checksum(payload),
                              "payload": payload}) + b"\n"


def append_raw(base, *payloads):
    """Crafted lines, bypassing the writer (and its frame check)."""
    with open(_path(base), "ab") as f:
        for payload in payloads:
            f.write(_line(payload))


def resume(base):
    return RP.resume_journal(mode=PAPER, account_id=ACCOUNT, base=str(base),
                             path=_path(base))


def with_prepared(base, *preps, states=None):
    """Open a session, append PREPAREDs and optional transitions."""
    s = _open(base)
    w = s.writer
    durable = [w.append_prepared_at_next_seq(p) for p in preps]
    for p, steps in zip(durable, states or [()] * len(durable)):
        for prev, nxt, broker in steps:
            w.append_transition_at_next_seq(
                _tr(p.client_order_id, prev, nxt, broker))
    return s, durable


def to_state(state):
    """Transition steps reaching *state* from PREPARED (no broker id)."""
    return {S.PREPARED: (), S.AMBIGUOUS: ((S.PREPARED, S.AMBIGUOUS, None),),
            S.UNRESOLVED: ((S.PREPARED, S.UNRESOLVED, None),),
            S.LOOKUP_REPORTED_ABSENT: (
                (S.PREPARED, S.LOOKUP_REPORTED_ABSENT, None),)}[state]


def views(result):
    obsv = result.submission_observations
    return (obsv.latest, dict(obsv.owners), dict(obsv.reservations),
            dict(result.prepared_digests))


def writer_views(w):
    obsv = w.submission_observations
    return (obsv.latest, dict(obsv.owners), dict(obsv.reservations),
            {k: v[1] for k, v in w._submission_bindings.items()})


def debt(result):
    """Everything an observation must never change, seq-insensitive."""
    return (
        {cid: (st.state, st.broker_order_id, st.prepared)
         for cid, st in result.intents.items()},
        result.reconciliation, result.terminal, result.acknowledged,
        {cid: c.state for cid, c in result.cancel_states.items()},
        result.cancel_reconciliation, len(result.liquidation_reconciliation),
        None if result.accepted_risk_trip is None
        else (result.accepted_risk_trip.source_trip_key,
              result.accepted_risk_trip.status),
        # The attempt id folds in the trip's SEQUENCE, which an interleaved
        # observation shifts; its facts are compared instead.
        None if result.liquidation_attempt is None
        else (result.liquidation_attempt.source_trip_key,
              result.liquidation_attempt.status,
              result.liquidation_attempt.operation),
        result.mutation_reconciliation_required)


# ===========================================================================
# 1. Vocabulary pins (no circular imports in production; pinned here)
# ===========================================================================

class TestVocabularyPins:

    def test_01_kinds_mirror_the_observer_by_value(self):
        from core.submission_recovery_observer import ObservationKind
        assert [k.value for k in K] == [k.value for k in ObservationKind]

    def test_02_statuses_are_exactly_this_builds_recognised_set(self):
        from core.cancel_reconciler import _KNOWN_LIVE_STATUSES
        from core.order_executor import (
            _FILLED_STATUSES, _TERMINAL_DEAD_STATUSES)
        assert {s.value for s in St} == (
            set(_FILLED_STATUSES) | set(_TERMINAL_DEAD_STATUSES)
            | set(_KNOWN_LIVE_STATUSES) | {"unrecognized"})

    def test_03_mismatch_vocabulary_covers_every_observer_name(self):
        src = pathlib.Path(R.__file__).parent.joinpath(
            "submission_recovery_observer.py").read_text()
        assert len(R.SUBMISSION_MISMATCH_FIELDS) == 12
        for name in R.SUBMISSION_MISMATCH_FIELDS:
            assert '"%s"' % name in src, name

    def test_04_not_found_code_and_first_seq_mirror_their_owners(self):
        from core.alpaca_client import ORDER_NOT_FOUND_BROKER_CODE
        assert R._ORDER_NOT_FOUND_BROKER_CODE == ORDER_NOT_FOUND_BROKER_CODE
        assert R._SUBMISSION_FIRST_RECORD_SEQ == J.FIRST_RECORD_SEQ

    def test_05_digest_domain_is_versioned_and_exact(self):
        assert J.SUBMISSION_PREPARED_DIGEST_DOMAIN == \
            b"regime-trader/submission-prepared-digest/v1"
        payload = {"a": 1}
        assert J.submission_prepared_digest(payload) == hashlib.sha256(
            b"regime-trader/submission-prepared-digest/v1\x00"
            + J.canonical_bytes(payload)).hexdigest()

    def test_06_the_record_is_its_own_family_not_a_transition(self):
        p = standalone()
        payload = R.serialize_submission_observation(placed(p, seq=3))
        assert payload["record_type"] == ROW
        assert set(payload) == R.SUBMISSION_OBSERVATION_KEYS
        assert len(payload) == 17
        assert set(payload) != R.TRANSITION_KEYS
        with pytest.raises(JournalRecordError):
            R.deserialize_transition(payload)


# ===========================================================================
# 2. Round trip, every kind x every eligible state (acceptance 1)
# ===========================================================================

class TestRoundTrip:

    @pytest.mark.parametrize("state", BLOCKING, ids=lambda s: s.value)
    @pytest.mark.parametrize("kind", list(K), ids=lambda k: k.value)
    def test_10_writer_and_replay_agree(self, tmp_path, kind, state):
        s, (p,) = with_prepared(tmp_path, _prep(), states=[to_state(state)])
        w = s.writer
        rec = w.append_submission_observation_at_next_seq(
            obs(p, kind, state=state))
        assert rec.seq == w.next_seq - 1
        assert R.deserialize_submission_observation(
            R.serialize_submission_observation(rec)) == rec
        mine = writer_views(w)
        s.close()
        resumed = resume(tmp_path)
        try:
            r = resumed.result
            assert views(r) == mine
            assert r.submission_observations.latest == (rec,)
            # The intent itself is untouched: same state, still blocking.
            assert r.intents[p.client_order_id].state is state
            assert r.reconciliation == (p.client_order_id,)
            owned = kind in FOUND_KINDS
            assert dict(r.submission_observations.owners) == (
                {X: p.client_order_id} if owned else {})
            assert resumed.writer.submission_observations == \
                r.submission_observations
        finally:
            resumed.writer.close()

    def test_11_repeated_observations_keep_one_latest_per_intent(
            self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        for kind in (K.LOOKUP_INCONCLUSIVE, K.WORKING, K.ABSENT,
                     K.TERMINAL_DEAD, K.LOOKUP_PERMANENT_FAILURE):
            w.append_submission_observation_at_next_seq(obs(a, kind))
        last_b = w.append_submission_observation_at_next_seq(
            obs(b, K.INCONSISTENT_FIELDS))
        latest = w.submission_observations.latest
        assert [o.client_order_id for o in latest] == sorted(
            [a.client_order_id, b.client_order_id])
        assert latest[0].kind is K.LOOKUP_PERMANENT_FAILURE
        assert latest[1] == last_b
        assert _rows(tmp_path) == 6       # every read stays on disk
        mine = writer_views(w)
        s.close()
        resumed = resume(tmp_path)
        assert views(resumed.result) == mine
        resumed.writer.close()

    def test_12_journal_without_observations_has_empty_new_fields(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.close()
        resumed = resume(tmp_path)
        r = resumed.result
        assert r.submission_observations == R.EMPTY_SUBMISSION_OBSERVATIONS
        assert dict(r.prepared_digests) == {p.client_order_id: digest_of(p)}
        resumed.writer.close()

    def test_13_replay_result_defaults_keep_old_constructors_valid(self):
        fields = RP.ReplayResult._fields
        # F17 S1 Stage 1 APPENDS `submission_determinations`; every earlier
        # field keeps its position, so old positional and keyword
        # constructors stay valid (asserted below).
        # FULL D8 (SC-10) APPENDS seven D8 fields AFTER
        # `submission_determinations`; every earlier field keeps its
        # position (asserted below via the old-constructor slice).
        d8_fields = ("process_epochs", "d8_operations", "d8_targets",
                     "d8_attempts", "d8_cancel_reconciliation",
                     "submission_ack_seqs", "d8_state")
        assert fields[-7:] == d8_fields
        assert fields[-10:-7] == ("submission_observations",
                                  "prepared_digests",
                                  "submission_determinations")
        defaults = RP.ReplayResult._field_defaults
        assert defaults["process_epochs"] == ()
        assert defaults["d8_cancel_reconciliation"] == ()
        assert defaults["d8_state"] is R.EMPTY_D8_STATE
        for f in ("d8_operations", "d8_targets", "d8_attempts",
                  "submission_ack_seqs"):
            assert dict(defaults[f]) == {}, f
            with pytest.raises(TypeError):        # immutable mapping
                defaults[f]["x"] = 1
        assert defaults["submission_observations"] is \
            R.EMPTY_SUBMISSION_OBSERVATIONS
        assert dict(defaults["prepared_digests"]) == {}
        assert defaults["submission_determinations"] is \
            R.EMPTY_SUBMISSION_DETERMINATIONS
        old = fields[:fields.index("submission_determinations")]
        assert old[-2:] == ("submission_observations", "prepared_digests")
        built = RP.ReplayResult(*[defaults.get(f, None) for f in old])
        assert built.submission_determinations is \
            R.EMPTY_SUBMISSION_DETERMINATIONS


# ===========================================================================
# 3. Eligibility and the exact PREPARED binding (A6)
# ===========================================================================

class TestEligibilityAndBinding:

    @pytest.mark.parametrize("steps,state", [
        (((S.PREPARED, S.ACKNOWLEDGED, X),), S.ACKNOWLEDGED),
        (((S.PREPARED, S.REJECTED, None),), S.REJECTED),
        (((S.PREPARED, S.ACKNOWLEDGED, X), (S.ACKNOWLEDGED, S.CLOSED, None)),
         S.CLOSED),
    ], ids=["acknowledged", "rejected", "closed"])
    def test_20_only_blocking_states_are_observed(self, tmp_path, steps,
                                                  state):
        s, (p,) = with_prepared(tmp_path, _prep(), states=[steps])
        # Claiming the true non-blocking state is refused by the shape...
        with pytest.raises(MutationJournalError, match="blocking"):
            s.writer.append_submission_observation_at_next_seq(
                obs(p, K.LOOKUP_INCONCLUSIVE, state=state))
        # ...and claiming a blocking one is refused against the writer.
        refused(s.writer, tmp_path, obs(p, K.LOOKUP_INCONCLUSIVE),
                "not a blocking reconciliation state")
        s.close()

    def test_21_observed_state_must_equal_the_current_state(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        refused(s.writer, tmp_path, obs(p, K.ABSENT, state=S.PREPARED),
                "but the intent is 'ambiguous'")
        s.close()

    def test_22_unknown_intent_is_refused(self, tmp_path):
        s, _ = with_prepared(tmp_path, _prep(1))
        stranger = _prep(2)._replace(seq=2)
        refused(s.writer, tmp_path, obs(stranger, K.ABSENT),
                "no durable PREPARED")
        s.close()

    def test_23_timestamp_floor_is_the_prepared_created_at(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        refused(s.writer, tmp_path,
                obs(p, K.ABSENT, observed_at=T0 - dt.timedelta(
                    microseconds=1)), "before its PREPARED")
        s.writer.append_submission_observation_at_next_seq(
            obs(p, K.ABSENT, observed_at=T0))
        s.close()

    def test_24_timestamps_never_order_observations(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        late = w.append_submission_observation_at_next_seq(
            obs(p, K.ABSENT, observed_at=T1 + dt.timedelta(hours=1)))
        early = w.append_submission_observation_at_next_seq(
            obs(p, K.LOOKUP_INCONCLUSIVE, observed_at=T1))
        assert early.seq > late.seq
        assert w.submission_observations.latest == (early,)
        s.close()

    def test_25_wrong_prepared_seq_or_digest_is_refused(self, tmp_path):
        s, (p, _other) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        refused(w, tmp_path, obs(p, K.ABSENT, prepared_seq=p.seq + 1),
                "binds PREPARED seq")
        refused(w, tmp_path, obs(p, K.ABSENT, prepared_digest="0" * 64),
                "different PREPARED")
        for bad in ("A" * 64, "0" * 63, "0" * 65, "g" * 64, " " + "0" * 63):
            refused(w, tmp_path, obs(p, K.ABSENT, prepared_digest=bad),
                    "prepared_digest is outside its ASCII domain")
        s.close()

    def test_26_writer_replay_and_independent_digests_agree(self, tmp_path):
        prep = _prep(qty=0.1 + 0.2, order_type=JournalOrderType.LIMIT)
        s, (p,) = with_prepared(tmp_path, prep)
        held = s.writer._submission_bindings[p.client_order_id][1]
        s.close()
        lines = pathlib.Path(_path(tmp_path)).read_text().splitlines()
        on_disk = json.loads(lines[1])["payload"]
        assert held == digest_of(p) == J.submission_prepared_digest(on_disk)
        resumed = resume(tmp_path)
        assert resumed.result.prepared_digests[p.client_order_id] == held
        assert resumed.writer._submission_bindings[
            p.client_order_id][1] == held
        resumed.writer.close()

    def test_26b_digest_covers_every_prepared_key_including_seq(self):
        """Pinned against an INDEPENDENT encoding, not the helper itself."""
        p = standalone(seq=2)
        payload = R.serialize_prepared(p)
        assert set(payload) == R.PREPARED_KEYS and len(payload) == 16
        independent = hashlib.sha256(
            b"regime-trader/submission-prepared-digest/v1\x00" + json.dumps(
                payload, sort_keys=True, separators=(",", ":"),
                ensure_ascii=True, allow_nan=False).encode("ascii")
        ).hexdigest()
        assert digest_of(p) == independent
        for changed in (p._replace(seq=3), p._replace(qty=1.5),
                        p._replace(created_at=T1), p._replace(
                            limit_price=100.5)):
            assert digest_of(changed) != independent, changed

    def test_27_transplant_between_journals_is_refused(self, tmp_path):
        """Same account, coid and seq; different PREPARED content."""
        one, two = tmp_path / "one", tmp_path / "two"
        s1, (p1,) = with_prepared(one, _prep(qty=1.0))
        s2, (p2,) = with_prepared(two, _prep(qty=2.0))
        assert (p1.client_order_id, p1.seq) == (p2.client_order_id, p2.seq)
        assert digest_of(p1) != digest_of(p2)
        foreign = obs(p1, K.ABSENT)
        refused(s2.writer, two, foreign, "different PREPARED")
        s1.writer.append_submission_observation_at_next_seq(foreign)
        nxt = s2.writer.next_seq
        s1.close()
        s2.close()
        append_raw(two, R.serialize_submission_observation(
            foreign._replace(seq=nxt)))
        with pytest.raises(JournalIntegrityError, match="different PREPARED"):
            resume(two)

    def test_28_identical_content_journals_accept_the_same_record(
            self, tmp_path):
        """Content binding, NOT journal-instance identity (documented)."""
        one, two = tmp_path / "one", tmp_path / "two"
        s1, (p1,) = with_prepared(one, _prep())
        s2, (p2,) = with_prepared(two, _prep())
        rec = obs(p1, K.ABSENT)
        assert rec == obs(p2, K.ABSENT)
        s1.writer.append_submission_observation_at_next_seq(rec)
        s2.writer.append_submission_observation_at_next_seq(rec)
        s1.close()
        s2.close()

    def test_29_wrong_account_or_mode_is_refused(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        other = J.account_fingerprint(PAPER, "acct-someone-else")
        refused(s.writer, tmp_path,
                obs(p, K.ABSENT, account_fingerprint=other),
                "fingerprint does not match")
        with pytest.raises(MutationJournalError, match="PAPER only"):
            s.writer.append_submission_observation_at_next_seq(
                obs(p, K.ABSENT, mode=JournalMode.LIVE))
        s.close()


# ===========================================================================
# 4. Quantity bounds (A7, A14 float part)
# ===========================================================================

def _next_up(x):
    return math.nextafter(x, math.inf)


class TestFilledQuantity:

    @pytest.mark.parametrize("kind", [K.TERMINAL_DEAD, K.WORKING,
                                      K.UNKNOWN_STATUS])
    def test_30_bounds_for_partial_kinds(self, tmp_path, kind):
        s, (p,) = with_prepared(tmp_path, _prep(qty=3.5))
        w = s.writer
        for good in (0.0, 5e-324, 1.25, 3.5):
            w.append_submission_observation_at_next_seq(
                obs(p, kind, filled_quantity=good))
        refused(w, tmp_path, obs(p, kind, filled_quantity=_next_up(3.5)),
                "exceeds the PREPARED quantity")
        for bad, match in ((-0.0, "negative zero|positive sign"),
                           (-5e-324, ">= 0"), (math.nan, "finite"),
                           (math.inf, "finite"), (-math.inf, "finite"),
                           (1, "exact float"), (True, "exact float"),
                           ("1.0", "exact float"), (None, "must carry")):
            refused(w, tmp_path, obs(p, kind, filled_quantity=bad), match)
        s.close()

    def test_31_terminal_filled_requires_exactly_the_quantity(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep(qty=3.5))
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(p, K.TERMINAL_FILLED))
        refused(w, tmp_path,
                obs(p, K.TERMINAL_FILLED,
                    filled_quantity=math.nextafter(3.5, 0.0)),
                "equal to the PREPARED quantity")
        refused(w, tmp_path,
                obs(p, K.TERMINAL_FILLED, filled_quantity=_next_up(3.5)),
                "exceeds the PREPARED quantity")
        s.close()

    @pytest.mark.parametrize("kind", FOUND_KINDS)
    def test_32_notional_intent_is_ineligible_for_found_kinds(
            self, tmp_path, kind):
        prep = _prep(qty=None, notional=500.0,
                     order_type=JournalOrderType.MARKET)
        s, (p,) = with_prepared(tmp_path, prep)
        record = obs(p, kind, filled_quantity=0.0)
        refused(s.writer, tmp_path, record, "notional-sized PREPARED")
        # ID-less kinds remain recordable for a notional intent.
        s.writer.append_submission_observation_at_next_seq(
            obs(p, K.INCONSISTENT_FIELDS))
        s.close()


# ===========================================================================
# 5. Field domains, one step beyond each bound (A14, A15, A16, A17, A20)
# ===========================================================================

def _ev(**kw):
    base = dict(http_status=503, broker_code=None, exception_type=None)
    base.update(kw)
    return Ev(**base)


class TestFieldDomains:

    @pytest.mark.parametrize("field,value", [
        ("http_status", 100), ("http_status", 999),
        ("broker_code", INT64_MIN), ("broker_code", INT64_MAX),
        ("broker_code", 0), ("exception_type", "_"),
        ("exception_type", "E" * 64),
        ("exception_type", "requests.exceptions.ReadTimeout"),
    ])
    def test_40_boundary_values_are_accepted_verbatim(self, tmp_path, field,
                                                      value):
        s, (p,) = with_prepared(tmp_path, _prep())
        rec = s.writer.append_submission_observation_at_next_seq(
            obs(p, K.LOOKUP_INCONCLUSIVE, evidence=_ev(**{field: value})))
        s.close()
        resumed = resume(tmp_path)
        back = resumed.result.submission_observations.latest[0]
        assert back == rec
        assert getattr(back.evidence, field) == value
        assert type(getattr(back.evidence, field)) is type(value)
        resumed.writer.close()

    @pytest.mark.parametrize("field,value,match", [
        ("http_status", 99, "outside its domain"),
        ("http_status", 1000, "outside its domain"),
        ("broker_code", INT64_MIN - 1, "outside its domain"),
        ("broker_code", INT64_MAX + 1, "outside its domain"),
        ("http_status", True, "exact int"),
        ("http_status", False, "exact int"),
        ("broker_code", True, "exact int"),
        ("http_status", 503.0, "exact int"),
        ("broker_code", 40410000.0, "exact int"),
        ("http_status", "503", "exact int"),
        ("http_status", math.nan, "exact int"),
        ("broker_code", math.inf, "exact int"),
        ("exception_type", "", "ASCII domain"),
        ("exception_type", "E" * 65, "ASCII domain"),
        ("exception_type", "1Error", "ASCII domain"),
        ("exception_type", "Foo\n", "ASCII domain"),
        ("exception_type", "Érror", "ASCII domain"),
        ("exception_type", "a b", "ASCII domain"),
        ("exception_type", 'a"b', "ASCII domain"),
        ("exception_type", "a\\b", "ASCII domain"),
        ("exception_type", 7, "exact str"),
    ])
    def test_41_one_step_beyond_is_refused_by_the_field_rule(
            self, tmp_path, field, value, match):
        """S1 detectors: small values a frame check could never refuse."""
        s, (p,) = with_prepared(tmp_path, _prep())
        err = refused(s.writer, tmp_path,
                      obs(p, K.LOOKUP_INCONCLUSIVE,
                          evidence=_ev(**{field: value})), match)
        assert "evidence." + field in str(err)
        s.close()

    @pytest.mark.parametrize("field", ["http_status", "broker_code",
                                       "prepared_seq"])
    def test_42_huge_integers_refused_before_any_encoding(
            self, tmp_path, monkeypatch, field):
        s, (p,) = with_prepared(tmp_path, _prep())
        huge = 10 ** 5000
        record = (obs(p, K.ABSENT, prepared_seq=huge) if field ==
                  "prepared_seq" else obs(p, K.LOOKUP_INCONCLUSIVE,
                                          evidence=_ev(**{field: huge})))
        calls = []
        for name in ("frame_record", "canonical_bytes"):
            real = getattr(J, name)
            monkeypatch.setattr(
                J, name, lambda *a, _r=real, _n=name, **k:
                (calls.append(_n), _r(*a, **k))[1])
        err = refused(s.writer, tmp_path, record, "outside its domain")
        assert field in str(err)
        assert calls == [], "the encoder was reached"
        monkeypatch.undo()
        s.close()

    @pytest.mark.parametrize("seq", [2, INT64_MAX + 1, 10 ** 5000, True])
    def test_43_own_seq_domain_at_the_record_layer(self, seq):
        """The writer replaces seq, so its domain is pinned directly."""
        p = standalone()
        with pytest.raises(JournalRecordError, match="seq"):
            R.serialize_submission_observation(placed(p, seq=seq))
        assert R.serialize_submission_observation(
            placed(p, seq=INT64_MAX))["seq"] == INT64_MAX

    @pytest.mark.parametrize("value,match", [
        (1, "outside its domain"), (INT64_MAX + 1, "outside its domain"),
        (True, "exact int"), (2.0, "exact int")])
    def test_44_prepared_seq_domain(self, value, match):
        p = standalone()
        with pytest.raises(JournalRecordError, match=match):
            R.serialize_submission_observation(
                placed(p, prepared_seq=value))
        with pytest.raises(JournalRecordError, match="must follow"):
            R.serialize_submission_observation(placed(p, seq=3,
                                                      prepared_seq=3))

    @pytest.mark.parametrize("coid,ok", [
        ("x" * 128, True), ("x" * 129, False), ("", False),
        ("RT1-ABC", False), ("rt1-é", False), ("rt1 1", False),
        ("rt1-1\n", False)])
    def test_45_client_order_id_domain(self, coid, ok):
        rec = placed(standalone(), client_order_id=coid)
        if ok:
            assert R.serialize_submission_observation(rec)[
                "client_order_id"] == coid
        else:
            with pytest.raises(JournalRecordError, match="client_order_id"):
                R.serialize_submission_observation(rec)

    @pytest.mark.parametrize("field,value", [
        ("broker_order_id", X.upper()), ("broker_order_id", "{%s}" % X),
        ("broker_order_id", X[:-1]),
        ("account_fingerprint", "F" * 32),
        ("account_fingerprint", "f" * 31)])
    def test_46_identifier_spellings_are_canonical_only(self, field, value):
        rec = placed(standalone(), K.WORKING, **{field: value})
        with pytest.raises(JournalRecordError):
            R.serialize_submission_observation(rec)

    @pytest.mark.parametrize("when", [
        dt.datetime(2026, 10, 22, 14, 30),                       # naive
        dt.datetime(2026, 10, 22, 14, 30, tzinfo=dt.timezone(
            dt.timedelta(hours=1))),                             # +01:00
        "2026-10-22T14:30:00+00:00"])                            # text
    def test_47_observed_at_must_be_an_aware_utc_datetime(self, when):
        with pytest.raises(JournalRecordError, match="observed_at"):
            R.serialize_submission_observation(
                placed(standalone(), observed_at=when))

    @pytest.mark.parametrize("text", [
        "2026-10-22T14:30:07.123456Z", "2026-10-22T14:30+00:00",
        "2026-10-22 14:30:07.123456+00:00",
        "2026-10-22T14:30:07.123456+00:00:00",
        "2026-10-22T14:30:07.123450+00:00"[:-1]])
    def test_48_stored_timestamps_must_be_canonical(self, text):
        payload = R.serialize_submission_observation(placed(standalone()))
        payload["observed_at"] = text
        with pytest.raises(JournalRecordError, match="observed_at"):
            R.deserialize_submission_observation(payload)

    def test_49_permitted_records_never_need_a_json_escape(self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        for kind in K:
            w.append_submission_observation_at_next_seq(obs(
                p, kind, evidence=(KIND_DEFAULTS[kind][3] if kind in (
                    K.ABSENT, K.LOOKUP_PERMANENT_FAILURE) else
                    _ev(exception_type="a.B_9") if kind is
                    K.LOOKUP_INCONCLUSIVE else Ev())))
        s.close()
        for line in pathlib.Path(_path(tmp_path)).read_bytes().splitlines():
            assert b"\\" not in line
            assert line.isascii()


class TestAbsentNarrowness:

    @pytest.mark.parametrize("http,code", [
        (404, None), (404, 40410001), (404, True), (404, 40410000.0),
        (404, INT64_MAX + 1), (True, 40410000), (404.0, 40410000),
        (None, 40410000), (410, 40410000)])
    def test_50_only_exact_int_404_and_40410000_is_absent(
            self, tmp_path, http, code):
        s, (p,) = with_prepared(tmp_path, _prep())
        refused(s.writer, tmp_path,
                obs(p, K.ABSENT, evidence=Ev(http, code, None)),
                "ABSENT observation requires|exact int|outside its domain")
        s.close()

    def test_51_absent_accepted_and_inconclusive_cannot_imitate_it(
            self, tmp_path):
        s, (p,) = with_prepared(tmp_path, _prep())
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(p, K.ABSENT, evidence=Ev(404, 40410000, None)))
        refused(w, tmp_path, obs(p, K.LOOKUP_INCONCLUSIVE,
                                 evidence=Ev(404, 40410000, "APIError")),
                "exact ABSENT evidence shape")
        rec = w.append_submission_observation_at_next_seq(
            obs(p, K.LOOKUP_INCONCLUSIVE, evidence=Ev(404, INT64_MAX, None)))
        s.close()
        resumed = resume(tmp_path)
        back = resumed.result.submission_observations.latest[0]
        assert back == rec and back.evidence.broker_code == INT64_MAX
        resumed.writer.close()

    @pytest.mark.parametrize("http", [400, 401, 403, 422])
    def test_52_permanent_failure_status_set(self, tmp_path, http):
        s, (p,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(
            obs(p, K.LOOKUP_PERMANENT_FAILURE, evidence=Ev(http, None, None)))
        for bad in (404, 500, None, 429):
            refused(s.writer, tmp_path,
                    obs(p, K.LOOKUP_PERMANENT_FAILURE,
                        evidence=Ev(bad, None, None)),
                    "permanent-failure observation requires")
        s.close()


# ===========================================================================
# 6. Kind / field matrix (A18)
# ===========================================================================

#: For each kind, fields that must be absent and an illegal value for each.
FORBIDDEN = {
    "broker_order_id": X, "candidate_broker_order_id": Y,
    "order_status": St.NEW, "filled_quantity": 0.0,
    "mismatched_fields": ("qty",),
    "evidence": Ev(503, None, None),
}
ALLOWED = {
    K.TERMINAL_FILLED: {"broker_order_id", "order_status", "filled_quantity"},
    K.TERMINAL_DEAD: {"broker_order_id", "order_status", "filled_quantity"},
    K.WORKING: {"broker_order_id", "order_status", "filled_quantity"},
    K.UNKNOWN_STATUS: {"broker_order_id", "order_status", "filled_quantity"},
    K.INCONSISTENT_FIELDS: {"candidate_broker_order_id",
                            "mismatched_fields"},
    K.ABSENT: {"evidence"},
    K.LOOKUP_INCONCLUSIVE: {"evidence"},
    K.LOOKUP_PERMANENT_FAILURE: {"evidence"},
}


def _matrix_cases():
    for kind in K:
        for field, value in FORBIDDEN.items():
            if field not in ALLOWED[kind]:
                yield kind, field, value


class TestKindMatrix:

    @pytest.mark.parametrize("kind,field,value", list(_matrix_cases()),
                             ids=lambda v: getattr(v, "value", str(v))[:20])
    def test_60_forbidden_presence_is_refused(self, kind, field, value):
        rec = placed(standalone(), kind, **{field: value})
        with pytest.raises(JournalRecordError):
            R.serialize_submission_observation(rec)

    @pytest.mark.parametrize("kind", FOUND_KINDS)
    @pytest.mark.parametrize("field", ["broker_order_id", "order_status",
                                       "filled_quantity"])
    def test_61_required_presence_for_found_kinds(self, kind, field):
        with pytest.raises(JournalRecordError):
            R.serialize_submission_observation(
                placed(standalone(), kind, **{field: None}))

    @pytest.mark.parametrize("kind,status", [
        (k, s) for k in FOUND_KINDS for s in St
        if s not in R._SUBMISSION_STATUSES_FOR_KIND[k]])
    def test_62_status_must_belong_to_its_kind(self, kind, status):
        with pytest.raises(JournalRecordError, match="cannot carry"):
            R.serialize_submission_observation(
                placed(standalone(), kind, order_status=status))

    @pytest.mark.parametrize("kind,status", [
        (k, s) for k in FOUND_KINDS for s in R._SUBMISSION_STATUSES_FOR_KIND[k]])
    def test_63_every_permitted_status_round_trips(self, kind, status):
        rec = placed(standalone(), kind, order_status=status)
        assert R.deserialize_submission_observation(
            R.serialize_submission_observation(rec)) == rec

    @pytest.mark.parametrize("fields,ok", [
        (("qty",), True), (tuple(sorted(R.SUBMISSION_MISMATCH_FIELDS)), True),
        ((), False), (("qty", "id"), False), (("id", "id"), False),
        (("bogus",), False), (["qty"], False)])
    def test_64_mismatched_fields_vocabulary_and_order(self, fields, ok):
        rec = placed(standalone(), K.INCONSISTENT_FIELDS,
                     mismatched_fields=fields)
        if ok:
            R.serialize_submission_observation(rec)
        else:
            with pytest.raises(JournalRecordError, match="mismatched"):
                R.serialize_submission_observation(rec)

    def test_65_exact_keys_both_directions_on_read(self):
        payload = R.serialize_submission_observation(placed(standalone()))
        extra = dict(payload, note="x")
        with pytest.raises(JournalRecordError, match="unexpected"):
            R.deserialize_submission_observation(extra)
        for key in payload:
            short = {k: v for k, v in payload.items() if k != key}
            with pytest.raises(JournalRecordError):
                R.deserialize_submission_observation(short)
        evidence = dict(payload, evidence=dict(payload["evidence"], note=1))
        with pytest.raises(JournalRecordError, match="unexpected"):
            R.deserialize_submission_observation(evidence)

    @pytest.mark.parametrize("key,value", [
        ("kind", "terminal-filled"), ("order_status", "FILLED"),
        ("observed_state", "acknowledged"), ("mode", "live"),
        ("journal_schema", 2), ("journal_schema", True),
        ("filled_quantity", 0), ("mismatched_fields", "qty"),
        ("evidence", None), ("evidence", [])])
    def test_66_stored_values_are_never_coerced(self, key, value):
        payload = R.serialize_submission_observation(placed(standalone()))
        payload[key] = value
        with pytest.raises(JournalRecordError):
            R.deserialize_submission_observation(payload)


# ===========================================================================
# 7. Ownership: B1 and B2 (acceptance 2-5)
# ===========================================================================

class TestOwnership:

    def test_70_idless_observations_never_erase_a_reservation(
            self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        for kind in IDLESS_KINDS:
            w.append_submission_observation_at_next_seq(obs(a, kind))
        assert w.submission_observations.latest[0].kind is \
            K.LOOKUP_PERMANENT_FAILURE
        assert dict(w.submission_observations.owners) == {
            X: a.client_order_id}
        refused(w, tmp_path, obs(b, K.WORKING), "reserved by another")
        nxt = w.next_seq
        s.close()
        # Replay of a crafted file refuses the same thing.
        append_raw(tmp_path, R.serialize_submission_observation(
            obs(b, K.WORKING)._replace(seq=nxt)))
        with pytest.raises(JournalIntegrityError, match="reserved by another"):
            resume(tmp_path)

    def test_71_same_intent_different_id_after_observation(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(a, K.WORKING, state=S.AMBIGUOUS))
        refused(w, tmp_path, obs(a, K.TERMINAL_DEAD, state=S.AMBIGUOUS,
                                 broker=Y), "different broker order id")
        before = _sha(tmp_path)
        with pytest.raises(MutationJournalError, match="different broker"):
            w.append_transition_at_next_seq(
                _tr(a.client_order_id, S.AMBIGUOUS, S.ACKNOWLEDGED, Y))
        assert _sha(tmp_path) == before and w.state is WriterState.READY
        w.append_transition_at_next_seq(
            _tr(a.client_order_id, S.AMBIGUOUS, S.ACKNOWLEDGED, X))
        s.close()

    def test_72_transition_first_then_observation_with_another_id(
            self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep(), states=[
            ((S.PREPARED, S.AMBIGUOUS, X),)])
        w = s.writer
        refused(w, tmp_path, obs(a, K.WORKING, state=S.AMBIGUOUS, broker=Y),
                "different broker order id")
        w.append_submission_observation_at_next_seq(
            obs(a, K.WORKING, state=S.AMBIGUOUS, broker=X))
        s.close()

    def test_73_observation_then_other_intents_transition(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        before = _sha(tmp_path)
        with pytest.raises(MutationJournalError, match="reserved by another"):
            w.append_transition_at_next_seq(
                _tr(b.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        assert _sha(tmp_path) == before and w.state is WriterState.READY
        nxt = w.next_seq
        s.close()
        append_raw(tmp_path, R.serialize_transition(
            _tr(b.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X)._replace(
                seq=nxt)))
        with pytest.raises(JournalIntegrityError, match="reserved by another"):
            resume(tmp_path)

    def test_74_other_intents_transition_then_observation(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2), states=[
            (), ((S.PREPARED, S.ACKNOWLEDGED, X),)])
        w = s.writer
        refused(w, tmp_path, obs(a, K.WORKING), "through transitions")
        refused(w, tmp_path, obs(a, K.INCONSISTENT_FIELDS,
                                 candidate_broker_order_id=X),
                "through transitions")
        nxt = w.next_seq
        s.close()
        append_raw(tmp_path, R.serialize_submission_observation(
            obs(a, K.WORKING)._replace(seq=nxt)))
        with pytest.raises(JournalIntegrityError, match="through transitions"):
            resume(tmp_path)

    def test_75_observation_then_other_intents_observation(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(obs(a, K.TERMINAL_DEAD))
        refused(w, tmp_path, obs(b, K.WORKING), "reserved by another")
        refused(w, tmp_path, obs(b, K.INCONSISTENT_FIELDS,
                                 candidate_broker_order_id=X),
                "reserved by another")
        w.append_submission_observation_at_next_seq(obs(b, K.WORKING,
                                                        broker=Y))
        assert dict(w.submission_observations.owners) == {
            X: a.client_order_id, Y: b.client_order_id}
        s.close()

    def test_76_legacy_transition_duplicates_still_work(self, tmp_path):
        """P1 shape: two intents hold one id through transitions alone."""
        s, (a, b, c) = with_prepared(
            tmp_path, _prep(1), _prep(2), _prep(3), states=[
                ((S.PREPARED, S.AMBIGUOUS, X),),
                ((S.PREPARED, S.ACKNOWLEDGED, X),), ()])
        w = s.writer
        assert w._transition_holders[X] == {a.client_order_id,
                                            b.client_order_id}
        # Legacy appends behave exactly as before this slice.
        w.append_transition_at_next_seq(
            _tr(c.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        # Evidence never attaches to an ambiguously owned id.
        refused(w, tmp_path, obs(a, K.WORKING, state=S.AMBIGUOUS),
                "held by 2 other intent")
        refused(w, tmp_path, obs(a, K.INCONSISTENT_FIELDS, state=S.AMBIGUOUS,
                                 candidate_broker_order_id=X),
                "through transitions")
        # An ID-less observation of a duplicate holder is still recordable.
        w.append_submission_observation_at_next_seq(
            obs(a, K.LOOKUP_INCONCLUSIVE, state=S.AMBIGUOUS))
        s.close()
        resumed = resume(tmp_path)
        r = resumed.result
        assert sum(1 for st in r.intents.values()
                   if st.broker_order_id == X) == 3
        assert resumed.writer._transition_holders[X] == {
            a.client_order_id, b.client_order_id, c.client_order_id}
        assert dict(r.submission_observations.owners) == {}
        resumed.writer.close()

    def test_77_inconsistent_candidate_is_checked_never_reserved(
            self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(a, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        assert dict(w.submission_observations.owners) == {}
        assert dict(w.submission_observations.reservations) == {}
        # The candidate attributed nothing, so B may establish X ...
        w.append_submission_observation_at_next_seq(obs(b, K.WORKING))
        # ... after which A's candidate X conflicts and is refused.
        refused(w, tmp_path, obs(a, K.INCONSISTENT_FIELDS,
                                 candidate_broker_order_id=X),
                "reserved by another")
        s.close()

    def test_78_reopen_and_adoption_preserve_history(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2), states=[
            to_state(S.UNRESOLVED), ()])
        s.writer.append_submission_observation_at_next_seq(
            obs(a, K.WORKING, state=S.UNRESOLVED))
        s.writer.append_submission_observation_at_next_seq(
            obs(a, K.ABSENT, state=S.UNRESOLVED))
        s.close()
        for cycle in range(3):
            resumed = resume(tmp_path)
            w = resumed.writer
            assert writer_views(w) == views(resumed.result)
            assert dict(w.submission_observations.owners) == {
                X: a.client_order_id}
            refused(w, tmp_path, obs(b, K.WORKING), "reserved by another")
            with pytest.raises(MutationJournalError,
                               match="different broker order id"):
                w.append_transition_at_next_seq(_tr(
                    a.client_order_id, S.UNRESOLVED, S.ACKNOWLEDGED, Y))
            w.append_submission_observation_at_next_seq(
                obs(a, K.LOOKUP_INCONCLUSIVE, state=S.UNRESOLVED))
            w.close()
        resumed = resume(tmp_path)
        resumed.writer.append_transition_at_next_seq(
            _tr(a.client_order_id, S.UNRESOLVED, S.ACKNOWLEDGED, X))
        resumed.writer.close()
        final = resume(tmp_path)
        assert final.result.intents[a.client_order_id].state is \
            S.ACKNOWLEDGED
        assert dict(final.result.submission_observations.owners) == {
            X: a.client_order_id}
        final.writer.close()

    @pytest.mark.parametrize("case", [
        "obs_then_own_transition_other_id",
        "own_transition_then_obs_other_id",
        "legacy_duplicate_then_obs",
        "obs_then_other_obs_same_id"])
    def test_7a_replay_refuses_every_crafted_conflict(self, tmp_path, case):
        """The rows the writer refuses, forced into the file and replayed."""
        if case == "obs_then_own_transition_other_id":
            s, (a,) = with_prepared(tmp_path, _prep(),
                                    states=[to_state(S.AMBIGUOUS)])
            s.writer.append_submission_observation_at_next_seq(
                obs(a, K.WORKING, state=S.AMBIGUOUS))
            crafted = R.serialize_transition(_tr(
                a.client_order_id, S.AMBIGUOUS, S.ACKNOWLEDGED, Y)._replace(
                    seq=s.writer.next_seq))
            match = "different broker order id"
        elif case == "own_transition_then_obs_other_id":
            s, (a,) = with_prepared(tmp_path, _prep(), states=[
                ((S.PREPARED, S.AMBIGUOUS, X),)])
            crafted = R.serialize_submission_observation(obs(
                a, K.WORKING, state=S.AMBIGUOUS, broker=Y)._replace(
                    seq=s.writer.next_seq))
            match = "different broker order id"
        elif case == "legacy_duplicate_then_obs":
            s, (a, _b) = with_prepared(tmp_path, _prep(1), _prep(2), states=[
                ((S.PREPARED, S.AMBIGUOUS, X),),
                ((S.PREPARED, S.ACKNOWLEDGED, X),)])
            crafted = R.serialize_submission_observation(obs(
                a, K.WORKING, state=S.AMBIGUOUS)._replace(
                    seq=s.writer.next_seq))
            match = "through transitions"
        else:
            s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
            s.writer.append_submission_observation_at_next_seq(
                obs(a, K.TERMINAL_FILLED))
            crafted = R.serialize_submission_observation(obs(
                b, K.TERMINAL_DEAD)._replace(seq=s.writer.next_seq))
            match = "reserved by another"
        s.close()
        resume(tmp_path).writer.close()          # valid before the crafted line
        append_raw(tmp_path, crafted)
        with pytest.raises(JournalIntegrityError, match=match):
            resume(tmp_path)

    def test_79_ownership_rule_table(self):
        """The pure rule, every row of design §2.4, both sources."""
        rule = R.broker_ownership_error
        O, T = R.OwnershipSource.OBSERVATION, R.OwnershipSource.TRANSITION
        base = dict(transition_broker_order_id=None, transition_holders={},
                    observation_owners={}, observation_reservations={})
        assert rule(intent_id="a", broker_order_id=None, source=O,
                    **dict(base, observation_owners={X: "b"})) is None
        assert rule(intent_id="a", broker_order_id=X, source=O, **base) \
            is None
        # R1 from either establishment, either source.
        for src in (O, T):
            assert rule(intent_id="a", broker_order_id=Y, source=src,
                        **dict(base, transition_broker_order_id=X))
            assert rule(intent_id="a", broker_order_id=Y, source=src,
                        **dict(base, observation_reservations={"a": X}))
        # R2 / R3 against another intent's reservation.
        for src in (O, T):
            assert rule(intent_id="a", broker_order_id=X, source=src,
                        **dict(base, observation_owners={X: "b"}))
        # R2 only: transition holders block observations, not transitions.
        held = dict(base, transition_holders={X: {"b", "c"}})
        assert rule(intent_id="a", broker_order_id=X, source=O, **held)
        assert rule(intent_id="a", broker_order_id=X, source=T,
                    **held) is None
        own = dict(base, transition_holders={X: {"a"}},
                   transition_broker_order_id=X)
        assert rule(intent_id="a", broker_order_id=X, source=O, **own) \
            is None


# ===========================================================================
# 8. Size contract (A19, A21, A22)
# ===========================================================================

def _max_float():
    return 2.2250738585072014e-308         # a 23-character repr


def _maximal(kind, coid):
    """The maximal permitted record of *kind* (final design §5.2)."""
    big = dict(prepared_seq=INT64_MAX - 1, seq=INT64_MAX,
               prepared_digest="f" * 64, client_order_id=coid,
               observed_state=S.LOOKUP_REPORTED_ABSENT,
               observed_at=dt.datetime(9999, 12, 31, 23, 59, 59, 999999,
                                       tzinfo=dt.timezone.utc),
               account_fingerprint="f" * 32)
    long_uuid = "ffffffff-ffff-4fff-bfff-ffffffffffff"
    if kind in FOUND_KINDS:
        status = max(R._SUBMISSION_STATUSES_FOR_KIND[kind],
                     key=lambda s: len(s.value))
        big.update(broker_order_id=long_uuid, order_status=status,
                   filled_quantity=_max_float())
    elif kind is K.INCONSISTENT_FIELDS:
        big.update(candidate_broker_order_id=long_uuid,
                   mismatched_fields=tuple(sorted(
                       R.SUBMISSION_MISMATCH_FIELDS)))
    elif kind is K.ABSENT:
        big.update(evidence=Ev(404, 40410000, "E" * 64))
    elif kind is K.LOOKUP_INCONCLUSIVE:
        big.update(evidence=Ev(999, INT64_MIN, "E" * 64))
    else:
        big.update(evidence=Ev(422, INT64_MIN, "E" * 64))
    return obs(standalone(), kind, **big)


def _derived_bound():
    """§5.1, recomputed from the record layer's own declared domains."""
    def enc(v):
        return len(json.dumps(v, separators=(",", ":")))
    widest = {
        "journal_schema": enc(JOURNAL_SCHEMA),
        "record_type": enc(ROW),
        "client_order_id": R._SUBMISSION_CLIENT_ORDER_ID_DOMAIN[3] + 2,
        "prepared_seq": enc(R.MAX_SUBMISSION_OBSERVATION_SEQ),
        "prepared_digest": R._SUBMISSION_DIGEST_DOMAIN[3] + 2,
        "observed_state": max(enc(s.value) for s in R.RECONCILIATION_STATES),
        "account_fingerprint": R._FINGERPRINT_HEX_LENGTH + 2,
        "mode": enc(PAPER.value),
        "kind": max(enc(k.value) for k in K),
        "broker_order_id": 38, "candidate_broker_order_id": 38,
        "order_status": max(enc(s.value) for s in St),
        "filled_quantity": 23,
        "mismatched_fields": enc(sorted(R.SUBMISSION_MISMATCH_FIELDS)),
        "evidence": enc({
            "broker_code": R.SUBMISSION_BROKER_CODE_MIN,
            "exception_type": "E" * R._SUBMISSION_EXCEPTION_NAME_DOMAIN[3],
            "http_status": R.SUBMISSION_HTTP_STATUS_MAX}),
        "observed_at": R.MAX_SUBMISSION_OBSERVED_AT_TEXT + 2,
        "seq": enc(R.MAX_SUBMISSION_OBSERVATION_SEQ),
    }
    assert set(widest) == R.SUBMISSION_OBSERVATION_KEYS
    payload = 2 + (len(widest) - 1) + sum(
        enc(k) + 1 + n for k, n in widest.items())
    envelope = len(J.canonical_bytes({"checksum": "0" * J.CHECKSUM_HEX_LENGTH,
                                      "payload": {}})) - 2
    return payload + envelope + 1


class TestSizeContract:

    def test_80_declared_bound_equals_the_domain_derivation(self):
        assert _derived_bound() == R.MAX_SUBMISSION_OBSERVATION_FRAME_BYTES \
            == 1126
        assert R.MAX_SUBMISSION_OBSERVATION_FRAME_BYTES < J.MAX_RECORD_BYTES

    def test_81_float_repr_bound_is_23(self):
        for x in (_max_float(), 5e-324, 1.7976931348623157e308,
                  0.00012345678901234567, 9999999999999998.0):
            assert len(repr(x)) <= 23
        assert len(repr(_max_float())) == 23

    @pytest.mark.parametrize("coid_len", [46, 128])
    @pytest.mark.parametrize("kind", list(K), ids=lambda k: k.value)
    def test_82_every_kinds_maximal_record_frames_under_the_bound(
            self, kind, coid_len):
        rec = _maximal(kind, "x" * coid_len)
        line = J.frame_record(R.serialize_submission_observation(rec))
        assert len(line) <= R.MAX_SUBMISSION_OBSERVATION_FRAME_BYTES
        assert R.deserialize_submission_observation(
            json.loads(line)["payload"]) == rec

    def test_83_cross_branch_superset_is_exactly_the_bound(self):
        """Not a permitted shape: the bound's own worst case, framed."""
        rec = _maximal(K.LOOKUP_INCONCLUSIVE, "x" * 128)
        payload = R.serialize_submission_observation(rec)
        payload.update(kind=K.LOOKUP_PERMANENT_FAILURE.value,
                       broker_order_id="ffffffff-ffff-4fff-bfff-ffffffffffff",
                       candidate_broker_order_id=(
                           "ffffffff-ffff-4fff-bfff-ffffffffffff"),
                       order_status=St.PARTIALLY_FILLED.value,
                       filled_quantity=_max_float(),
                       mismatched_fields=sorted(R.SUBMISSION_MISMATCH_FIELDS))
        assert len(J.frame_record(payload)) == \
            R.MAX_SUBMISSION_OBSERVATION_FRAME_BYTES

    def test_84_maximal_records_append_and_replay_through_the_writer(
            self, tmp_path):
        prep = _prep(999999, qty=_max_float() * 4)
        s, (p,) = with_prepared(tmp_path, prep)
        assert len(p.client_order_id) == 46
        w = s.writer
        written = []
        for kind in K:
            m = _maximal(kind, p.client_order_id)
            rec = obs(p, kind, **{f: getattr(m, f) for f in (
                "broker_order_id", "candidate_broker_order_id",
                "order_status", "mismatched_fields", "evidence")},
                filled_quantity=(p.qty if kind is K.TERMINAL_FILLED else
                                 m.filled_quantity),
                observed_at=m.observed_at)
            if kind in FOUND_KINDS:
                rec = rec._replace(broker_order_id=X)
            elif kind is K.INCONSISTENT_FIELDS:
                # Same 36-character width; a different id would be refused
                # by R1 against the X this intent established above.
                rec = rec._replace(candidate_broker_order_id=X)
            written.append(w.append_submission_observation_at_next_seq(rec))
        s.close()
        for raw in pathlib.Path(_path(tmp_path)).read_bytes().splitlines(
                keepends=True)[2:]:
            assert len(raw) <= R.MAX_SUBMISSION_OBSERVATION_FRAME_BYTES
        resumed = resume(tmp_path)
        assert resumed.result.submission_observations.latest == (
            written[-1],)
        resumed.writer.close()

    def test_85_exact_frame_limit_is_inclusive(self):
        def payload_framing_to(n):
            k = 0
            while len(J.canonical_bytes({"checksum": "0" * 32, "payload": {
                    "x": "a" * k}})) + 1 < n:
                k += 1
            return {"x": "a" * k}
        exact = payload_framing_to(J.MAX_RECORD_BYTES)
        line = J.frame_record(exact)
        assert len(line) == J.MAX_RECORD_BYTES
        over = {"x": exact["x"] + "a"}
        with pytest.raises(MutationJournalError, match="4097 bytes"):
            J.frame_record(over)
        # Replay's physical check: 4096 accepted, 4097 refused.
        assert RP._verify_physical_line(line, 0) == exact
        with pytest.raises(JournalIntegrityError, match="ceiling"):
            RP._verify_physical_line(_line(over), 0)

    def test_86_reduced_ceiling_refuses_before_any_write(
            self, tmp_path, monkeypatch):
        """
        DEFENSE IN DEPTH, BY FAULT INJECTION. No valid observation can reach
        4096 bytes (test 80), so the shared frame check is exercised by
        LOWERING the ceiling -- this is not coverage of a reachable
        oversized record.
        """
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        record = obs(a, K.WORKING)
        framed = len(J.frame_record(R.serialize_submission_observation(
            record._replace(seq=w.next_seq))))
        monkeypatch.setattr(J, "MAX_RECORD_BYTES", framed - 1)
        states_before = dict(w._submission_states)
        refused(w, tmp_path, record, "over the %d-byte ceiling" % (framed - 1))
        assert dict(w._submission_states) == states_before
        # Nothing was published, so B may still establish X.
        monkeypatch.setattr(J, "MAX_RECORD_BYTES", framed)
        w.append_submission_observation_at_next_seq(obs(b, K.WORKING))
        monkeypatch.undo()
        refused(w, tmp_path, record, "reserved by another")
        s.close()


# ===========================================================================
# 9. Durability faults (acceptance 10)
# ===========================================================================

class _Fault(BaseException):
    """Not an Exception: stands in for an asynchronous interrupt."""


class TestDurabilityFaults:

    def _reopen(self, base):
        resumed = resume(base)
        r = resumed.result
        assert resumed.writer.state is WriterState.READY
        assert writer_views(resumed.writer) == views(r)
        return resumed

    def test_90_write_failure_poisons_and_publishes_nothing(
            self, tmp_path, monkeypatch):
        s, (a,) = with_prepared(tmp_path, _prep())
        w = s.writer

        def fail_write(fd, data):
            raise OSError("injected partial write")
        monkeypatch.setattr(w, "_write_all", fail_write)
        with pytest.raises(OSError):
            w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        assert w.submission_observations == R.EMPTY_SUBMISSION_OBSERVATIONS
        with pytest.raises(JournalPoisonedError):
            w.append_submission_observation_at_next_seq(obs(a, K.ABSENT))
        s.close()

    def test_91_partial_bytes_then_failure_leaves_a_torn_tail(
            self, tmp_path, monkeypatch):
        s, (a,) = with_prepared(tmp_path, _prep())
        s.close()
        s = _open(tmp_path, create=False)
        w = s.writer
        before = s.replay
        real = type(w)._write_all

        def half(fd, data):
            real(fd, data[: len(data) // 2])
            raise OSError("injected short write")
        monkeypatch.setattr(w, "_write_all", half)
        with pytest.raises(OSError):
            w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        s.close()
        with pytest.raises(JournalTailDamageError) as info:
            resume(tmp_path)
        verified = info.value.verified
        assert verified.reconciliation == (a.client_order_id,)
        assert verified.submission_observations == \
            R.EMPTY_SUBMISSION_OBSERVATIONS
        assert debt(verified) == debt(before)

    def test_92_barrier_failure_poisons_and_replay_keeps_debt(
            self, tmp_path, monkeypatch):
        s, (a,) = with_prepared(tmp_path, _prep())
        s.close()
        s = _open(tmp_path, create=False)
        w = s.writer

        def fail_barrier(fd):
            raise OSError("injected fsync failure")
        monkeypatch.setattr(J, "_durability_barrier", fail_barrier)
        with pytest.raises(OSError):
            w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        assert w.submission_observations == R.EMPTY_SUBMISSION_OBSERVATIONS
        before = s.replay
        s.close()
        resumed = self._reopen(tmp_path)
        r = resumed.result
        assert len(r.submission_observations.latest) == 1   # bytes landed
        assert dict(r.submission_observations.owners) == {
            X: a.client_order_id}
        assert debt(r) == debt(before)
        resumed.writer.close()

    def test_93_fault_after_durability_before_publication_poisons(
            self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        real = w._append_payload_locked

        def wrapped(payload, seq):
            real(payload, seq)
            raise _Fault("after durable append, before publication")
        w._append_payload_locked = wrapped
        with pytest.raises(_Fault):
            w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        w.__dict__.pop("_append_payload_locked")
        assert w.state is WriterState.POISONED
        assert w.submission_observations == R.EMPTY_SUBMISSION_OBSERVATIONS
        with pytest.raises(JournalPoisonedError):
            w.append_submission_observation_at_next_seq(obs(b, K.WORKING))
        s.close()
        resumed = self._reopen(tmp_path)
        assert dict(resumed.result.submission_observations.owners) == {
            X: a.client_order_id}
        refused(resumed.writer, tmp_path, obs(b, K.WORKING),
                "reserved by another")
        resumed.writer.close()

    def test_94_partial_multi_intent_progress_leaves_all_blocking(
            self, tmp_path):
        preps = [_prep(i) for i in (1, 2, 3)]
        s, durable = with_prepared(tmp_path, *preps)
        w = s.writer
        for p, bid in zip(durable[:2], (X, Y)):
            w.append_submission_observation_at_next_seq(
                obs(p, K.TERMINAL_FILLED, broker=bid))
        s.close()                      # "crash" before the third
        resumed = self._reopen(tmp_path)
        r = resumed.result
        assert r.reconciliation == tuple(sorted(
            p.client_order_id for p in durable))
        assert len(r.submission_observations.latest) == 2
        assert all(r.intents[p.client_order_id].state is S.PREPARED
                   for p in durable)
        resumed.writer.close()


# ===========================================================================
# 10. Debt, HALT and gate invariance (acceptance 11)
# ===========================================================================

def _mixed_journal(base, *, observe):
    """Every submission family state, a cancel, a trip and a liquidation."""
    from tests.test_liquidation_journal import prepared_for, trip_record
    s = _open(base)
    w = s.writer
    preps = [w.append_prepared_at_next_seq(_prep(i)) for i in range(1, 7)]
    a, b, c, d, e, f = preps
    w.append_transition_at_next_seq(
        _tr(b.client_order_id, S.PREPARED, S.AMBIGUOUS, None))
    w.append_transition_at_next_seq(
        _tr(c.client_order_id, S.PREPARED, S.UNRESOLVED, Z))
    w.append_transition_at_next_seq(
        _tr(d.client_order_id, S.PREPARED, S.LOOKUP_REPORTED_ABSENT, None))
    w.append_transition_at_next_seq(
        _tr(e.client_order_id, S.PREPARED, S.ACKNOWLEDGED, Y))
    w.append_transition_at_next_seq(
        _tr(f.client_order_id, S.PREPARED, S.REJECTED, None))
    if observe == "interleaved":
        w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
    w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
        journal_schema=1, cancel_id="0f6b8d2e-3c41-4a7e-9b55-2d8e1f4a6c90",
        target_broker_order_id=Y, account_fingerprint=w.fingerprint,
        mode=PAPER, created_at=T0, seq=SEQ_UNASSIGNED))
    trip = w.append_risk_trip_accepted_at_next_seq(
        trip_record(account=ACCOUNT)._replace(
            account_fingerprint=FP, source_trip_key=J.risk_trip_source_key(
                account_fingerprint=FP, mode=PAPER,
                status=R.RiskTripStatus.HALTED_DAILY, daily_dd=-0.04,
                weekly_dd=0.0, peak_dd=-0.035, trip_at=1790000000.25)))
    w.append_liquidation_prepared_at_next_seq(prepared_for(trip))
    if observe:
        if observe != "interleaved":
            w.append_submission_observation_at_next_seq(obs(a, K.WORKING))
        for kind in IDLESS_KINDS:
            w.append_submission_observation_at_next_seq(
                obs(b, kind, state=S.AMBIGUOUS))
        w.append_submission_observation_at_next_seq(
            obs(c, K.TERMINAL_DEAD, state=S.UNRESOLVED, broker=Z))
        # LAST, so the latest summary itself says "filled" -- and the
        # intent must still block.
        w.append_submission_observation_at_next_seq(
            obs(c, K.TERMINAL_FILLED, state=S.UNRESOLVED, broker=Z))
        w.append_submission_observation_at_next_seq(
            obs(d, K.UNKNOWN_STATUS, state=S.LOOKUP_REPORTED_ABSENT,
                broker="d4e5f6a7-8192-4d0e-9f2a-3b4c5d6e7f80"))
        w.append_submission_observation_at_next_seq(
            obs(d, K.ABSENT, state=S.LOOKUP_REPORTED_ABSENT))
    s.close()
    return preps


class TestInvariance:

    @pytest.mark.parametrize("observe", ["appended", "interleaved"])
    def test_100_observations_change_no_debt_halt_or_verdict(
            self, tmp_path, observe):
        _mixed_journal(tmp_path / "plain", observe=None)
        _mixed_journal(tmp_path / "observed", observe=observe)
        plain = _open(tmp_path / "plain", create=False)
        seen = _open(tmp_path / "observed", create=False)
        try:
            assert seen.replay.submission_observations.latest
            assert debt(seen.replay) == debt(plain.replay)
            assert seen.replay.risk_baselines == plain.replay.risk_baselines
            v_plain = classify_replay_eligibility(plain)
            v_seen = classify_replay_eligibility(seen)
            if observe == "appended":
                assert v_seen == v_plain              # byte-for-byte equal
            else:
                # Interleaving shifts the trip's sequence, which the attempt
                # id folds in; everything else is identical.
                assert v_seen._replace(blocking_liquidation_attempt_ids=()) \
                    == v_plain._replace(blocking_liquidation_attempt_ids=())
                assert v_seen.blocking_liquidation_attempt_ids == (
                    seen.replay.liquidation_attempt.attempt_id,)
            assert v_seen.eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert set(v_seen.blocking_client_order_ids) == set(
                seen.replay.reconciliation)
            # Not even TERMINAL_FILLED discharges anything.
            assert len(seen.replay.reconciliation) == 4
        finally:
            plain.close()
            seen.close()

    def test_101_the_gate_never_reads_observations(self):
        src = pathlib.Path(R.__file__).parent.joinpath(
            "mutation_replay_gate.py").read_text()
        for name in ("submission_observations", "prepared_digests",
                     "observation_owners", "SubmissionRecoveryObservation"):
            assert name not in src, name

    def test_102_fold_never_touches_the_intent(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep(),
                                states=[to_state(S.AMBIGUOUS)])
        s.close()
        before = resume(tmp_path)
        intent = before.result.intents[a.client_order_id]
        before.writer.append_submission_observation_at_next_seq(
            obs(a, K.TERMINAL_FILLED, state=S.AMBIGUOUS))
        before.writer.close()
        after = resume(tmp_path).result
        now = after.intents[a.client_order_id]
        assert (now.state, now.broker_order_id, now.last_seq,
                now.transition_count) == (intent.state, intent.broker_order_id,
                                          intent.last_seq,
                                          intent.transition_count)


# ===========================================================================
# 11. Older readers, unknown types, mixed families, concurrency
# ===========================================================================

class TestCompatibilityAndConcurrency:

    def test_110_a_dispatch_without_the_type_refuses(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(obs(a, K.ABSENT))
        s.close()
        lines = pathlib.Path(_path(tmp_path)).read_text().splitlines()
        payload = json.loads(lines[-1])["payload"]
        # A fold that lacks this family's accumulators -- as an older
        # caller's would -- refuses rather than skipping the record.
        with pytest.raises(JournalIntegrityError, match="cannot be folded"):
            RP._fold_record({}, payload, 0, cancels={},
                            header_fingerprint=FP, header_mode_value="paper")
        # And a type this build does not know still fails closed.
        unknown = dict(payload, record_type=ROW + "_v2")
        with pytest.raises(JournalIntegrityError, match="unknown record_type"):
            RP._fold_record({}, unknown, 0, cancels={},
                            header_fingerprint=FP, header_mode_value="paper",
                            digests={}, holders={}, observations=[
                                R.EMPTY_SUBMISSION_OBSERVATIONS])

    def test_111_replay_refuses_crafted_field_violations(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        nxt = s.writer.next_seq
        s.close()
        good = R.serialize_submission_observation(
            obs(a, K.LOOKUP_INCONCLUSIVE)._replace(seq=nxt))
        cases = [("evidence", dict(good["evidence"], http_status=1000)),
                 ("evidence", dict(good["evidence"], broker_code=2 ** 63)),
                 ("evidence", dict(good["evidence"], http_status=True)),
                 ("evidence", dict(good["evidence"],
                                   exception_type="Foo\n")),
                 ("seq", 2 ** 63), ("prepared_seq", 10 ** 50),
                 ("observed_at", "2026-10-22T14:30:07Z")]
        original = pathlib.Path(_path(tmp_path)).read_bytes()
        for key, value in cases:
            pathlib.Path(_path(tmp_path)).write_bytes(original)
            append_raw(tmp_path, dict(good, **{key: value}))
            with pytest.raises(JournalIntegrityError):
                resume(tmp_path)
        pathlib.Path(_path(tmp_path)).write_bytes(original)
        append_raw(tmp_path, good)
        resume(tmp_path).writer.close()

    def test_112_replay_refuses_an_observation_with_wrong_provenance(
            self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        nxt = s.writer.next_seq
        s.close()
        good = R.serialize_submission_observation(
            obs(a, K.ABSENT)._replace(seq=nxt))
        other = J.account_fingerprint(PAPER, "acct-someone-else")
        append_raw(tmp_path, dict(good, account_fingerprint=other))
        with pytest.raises(JournalIntegrityError, match="fingerprint"):
            resume(tmp_path)

    def test_113_racing_observation_and_transition_appends_serialise(
            self, tmp_path):
        preps = [_prep(i) for i in range(1, 9)]
        s, durable = with_prepared(tmp_path, *preps)
        w = s.writer
        errors = []

        def observe():
            try:
                for _ in range(10):
                    for p in durable[:4]:
                        w.append_submission_observation_at_next_seq(
                            obs(p, K.LOOKUP_INCONCLUSIVE))
            except BaseException as exc:            # pragma: no cover
                errors.append(exc)

        def transition():
            try:
                for p in durable[4:]:
                    w.append_transition_at_next_seq(_tr(
                        p.client_order_id, S.PREPARED, S.AMBIGUOUS, None))
                    w.append_prepared_at_next_seq(_prep(100 + durable.index(p)))
            except BaseException as exc:            # pragma: no cover
                errors.append(exc)
        threads = [threading.Thread(target=observe),
                   threading.Thread(target=transition)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10.0)
        assert not errors and not any(t.is_alive() for t in threads)
        mine = writer_views(w)
        s.close()
        resumed = resume(tmp_path)
        assert views(resumed.result) == mine
        assert _rows(tmp_path) == 40
        resumed.writer.close()

    def test_114_adoption_without_the_new_hydration_is_refused(
            self, tmp_path):
        import os
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            with pytest.raises(MutationJournalError,
                               match="prepared_digests and submission_obs"):
                J.MutationJournalWriter._adopt(
                    path=_path(tmp_path), mode=PAPER, fingerprint=FP, fd=fd,
                    next_seq=2, submission_states={})
        finally:
            os.close(fd)

    def test_115_hydration_requires_each_intents_binding(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        s.close()
        r = resume(tmp_path)
        r.writer.close()
        import os
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            with pytest.raises(MutationJournalError, match="prepared digest"):
                J.MutationJournalWriter._adopt(
                    path=_path(tmp_path), mode=PAPER, fingerprint=FP, fd=fd,
                    next_seq=r.result.next_seq,
                    submission_states=r.result.intents,
                    prepared_digests={},
                    submission_observations=R.EMPTY_SUBMISSION_OBSERVATIONS,
                    # F17 S1 Stage 1: also required now; empty, so the
                    # binding check under test is still what refuses.
                    submission_determinations=(
                        R.EMPTY_SUBMISSION_DETERMINATIONS))
        finally:
            os.close(fd)


# ===========================================================================
# F17 S1 Stage 1 -- IDX-a: the check-only candidate HISTORY
# ===========================================================================

class TestCandidateHistory:
    """
    `SubmissionObservationState.candidates`: every non-null INCONSISTENT
    candidate ever recorded, grow-only, rebuilt by replay, hydrated into the
    writer and published only after a durable append. Never ownership, and
    no observation or transition accept/refuse rule consults it.
    """

    def test_c1_superseded_candidates_survive_replay_and_reopen(
            self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(a, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        w.append_submission_observation_at_next_seq(obs(a, K.ABSENT))
        w.append_submission_observation_at_next_seq(
            obs(b, K.INCONSISTENT_FIELDS, candidate_broker_order_id=Y))
        held = dict(w.submission_observations.candidates)
        s.close()
        assert held == {X: frozenset({a.client_order_id}),
                        Y: frozenset({b.client_order_id})}
        for _ in range(2):
            r = resume(tmp_path)
            assert dict(r.result.submission_observations.candidates) == held
            assert dict(r.writer.submission_observations.candidates) == held
            # The summary still holds only the LATEST per intent.
            assert {o.client_order_id: o.kind
                    for o in r.result.submission_observations.latest} == {
                a.client_order_id: K.ABSENT,
                b.client_order_id: K.INCONSISTENT_FIELDS}
            r.writer.close()

    def test_c2_exact_repeats_are_idempotent_and_values_grow(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        for _ in range(2):
            w.append_submission_observation_at_next_seq(
                obs(a, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        assert dict(w.submission_observations.candidates) == {
            X: frozenset({a.client_order_id})}
        w.append_submission_observation_at_next_seq(
            obs(b, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        assert dict(w.submission_observations.candidates) == {
            X: frozenset({a.client_order_id, b.client_order_id})}
        s.close()

    def test_c3_history_is_never_ownership_and_never_refuses(self, tmp_path):
        s, (a, b) = with_prepared(tmp_path, _prep(1), _prep(2))
        w = s.writer
        w.append_submission_observation_at_next_seq(
            obs(a, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        assert dict(w.submission_observations.owners) == {}
        assert dict(w.submission_observations.reservations) == {}
        # Existing rules unchanged: a later consistent read by ANOTHER intent
        # naming the same id is accepted (the candidate is check-only) ...
        w.append_submission_observation_at_next_seq(obs(b, broker=X))
        # ... and a transition by that intent to the same id as well.
        w.append_transition_at_next_seq(
            _tr(b.client_order_id, S.PREPARED, S.ACKNOWLEDGED, X))
        s.close()
        r = resume(tmp_path)
        assert dict(r.result.submission_observations.candidates) == {
            X: frozenset({a.client_order_id})}
        r.writer.close()

    def test_c4_found_kinds_add_nothing(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        for kind in FOUND_KINDS + (K.ABSENT, K.LOOKUP_INCONCLUSIVE,
                                    K.LOOKUP_PERMANENT_FAILURE):
            s.writer.append_submission_observation_at_next_seq(
                obs(a, kind, broker=X))
        assert dict(s.writer.submission_observations.candidates) == {}
        s.close()

    def test_c5_published_only_after_a_durable_append(self, tmp_path,
                                                      monkeypatch):
        s, (a,) = with_prepared(tmp_path, _prep())
        w = s.writer
        before = w.submission_observations

        def _fail(fd):
            raise OSError("injected barrier failure")
        monkeypatch.setattr(J, "_durability_barrier", _fail)
        with pytest.raises(Exception):
            w.append_submission_observation_at_next_seq(
                obs(a, K.INCONSISTENT_FIELDS, candidate_broker_order_id=X))
        assert w.state is WriterState.POISONED
        assert w.submission_observations is before
        assert dict(w.submission_observations.candidates) == {}
        monkeypatch.undo()
        s.close()

    def test_c6_journals_without_candidates_replay_unchanged(self, tmp_path):
        s, (a,) = with_prepared(tmp_path, _prep())
        s.writer.append_submission_observation_at_next_seq(obs(a))
        s.close()
        r = resume(tmp_path)
        assert dict(r.result.submission_observations.candidates) == {}
        assert R.EMPTY_SUBMISSION_OBSERVATIONS.candidates == {}
        r.writer.close()
