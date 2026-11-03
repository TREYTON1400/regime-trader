"""
tests/test_mutation_journal_submission_integrity.py -- F17 Slice A.

The journal writer must refuse, BEFORE ANY BYTE, every submission record the
replay layer would refuse to fold -- because replay never repairs, and one
such record makes the whole journal unreadable:

  * a PREPARED replay's deserializer rejects, or a second PREPARED for an
    identity this journal already holds;
  * a transition whose edge is illegal (including any edge out of a
    terminal state, any self-edge, ACKNOWLEDGED without a broker id);
  * a transition for an identity with no PREPARED;
  * a transition whose `prev_state` is not the intent's current state;
  * a transition that changes a broker order id once known.

A refused append writes nothing, consumes no sequence, leaves tracked state
unchanged and leaves the writer READY. Tracked state advances only after the
durable append returned; a durability failure still poisons the writer. A
writer adopted by `resume_journal` is hydrated from the verified replay.

Every supported submission append surface is exercised -- the exact-sequence
pair and the journal-assigned-sequence pair -- with real writers, real
replay and journals under `tmp_path` only.
"""
import datetime as dt
import os
import socket
import threading
from collections import deque

import pytest

import core.mutation_journal as mj
import core.mutation_journal_record as R
from core.mutation_journal import (
    JournalDurabilityError,
    JournalLockError,
    JournalMode,
    JournalPoisonedError,
    MutationJournalError,
    MutationJournalWriter,
    WriterState,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    LEGAL_TRANSITIONS,
    SEQ_UNASSIGNED,
    JournalOrderType,
    JournalRecordError,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    TransitionRecord,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_replay import resume_journal
from core.order_intent import IntentKind, encode_client_order_id, new_intent

ACCOUNT = "7b2f1e04-9a1c-4c1f-8a3e-5d9b2c6f1a77"
TRADE = "81753ae0-5dbc-4db3-97f9-1769a59f0b61"
T0 = dt.datetime(2026, 10, 22, 14, 30, tzinfo=dt.timezone.utc)
CANCEL_ID = "0f6b8d2e-3c41-4a7e-9b55-2d8e1f4a6c90"
CANCEL_TARGET = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"

S = JournalState


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    yield


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _path(tmp_path):
    return str(tmp_path / "mj" / "paper" / "journal.jsonl")


def _writer(tmp_path):
    return MutationJournalWriter.create(
        mode=JournalMode.PAPER, account_id=ACCOUNT, base=str(tmp_path),
        path=_path(tmp_path))


def _resume(tmp_path):
    return resume_journal(mode=JournalMode.PAPER, account_id=ACCOUNT,
                          base=str(tmp_path), path=_path(tmp_path))


def _prep(ordinal=1, kind=IntentKind.ENTRY, seq=SEQ_UNASSIGNED):
    return new_prepared_record(
        new_intent(TRADE, kind, ordinal), symbol="SPY", side=JournalSide.BUY,
        order_type=JournalOrderType.LIMIT,
        time_in_force=JournalTimeInForce.DAY, created_at=T0, seq=seq,
        qty=1.0, limit_price=100.0)


def _tr(cid, prev, state, broker=None, seq=SEQ_UNASSIGNED):
    """A transition built WITHOUT `new_transition_record`'s checks, so the
    writer -- not the constructor -- is what is being tested."""
    return TransitionRecord(
        journal_schema=JOURNAL_SCHEMA, client_order_id=cid, seq=seq,
        prev_state=prev, state=state, transition_at=T0,
        broker_order_id=broker, last_observation=None)


def _broker_for(state):
    return "broker-1" if state is S.ACKNOWLEDGED else None


#: Both supported submission append surfaces, as (prepared, transition).
def _exact_prepared(w, rec):
    rec = rec._replace(seq=w.next_seq)
    w.append_prepared(rec)
    return rec


def _exact_transition(w, rec):
    rec = rec._replace(seq=w.next_seq)
    w.append_transition(rec)
    return rec


def _atomic_prepared(w, rec):
    return w.append_prepared_at_next_seq(rec)


def _atomic_transition(w, rec):
    return w.append_transition_at_next_seq(rec)


FORMS = {
    "exact": (_exact_prepared, _exact_transition),
    "atomic": (_atomic_prepared, _atomic_transition),
}
FORM_IDS = sorted(FORMS)


def _untouched(w):
    """Everything a refusal must leave exactly as it was."""
    with open(w.path, "rb") as fh:
        data = fh.read()
    return (data, w.next_seq, w.state, dict(w._submission_states))


def _path_to(target):
    """Shortest list of states from PREPARED to *target* in the graph."""
    seen = {S.PREPARED: [S.PREPARED]}
    queue = deque([S.PREPARED])
    while queue:
        cur = queue.popleft()
        for nxt in LEGAL_TRANSITIONS[cur]:
            if nxt not in seen:
                seen[nxt] = seen[cur] + [nxt]
                queue.append(nxt)
    return seen[target]


def _walk(w, form, cid, states):
    """Append the transitions that take *cid* along *states*."""
    _, add_tr = FORMS[form]
    broker = None
    for prev, nxt in zip(states, states[1:]):
        if nxt is S.ACKNOWLEDGED:
            broker = "broker-1"
        add_tr(w, _tr(cid, prev, nxt,
                      broker=broker if nxt in (S.ACKNOWLEDGED, S.CLOSED)
                      else None))


def _replayed_states(tmp_path):
    resumed = _resume(tmp_path)
    try:
        return ({cid: (s.state, s.broker_order_id)
                 for cid, s in resumed.result.intents.items()},
                {cid: (s.state, s.broker_order_id)
                 for cid, s in resumed.writer._submission_states.items()})
    finally:
        resumed.writer.close()


ALL_EDGES = sorted(((a, b) for a, onward in LEGAL_TRANSITIONS.items()
                    for b in onward), key=lambda e: (e[0].value, e[1].value))
ILLEGAL_EDGES = sorted(((a, b) for a in S for b in S
                        if b not in LEGAL_TRANSITIONS[a]),
                       key=lambda e: (e[0].value, e[1].value))


# ===========================================================================
# 1. Legal behaviour is preserved
# ===========================================================================

class TestLegalAppendsStillWork:

    @pytest.mark.parametrize("form", FORM_IDS)
    @pytest.mark.parametrize("outcome", [S.ACKNOWLEDGED, S.REJECTED,
                                         S.AMBIGUOUS])
    def test_01_boundary_outcomes(self, tmp_path, form, outcome):
        """The submission boundary's three outcomes from PREPARED."""
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        p = add_prep(w, _prep())
        add_tr(w, _tr(p.client_order_id, S.PREPARED, outcome,
                      broker=_broker_for(outcome)))
        assert w._submission_states[p.client_order_id].state is outcome
        assert w.state is WriterState.READY
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[p.client_order_id][0] is outcome
        assert adopted == replayed

    @pytest.mark.parametrize("form", FORM_IDS)
    @pytest.mark.parametrize("edge", ALL_EDGES,
                             ids=lambda e: f"{e[0].value}->{e[1].value}")
    def test_02_every_legal_edge_is_still_writable(self, tmp_path, form,
                                                   edge):
        """Every edge of the existing graph, reached by its shortest path."""
        a, b = edge
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        p = add_prep(w, _prep())
        cid = p.client_order_id
        _walk(w, form, cid, _path_to(a))
        broker = "broker-1" if (b in (S.ACKNOWLEDGED, S.CLOSED)) else None
        add_tr(w, _tr(cid, a, b, broker=broker))
        assert w._submission_states[cid].state is b
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid][0] is b
        assert adopted == replayed

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_03_broker_id_carries_forward_like_replay(self, tmp_path, form):
        """CLOSED may omit the id; the known id is kept, as replay keeps it."""
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id
        add_tr(w, _tr(cid, S.PREPARED, S.ACKNOWLEDGED, broker="broker-9"))
        add_tr(w, _tr(cid, S.ACKNOWLEDGED, S.CLOSED, broker=None))
        assert w._submission_states[cid] == (S.CLOSED, "broker-9")
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid] == (S.CLOSED, "broker-9") == adopted[cid]


# ===========================================================================
# 2. Refusals write nothing and change nothing
# ===========================================================================

class TestRefusalsBeforeAnyByte:

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_10_forged_or_stale_predecessor(self, tmp_path, form):
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id
        add_tr(w, _tr(cid, S.PREPARED, S.AMBIGUOUS))
        before = _untouched(w)
        # Legal edges in the graph, but not from where the intent stands.
        for prev, nxt, broker in [
                (S.PREPARED, S.ACKNOWLEDGED, "b-1"),     # stale
                (S.PREPARED, S.UNRESOLVED, None),        # stale
                (S.UNRESOLVED, S.ACKNOWLEDGED, "b-1"),   # forged
                (S.LOOKUP_REPORTED_ABSENT, S.ACKNOWLEDGED, "b-1")]:
            with pytest.raises(MutationJournalError, match="previous state"):
                add_tr(w, _tr(cid, prev, nxt, broker=broker))
            assert _untouched(w) == before
        # The true predecessor still works afterwards.
        add_tr(w, _tr(cid, S.AMBIGUOUS, S.UNRESOLVED))
        w.close()
        replayed, _ = _replayed_states(tmp_path)
        assert replayed[cid][0] is S.UNRESOLVED

    @pytest.mark.parametrize("form", FORM_IDS)
    @pytest.mark.parametrize("edge", ILLEGAL_EDGES,
                             ids=lambda e: f"{e[0].value}->{e[1].value}")
    def test_11_illegal_edges_from_the_true_state(self, tmp_path, form, edge):
        """Illegal edge whose prev_state IS current: refused by legality."""
        a, b = edge
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id
        _walk(w, form, cid, _path_to(a))
        before = _untouched(w)
        with pytest.raises((JournalRecordError, MutationJournalError)):
            add_tr(w, _tr(cid, a, b, broker="b-1"))
        assert _untouched(w) == before
        assert w.state is WriterState.READY
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid][0] is a and adopted == replayed

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_12_acknowledged_requires_broker_id(self, tmp_path, form):
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id
        before = _untouched(w)
        with pytest.raises(JournalRecordError):
            add_tr(w, _tr(cid, S.PREPARED, S.ACKNOWLEDGED, broker=None))
        assert _untouched(w) == before

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_13_unknown_intent(self, tmp_path, form):
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        add_prep(w, _prep(ordinal=1))
        before = _untouched(w)
        stranger = encode_client_order_id(new_intent(TRADE, IntentKind.ENTRY,
                                                     2))
        with pytest.raises(MutationJournalError, match="no PREPARED"):
            add_tr(w, _tr(stranger, S.PREPARED, S.AMBIGUOUS))
        assert _untouched(w) == before

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_14_duplicate_prepared(self, tmp_path, form):
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id
        before = _untouched(w)
        with pytest.raises(MutationJournalError, match="already recorded"):
            add_prep(w, _prep())
        assert _untouched(w) == before
        # Duplicate refused whatever state the intent has reached.
        add_tr(w, _tr(cid, S.PREPARED, S.REJECTED))
        with pytest.raises(MutationJournalError, match="already recorded"):
            add_prep(w, _prep())
        w.close()
        replayed, _ = _replayed_states(tmp_path)
        assert list(replayed) == [cid]

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_15_cross_intent_substitution(self, tmp_path, form):
        """One intent's state or broker id can never be claimed for another."""
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        a = add_prep(w, _prep(ordinal=1)).client_order_id
        b = add_prep(w, _prep(ordinal=2)).client_order_id
        add_tr(w, _tr(a, S.PREPARED, S.ACKNOWLEDGED, broker="broker-A"))
        before = _untouched(w)
        with pytest.raises(MutationJournalError, match="previous state"):
            add_tr(w, _tr(b, S.ACKNOWLEDGED, S.CLOSED, broker="broker-A"))
        with pytest.raises(MutationJournalError, match="previous state"):
            add_tr(w, _tr(a, S.PREPARED, S.AMBIGUOUS))
        with pytest.raises(MutationJournalError, match="immutable"):
            add_tr(w, _tr(a, S.ACKNOWLEDGED, S.CLOSED, broker="broker-B"))
        assert _untouched(w) == before
        add_tr(w, _tr(a, S.ACKNOWLEDGED, S.CLOSED, broker="broker-A"))
        add_tr(w, _tr(b, S.PREPARED, S.AMBIGUOUS))
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed == adopted
        assert replayed[a] == (S.CLOSED, "broker-A")
        assert replayed[b] == (S.AMBIGUOUS, None)

    def test_16_malformed_prepared_is_refused_by_replays_own_rules(
            self, tmp_path):
        """A PREPARED replay's deserializer rejects never reaches the file."""
        w = _writer(tmp_path)
        bad = _prep(seq=w.next_seq)._replace(limit_price=None)  # LIMIT, no px
        before = _untouched(w)
        with pytest.raises(JournalRecordError):
            w.append_prepared(bad)
        with pytest.raises(JournalRecordError):
            w.append_prepared_at_next_seq(bad)
        assert _untouched(w) == before

    def test_17_refusal_does_not_poison_and_seq_is_reusable(self, tmp_path):
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        seq = w.next_seq
        with pytest.raises(MutationJournalError):
            w.append_transition(_tr(cid, S.AMBIGUOUS, S.UNRESOLVED, seq=seq))
        assert w.state is WriterState.READY and w.next_seq == seq
        w.append_transition(_tr(cid, S.PREPARED, S.AMBIGUOUS, seq=seq))
        assert w.next_seq == seq + 1
        w.close()

    def test_18_exact_form_still_refuses_a_stale_sequence(self, tmp_path):
        """The existing sequence check is unchanged and still non-poisoning."""
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        before = _untouched(w)
        with pytest.raises(MutationJournalError, match="next sequence"):
            w.append_transition(_tr(cid, S.PREPARED, S.AMBIGUOUS,
                                    seq=w.next_seq + 5))
        assert _untouched(w) == before


# ===========================================================================
# 3. Adoption hydrates from verified replay
# ===========================================================================

class TestAdoptionHydration:

    def _mixed_journal(self, tmp_path):
        w = _writer(tmp_path)
        ids = {}
        for ordinal, final in [(1, S.PREPARED), (2, S.AMBIGUOUS),
                               (3, S.UNRESOLVED),
                               (4, S.LOOKUP_REPORTED_ABSENT),
                               (5, S.ACKNOWLEDGED), (6, S.REJECTED),
                               (7, S.CLOSED)]:
            cid = w.append_prepared_at_next_seq(
                _prep(ordinal=ordinal)).client_order_id
            _walk(w, "atomic", cid, _path_to(final))
            ids[final] = cid
        w.close()
        return ids

    def test_20_adopted_state_equals_replayed_state(self, tmp_path):
        ids = self._mixed_journal(tmp_path)
        replayed, adopted = _replayed_states(tmp_path)
        assert adopted == replayed
        for state, cid in ids.items():
            assert adopted[cid][0] is state

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_21_adopted_writer_enforces_predecessors(self, tmp_path, form):
        ids = self._mixed_journal(tmp_path)
        add_prep, add_tr = FORMS[form]
        resumed = _resume(tmp_path)
        w = resumed.writer
        try:
            before = _untouched(w)
            with pytest.raises(MutationJournalError, match="previous state"):
                add_tr(w, _tr(ids[S.AMBIGUOUS], S.PREPARED, S.UNRESOLVED))
            with pytest.raises(MutationJournalError, match="already recorded"):
                add_prep(w, _prep(ordinal=5))
            with pytest.raises((JournalRecordError, MutationJournalError)):
                add_tr(w, _tr(ids[S.CLOSED], S.CLOSED, S.ACKNOWLEDGED,
                              broker="broker-1"))
            assert _untouched(w) == before
            add_tr(w, _tr(ids[S.LOOKUP_REPORTED_ABSENT],
                          S.LOOKUP_REPORTED_ABSENT, S.ACKNOWLEDGED,
                          broker="broker-7"))
            add_tr(w, _tr(ids[S.ACKNOWLEDGED], S.ACKNOWLEDGED, S.CLOSED))
        finally:
            w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert adopted == replayed
        assert replayed[ids[S.LOOKUP_REPORTED_ABSENT]] == (S.ACKNOWLEDGED,
                                                          "broker-7")

    def test_22_adopt_requires_explicit_submission_states(self, tmp_path):
        """No silent default: adoption without them is refused."""
        w = _writer(tmp_path)
        w.close()
        with pytest.raises(MutationJournalError, match="submission_states"):
            MutationJournalWriter._adopt(
                path=_path(tmp_path), mode=JournalMode.PAPER,
                fingerprint="0" * 32, fd=os.open(os.devnull, os.O_RDONLY),
                next_seq=2)

    def test_23_hydration_refuses_a_non_member_state(self, tmp_path):
        class _Bogus:
            state = "acknowledged"          # a string, not a JournalState
            broker_order_id = None
        fd = os.open(os.devnull, os.O_RDONLY)
        try:
            with pytest.raises(MutationJournalError, match="JournalState"):
                MutationJournalWriter._adopt(
                    path=_path(tmp_path), mode=JournalMode.PAPER,
                    fingerprint="0" * 32, fd=fd, next_seq=2,
                    submission_states={"x": _Bogus()},
                    # F17 Slice D: also required now; empty, so the state
                    # check under test is still what refuses.
                    prepared_digests={},
                    submission_observations=R.EMPTY_SUBMISSION_OBSERVATIONS,
                    # F17 S1 Stage 1: also required now; empty, so the state
                    # check under test is still what refuses.
                    submission_determinations=(
                        R.EMPTY_SUBMISSION_DETERMINATIONS))
        finally:
            os.close(fd)

    def test_24_repeated_reopen_cycles_never_desynchronise(self, tmp_path):
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        w.close()
        for prev, nxt, broker in [(S.PREPARED, S.AMBIGUOUS, None),
                                  (S.AMBIGUOUS, S.UNRESOLVED, None),
                                  (S.UNRESOLVED, S.LOOKUP_REPORTED_ABSENT,
                                   None),
                                  (S.LOOKUP_REPORTED_ABSENT, S.ACKNOWLEDGED,
                                   "broker-1"),
                                  (S.ACKNOWLEDGED, S.CLOSED, None)]:
            resumed = _resume(tmp_path)
            try:
                assert resumed.writer._submission_states[cid].state is prev
                # A legal edge in the graph, claimed from the wrong state.
                stale = (_tr(cid, S.AMBIGUOUS, S.UNRESOLVED)
                         if prev is S.PREPARED
                         else _tr(cid, S.PREPARED, S.UNRESOLVED))
                with pytest.raises(MutationJournalError,
                                   match="previous state"):
                    resumed.writer.append_transition_at_next_seq(stale)
                resumed.writer.append_transition_at_next_seq(
                    _tr(cid, prev, nxt, broker=broker))
            finally:
                resumed.writer.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid] == adopted[cid] == (S.CLOSED, "broker-1")


# ===========================================================================
# 4. Durability failures: poisoning preserved, state never runs ahead
# ===========================================================================

class TestDurabilityFailure:

    @pytest.mark.parametrize("form", FORM_IDS)
    def test_30_barrier_failure_poisons_and_state_does_not_advance(
            self, tmp_path, form, monkeypatch):
        add_prep, add_tr = FORMS[form]
        w = _writer(tmp_path)
        cid = add_prep(w, _prep()).client_order_id

        def _boom(fd):
            raise JournalDurabilityError("injected barrier failure")
        monkeypatch.setattr(mj, "_durability_barrier", _boom)
        with pytest.raises(JournalDurabilityError):
            add_tr(w, _tr(cid, S.PREPARED, S.AMBIGUOUS))
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        assert w._submission_states[cid].state is S.PREPARED
        with pytest.raises(JournalPoisonedError):
            add_tr(w, _tr(cid, S.PREPARED, S.AMBIGUOUS))
        with pytest.raises(JournalPoisonedError):
            add_prep(w, _prep(ordinal=2))
        w.close()
        # The bytes reached the file before the barrier failed, so a fresh
        # replay sees them -- and a fresh writer is hydrated to match.
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid][0] is S.AMBIGUOUS and adopted == replayed

    def test_31_write_failure_before_bytes(self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id

        def _boom(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(MutationJournalWriter, "_write_all",
                            staticmethod(_boom))
        with pytest.raises(OSError):
            w.append_transition_at_next_seq(_tr(cid, S.PREPARED,
                                                S.ACKNOWLEDGED, broker="b"))
        monkeypatch.undo()
        assert w.state is WriterState.POISONED
        assert w._submission_states[cid].state is S.PREPARED
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid][0] is S.PREPARED and adopted == replayed

    def test_32_failed_prepared_is_not_published(self, tmp_path,
                                                 monkeypatch):
        w = _writer(tmp_path)

        def _boom(fd, data):
            raise OSError("injected write failure")
        monkeypatch.setattr(MutationJournalWriter, "_write_all",
                            staticmethod(_boom))
        with pytest.raises(OSError):
            w.append_prepared_at_next_seq(_prep())
        monkeypatch.undo()
        assert w._submission_states == {}
        assert w.state is WriterState.POISONED
        w.close()


# ===========================================================================
# 5. Mixed families, concurrency and ownership
# ===========================================================================

class TestMixedConcurrencyOwnership:

    def test_40_mixed_submission_and_cancel_records(self, tmp_path):
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        w.append_cancel_prepared_at_next_seq(R.CancelPreparedRecord(
            journal_schema=1, cancel_id=CANCEL_ID,
            target_broker_order_id=CANCEL_TARGET,
            account_fingerprint=w.fingerprint, mode=JournalMode.PAPER,
            created_at=T0, seq=SEQ_UNASSIGNED))
        w.append_transition_at_next_seq(_tr(cid, S.PREPARED, S.AMBIGUOUS))
        w.append_cancel_transition_at_next_seq(R.CancelTransitionRecord(
            journal_schema=1, cancel_id=CANCEL_ID,
            target_broker_order_id=CANCEL_TARGET, seq=SEQ_UNASSIGNED,
            prev_state=R.CancelJournalState.PREPARED,
            state=R.CancelJournalState.AMBIGUOUS, transition_at=T0,
            last_observation=None))
        # The two families' identities never stand in for each other.
        with pytest.raises(MutationJournalError, match="no PREPARED"):
            w.append_transition_at_next_seq(_tr(CANCEL_ID, S.PREPARED,
                                                S.AMBIGUOUS))
        w.close()
        resumed = _resume(tmp_path)
        try:
            assert resumed.result.intents[cid].state is S.AMBIGUOUS
            assert (resumed.result.cancel_states[CANCEL_ID].state
                    is R.CancelJournalState.AMBIGUOUS)
            assert resumed.writer._submission_states[cid].state is S.AMBIGUOUS
            assert (resumed.writer._cancel_states[CANCEL_ID].state
                    is R.CancelJournalState.AMBIGUOUS)
        finally:
            resumed.writer.close()

    def test_41_racing_duplicate_prepared_exactly_one_wins(self, tmp_path):
        w = _writer(tmp_path)
        barrier = threading.Barrier(8)
        results = []

        def _go():
            barrier.wait()
            try:
                w.append_prepared_at_next_seq(_prep())
                results.append("ok")
            except MutationJournalError:
                results.append("refused")
        threads = [threading.Thread(target=_go) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(results) == ["ok"] + ["refused"] * 7
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert len(replayed) == 1 and adopted == replayed

    def test_42_racing_transitions_from_one_state(self, tmp_path):
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        barrier = threading.Barrier(6)
        results = []

        def _go(state, broker):
            barrier.wait()
            try:
                w.append_transition_at_next_seq(
                    _tr(cid, S.PREPARED, state, broker=broker))
                results.append(state)
            except MutationJournalError:
                results.append("refused")
        targets = [(S.ACKNOWLEDGED, "b-1"), (S.REJECTED, None),
                   (S.AMBIGUOUS, None)] * 2
        threads = [threading.Thread(target=_go, args=a) for a in targets]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        winners = [r for r in results if r != "refused"]
        assert len(winners) == 1 and results.count("refused") == 5
        w.close()
        replayed, adopted = _replayed_states(tmp_path)
        assert replayed[cid][0] is winners[0] and adopted == replayed

    def test_43_lock_still_excludes_a_second_owner(self, tmp_path):
        w = _writer(tmp_path)
        w.append_prepared_at_next_seq(_prep())
        try:
            with pytest.raises(JournalLockError):
                _resume(tmp_path)
        finally:
            w.close()
        _resume(tmp_path).writer.close()

    def test_44_new_journal_starts_with_no_intents(self, tmp_path):
        w = _writer(tmp_path)
        try:
            assert w._submission_states == {}
            with pytest.raises(MutationJournalError, match="no PREPARED"):
                w.append_transition_at_next_seq(
                    _tr(encode_client_order_id(new_intent(
                        TRADE, IntentKind.ENTRY, 1)), S.PREPARED,
                        S.AMBIGUOUS))
        finally:
            w.close()

    def test_45_constructor_built_transition_still_accepted(self, tmp_path):
        """A record from `new_transition_record` -- the production builder --
        takes the same path."""
        w = _writer(tmp_path)
        cid = w.append_prepared_at_next_seq(_prep()).client_order_id
        w.append_transition_at_next_seq(new_transition_record(
            client_order_id=cid, seq=SEQ_UNASSIGNED,
            prev_state=S.PREPARED, state=S.ACKNOWLEDGED, transition_at=T0,
            broker_order_id="broker-1"))
        w.close()
        replayed, _ = _replayed_states(tmp_path)
        assert replayed[cid] == (S.ACKNOWLEDGED, "broker-1")
