"""
tests/test_cancel_journal_replay.py — replaying CANCELLATION records (F17).

WHAT THIS PINS. Replay now reconstructs cancellation mutations from durable
bytes, and the single most important property is what it REFUSES to conclude:
a cancel record says what happened to the cancellation REQUEST and nothing
about the target order. `ACKNOWLEDGED` means the venue accepted the request,
never that the order is dead -- an order can sit in `pending_cancel` and still
fill. `TestTargetTerminalityFirewall` pins that no field, flag or tuple in
this layer can be read as a claim about the target.

THE SECOND PROPERTY IS FAMILY ISOLATION. Submissions and cancellations share
one journal and one sequence but must never leak into each other's map, and a
journal written before cancellations existed must replay byte-identically.

STILL NOT WRITABLE. `MutationJournalWriter` exposes only `append_prepared`
and `append_transition`, so no production path can emit these records; the
tests frame them directly. That ordering is deliberate -- replay lands before
the writer, never after.

Fully offline: journals are built in temp dirs with the real framing helpers.
No broker, no network, no production journal path.
"""
import os
import socket
import stat
import tempfile
import uuid

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.mutation_journal_replay import (
    CANCEL_RECONCILIATION_STATES,
    CancelReplayState,
    JournalIntegrityError,
)
from core.order_intent import IntentKind, encode_client_order_id, new_intent

import datetime as dt

ACCOUNT = "acct-cancel-replay-0001"
NOW = dt.datetime(2026, 9, 16, 12, 0, 0, tzinfo=dt.timezone.utc)
TRADE = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
CID_A = "11111111-2222-4333-8444-555555555555"
CID_B = "66666666-7777-4888-8999-aaaaaaaaaaaa"
TARGET_A = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
TARGET_B = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _boom(*a, **k):
        raise AssertionError("this suite must not reach the network")
    monkeypatch.setattr(socket.socket, "connect", _boom, raising=False)
    monkeypatch.setattr(socket, "create_connection", _boom, raising=False)
    yield


# ---------------------------------------------------------------------------
# Journal construction
# ---------------------------------------------------------------------------

def fingerprint(account=ACCOUNT, mode=None):
    return J.account_fingerprint(mode or J.JournalMode.PAPER, account)


def header(fp=None, mode="paper"):
    return {"journal_schema": 1, "id_schema": R.CLIENT_ORDER_ID_SCHEMA,
            "record_type": "header", "mode": mode,
            "account_fingerprint": fp if fp is not None else fingerprint(),
            "seq": J.HEADER_SEQ}


def cancel_prepared(seq, cancel_id=CID_A, target=TARGET_A, fp=None,
                    mode=None):
    return R.serialize_cancel_prepared(R.CancelPreparedRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        account_fingerprint=fp if fp is not None else fingerprint(),
        mode=mode or R.JournalMode.PAPER, created_at=NOW, seq=seq))


def cancel_transition(seq, state, prev=R.CancelJournalState.PREPARED,
                      cancel_id=CID_A, target=TARGET_A, observation=None):
    return R.serialize_cancel_transition(R.CancelTransitionRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        seq=seq, prev_state=prev, state=state, transition_at=NOW,
        last_observation=observation))


def submit_pair(seq, kind=IntentKind.ENTRY):
    intent = new_intent(TRADE, kind, 1)
    rec = R.new_prepared_record(
        intent, symbol="SPY", side=R.JournalSide.BUY,
        order_type=R.JournalOrderType.LIMIT,
        time_in_force=R.JournalTimeInForce.DAY, qty=1.0, limit_price=100.0,
        created_at=NOW, seq=seq)
    cid = encode_client_order_id(intent)
    trans = R.serialize_transition(R.new_transition_record(
        client_order_id=cid, seq=seq + 1,
        prev_state=R.JournalState.PREPARED,
        state=R.JournalState.ACKNOWLEDGED, transition_at=NOW,
        broker_order_id="b-1"))
    return R.serialize_prepared(rec), trans, cid


def build(records, account=ACCOUNT, mode=None):
    """Frame *records* into a real journal file and return its path."""
    d = tempfile.mkdtemp()
    os.chmod(d, 0o700)
    p = os.path.join(d, "journal.jsonl")
    fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        for rec in records:
            os.write(fd, J.frame_record(rec))
    finally:
        os.close(fd)
    os.chmod(p, 0o600)
    return p


def replay(records, account=ACCOUNT, mode=None):
    p = build(records)
    resumed = RP.resume_journal(path=p, mode=mode or J.JournalMode.PAPER,
                                account_id=account)
    try:
        return resumed.result
    finally:
        try:
            resumed.writer.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# R1-R5  Happy histories
# ---------------------------------------------------------------------------

class TestCancelHistories:
    def test_r1_prepared_only(self):
        res = replay([header(), cancel_prepared(2)])
        st = res.cancel_states[CID_A]
        assert isinstance(st, CancelReplayState)
        assert st.state is R.CancelJournalState.PREPARED
        assert st.target_broker_order_id == TARGET_A
        assert st.account_fingerprint == fingerprint()
        assert st.mode == "paper"
        assert (st.prepared_seq, st.last_seq, st.transition_count) == (2, 2, 0)
        assert res.cancel_reconciliation == (CID_A,)
        assert res.mutation_reconciliation_required is True

    # EVERY OUTCOME OF THE REQUEST STILL OWES THE TARGET READ. `ACKNOWLEDGED`
    # and `REJECTED` answer the DELETE, never whether the order can still
    # fill, so since the settled-cancel slice they block exactly like the
    # ambiguous outcomes. Only `TARGET_RESOLVED` -- see below -- discharges.
    @pytest.mark.parametrize("state,reconciles", [
        (R.CancelJournalState.ACKNOWLEDGED, True),
        (R.CancelJournalState.REJECTED, True),
        (R.CancelJournalState.AMBIGUOUS, True),
        (R.CancelJournalState.UNRESOLVED, True),
    ])
    def test_r2_r5_every_outcome_replays(self, state, reconciles):
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, state)])
        st = res.cancel_states[CID_A]
        assert st.state is state
        assert (st.prepared_seq, st.last_seq, st.transition_count) == (2, 3, 1)
        assert (CID_A in res.cancel_reconciliation) is reconciles
        assert res.mutation_reconciliation_required is reconciles

    def test_r23_last_observation_is_preserved(self):
        obs = R.Observation(http_status=500, broker_code=None,
                            exception_type="APIError", note=None)
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.AMBIGUOUS,
                                        observation=obs)])
        assert res.cancel_states[CID_A].last_observation == obs

    def test_r22_two_independent_cancels_stay_distinct(self):
        res = replay([header(), cancel_prepared(2),
                      cancel_prepared(3, cancel_id=CID_B, target=TARGET_B),
                      cancel_transition(4, R.CancelJournalState.ACKNOWLEDGED)])
        assert set(res.cancel_states) == {CID_A, CID_B}
        assert res.cancel_states[CID_A].state is R.CancelJournalState.ACKNOWLEDGED
        assert res.cancel_states[CID_B].state is R.CancelJournalState.PREPARED
        # Both owe the target read; the acknowledged one is not settled.
        assert res.cancel_reconciliation == (CID_A, CID_B)

        # Discharging one leaves exactly the other, keyed by cancel_id.
        res = replay([header(), cancel_prepared(2),
                      cancel_prepared(3, cancel_id=CID_B, target=TARGET_B),
                      cancel_transition(4, R.CancelJournalState.ACKNOWLEDGED),
                      cancel_transition(
                          5, R.CancelJournalState.TARGET_RESOLVED,
                          prev=R.CancelJournalState.ACKNOWLEDGED)])
        assert res.cancel_states[CID_A].state is (
            R.CancelJournalState.TARGET_RESOLVED)
        assert res.cancel_states[CID_B].state is R.CancelJournalState.PREPARED
        assert res.cancel_reconciliation == (CID_B,)

    def test_r20_two_cancel_ids_may_name_the_same_target(self):
        """
        IDENTITY IS THE cancel_id, NOT THE TARGET. One order could be the
        subject of more than one cancellation attempt over a process
        lifetime, so the target is evidence, never the key.
        """
        res = replay([header(), cancel_prepared(2),
                      cancel_prepared(3, cancel_id=CID_B, target=TARGET_A)])
        assert set(res.cancel_states) == {CID_A, CID_B}
        assert all(s.target_broker_order_id == TARGET_A
                   for s in res.cancel_states.values())


# ---------------------------------------------------------------------------
# R6-R15  Corruption
# ---------------------------------------------------------------------------

class TestCancelCorruption:
    def test_r6_transition_before_prepared(self):
        with pytest.raises(JournalIntegrityError, match="no cancel_prepared"):
            replay([header(),
                    cancel_transition(2, R.CancelJournalState.ACKNOWLEDGED)])

    def test_r7_duplicate_prepared_exact(self):
        """
        No idempotent re-PREPARE, mirroring the submit discipline: a second
        PREPARED asserts a second cancellation under one identity.
        """
        with pytest.raises(JournalIntegrityError, match="DUPLICATE"):
            replay([header(), cancel_prepared(2), cancel_prepared(3)])

    def test_r8_duplicate_prepared_conflicting_target(self):
        with pytest.raises(JournalIntegrityError, match="DUPLICATE"):
            replay([header(), cancel_prepared(2),
                    cancel_prepared(3, target=TARGET_B)])

    def test_r9_prepared_fingerprint_not_matching_header(self):
        other = J.account_fingerprint(J.JournalMode.PAPER, "someone-else")
        with pytest.raises(JournalIntegrityError, match="fingerprint"):
            replay([header(), cancel_prepared(2, fp=other)])

    def test_r11_transition_target_mismatch(self):
        with pytest.raises(JournalIntegrityError, match="immutable once"):
            replay([header(), cancel_prepared(2),
                    cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED,
                                      target=TARGET_B)])

    def test_r12_transition_prev_state_mismatch(self):
        """
        The record layer refuses an illegal PAIR; this refuses a legal pair
        in an illegal PLACE. Both are needed.
        """
        with pytest.raises(JournalIntegrityError, match="previous state"):
            replay([header(), cancel_prepared(2),
                    cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED),
                    cancel_transition(4, R.CancelJournalState.REJECTED)])

    def test_r13_repeated_transition_is_refused(self):
        with pytest.raises(JournalIntegrityError, match="previous state"):
            replay([header(), cancel_prepared(2),
                    cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED),
                    cancel_transition(4, R.CancelJournalState.ACKNOWLEDGED)])

    def test_r14_second_prepared_after_a_transition(self):
        with pytest.raises(JournalIntegrityError, match="DUPLICATE"):
            replay([header(), cancel_prepared(2),
                    cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED),
                    cancel_prepared(4)])

    def test_r15_illegal_transition_pair_never_reaches_replay(self):
        """The record layer refuses to serialize it at all."""
        with pytest.raises(R.JournalRecordError, match="legal cancellation"):
            cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED,
                              prev=R.CancelJournalState.AMBIGUOUS)

    def test_r15b_spliced_illegal_pair_fails_replay_closed(self):
        """
        L2-B REGRESSION ANCHOR. An illegal transition PAIR spliced past the
        serializer -- prepared -> acknowledged, then acknowledged -> rejected,
        with prev_state matching what replay holds -- fails replay before any
        result exists. The record layer is the guard that refuses it, which
        is why replay's own later legality check is unreachable here.
        """
        legal = cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED)
        spliced = dict(cancel_transition(
            4, R.CancelJournalState.TARGET_RESOLVED,
            prev=R.CancelJournalState.ACKNOWLEDGED))
        spliced["state"] = R.CancelJournalState.REJECTED.value
        assert R.CancelJournalState.REJECTED not in \
            R.CANCEL_LEGAL_TRANSITIONS[R.CancelJournalState.ACKNOWLEDGED]
        with pytest.raises(JournalIntegrityError,
                           match="legal cancellation transition"):
            replay([header(), cancel_prepared(2), legal, spliced])

    def test_r16_malformed_cancel_payload_fails(self):
        bad = cancel_prepared(2)
        bad["cancel_id"] = "not-a-uuid"
        with pytest.raises(JournalIntegrityError):
            replay([header(), bad])

    def test_r32_unknown_record_type_still_fails(self):
        rec = dict(cancel_prepared(2))
        rec["record_type"] = "cancel_something_else"
        with pytest.raises(JournalIntegrityError, match="unknown record_type"):
            replay([header(), rec])


# ---------------------------------------------------------------------------
# R17-R19, R31  Family isolation and compatibility
# ---------------------------------------------------------------------------

class TestFamilyIsolation:
    def test_r17_r31_submit_only_journal_is_unchanged(self):
        prep, trans, cid = submit_pair(2)
        res = replay([header(), prep, trans])
        assert set(res.intents) == {cid}
        assert res.acknowledged == (cid,)
        assert dict(res.cancel_states) == {}
        assert res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    def test_r34_empty_journal_has_empty_cancel_collection(self):
        res = replay([header()])
        assert dict(res.cancel_states) == {}
        assert res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    def test_r18_cancel_only_journal(self):
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.REJECTED)])
        assert dict(res.intents) == {}
        assert set(res.cancel_states) == {CID_A}

    def test_r19_mixed_journal_replays_both_families(self):
        """
        ONE GLOBAL SEQUENCE, TWO FAMILIES. The records interleave and the
        journal's monotonic seq covers both, which is why there is no
        separate cancel stream.
        """
        prep, trans, cid = submit_pair(2)          # seq 2, 3
        res = replay([header(), prep, trans,
                      cancel_prepared(4),
                      cancel_transition(5, R.CancelJournalState.AMBIGUOUS)])
        assert set(res.intents) == {cid}
        assert set(res.cancel_states) == {CID_A}
        assert res.acknowledged == (cid,)
        assert res.cancel_reconciliation == (CID_A,)
        assert cid not in res.cancel_states
        assert CID_A not in res.intents

    def test_r50_neither_family_is_lost_when_a_cancel_comes_first(self):
        """The other interleaving: a cancel record before the submit pair."""
        prep, trans, cid = submit_pair(3)          # seq 3, 4
        res = replay([header(), cancel_prepared(2), prep, trans,
                      cancel_transition(5, R.CancelJournalState.ACKNOWLEDGED)])
        assert len(res.intents) == 1 and len(res.cancel_states) == 1
        assert res.cancel_states[CID_A].state is (
            R.CancelJournalState.ACKNOWLEDGED)


# ---------------------------------------------------------------------------
# C1-C9  Combined reconciliation
# ---------------------------------------------------------------------------

class TestCombinedReconciliation:
    @staticmethod
    def _unresolved_submit(seq):
        """A submit PREPARED with no transition: reconciliation-required."""
        intent = new_intent(TRADE, IntentKind.MARKET_RETRY, 1)
        rec = R.new_prepared_record(
            intent, symbol="SPY", side=R.JournalSide.SELL,
            order_type=R.JournalOrderType.MARKET,
            time_in_force=R.JournalTimeInForce.DAY, qty=2.0,
            created_at=NOW, seq=seq)
        return R.serialize_prepared(rec), encode_client_order_id(intent)

    @pytest.mark.parametrize("state,required", [
        (R.CancelJournalState.PREPARED, True),
        (R.CancelJournalState.AMBIGUOUS, True),
        (R.CancelJournalState.UNRESOLVED, True),
        (R.CancelJournalState.ACKNOWLEDGED, True),
        (R.CancelJournalState.REJECTED, True),
    ])
    def test_c1_c5_submit_safe_plus_one_cancel(self, state, required):
        prep, trans, _ = submit_pair(2)
        records = [header(), prep, trans, cancel_prepared(4)]
        if state is not R.CancelJournalState.PREPARED:
            records.append(cancel_transition(5, state))
        res = replay(records)
        assert res.reconciliation == ()
        assert res.mutation_reconciliation_required is required

    @pytest.mark.parametrize("answered", [
        R.CancelJournalState.ACKNOWLEDGED, R.CancelJournalState.REJECTED])
    def test_c1b_an_answered_cancel_is_discharged_only_by_target_resolved(
            self, answered):
        """
        THE ONLY WAY OUT for an answered request is the target read. With
        a safe submit beside it, the journal is safe exactly when the
        answered cancel reached `TARGET_RESOLVED`, and not before.
        """
        prep, trans, _ = submit_pair(2)
        base = [header(), prep, trans, cancel_prepared(4),
                cancel_transition(5, answered)]
        assert replay(base).cancel_reconciliation == (CID_A,)
        res = replay(base + [cancel_transition(
            6, R.CancelJournalState.UNRESOLVED, prev=answered)])
        assert res.cancel_reconciliation == (CID_A,)
        assert res.mutation_reconciliation_required is True
        res = replay(base + [cancel_transition(
            6, R.CancelJournalState.TARGET_RESOLVED, prev=answered)])
        assert res.reconciliation == ()
        assert res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    @pytest.mark.parametrize("state", [
        R.CancelJournalState.ACKNOWLEDGED, R.CancelJournalState.REJECTED])
    def test_c6_c7_a_resolved_cancel_never_rescues_an_unresolved_submit(
            self, state):
        """
        AN OR, NEVER A VOTE. No cancel outcome can make a submit safe --
        not even a cancellation whose target was positively resolved
        after the request was answered.
        """
        prep, cid = self._unresolved_submit(2)
        res = replay([header(), prep, cancel_prepared(3),
                      cancel_transition(4, state),
                      cancel_transition(
                          5, R.CancelJournalState.TARGET_RESOLVED,
                          prev=state)])
        assert res.cancel_states[CID_A].state is (
            R.CancelJournalState.TARGET_RESOLVED)
        assert res.reconciliation == (cid,)
        assert res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is True

    def test_c8_one_unresolved_cancel_among_many_still_blocks(self):
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED),
                      cancel_transition(
                          4, R.CancelJournalState.TARGET_RESOLVED,
                          prev=R.CancelJournalState.ACKNOWLEDGED),
                      cancel_prepared(5, cancel_id=CID_B, target=TARGET_B)])
        assert res.cancel_reconciliation == (CID_B,)
        assert res.mutation_reconciliation_required is True

        # And an answered-but-unread cancel is itself one of the many.
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.REJECTED),
                      cancel_prepared(4, cancel_id=CID_B, target=TARGET_B),
                      cancel_transition(
                          5, R.CancelJournalState.TARGET_RESOLVED,
                          cancel_id=CID_B, target=TARGET_B)])
        assert res.cancel_reconciliation == (CID_A,)
        assert res.mutation_reconciliation_required is True

    def test_c9_all_resolved_cancels_drive_no_reconciliation(self):
        """
        "RESOLVED" MEANS THE TARGET, NOT THE REQUEST. Two answered
        requests are NOT resolved until each target read lands.
        """
        answered = [header(), cancel_prepared(2),
                    cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED),
                    cancel_prepared(4, cancel_id=CID_B, target=TARGET_B),
                    cancel_transition(5, R.CancelJournalState.REJECTED,
                                      cancel_id=CID_B, target=TARGET_B)]
        res = replay(answered)
        assert res.cancel_reconciliation == (CID_A, CID_B)
        assert res.mutation_reconciliation_required is True

        res = replay(answered + [
            cancel_transition(6, R.CancelJournalState.TARGET_RESOLVED,
                              prev=R.CancelJournalState.ACKNOWLEDGED),
            cancel_transition(7, R.CancelJournalState.TARGET_RESOLVED,
                              prev=R.CancelJournalState.REJECTED,
                              cancel_id=CID_B, target=TARGET_B)])
        assert res.cancel_reconciliation == ()
        assert res.mutation_reconciliation_required is False

    def test_the_reconciliation_set_is_explicit_not_derived(self):
        assert CANCEL_RECONCILIATION_STATES == frozenset({
            R.CancelJournalState.PREPARED,
            R.CancelJournalState.ACKNOWLEDGED,
            R.CancelJournalState.REJECTED,
            R.CancelJournalState.AMBIGUOUS,
            R.CancelJournalState.UNRESOLVED})
        assert R.CancelJournalState.ACKNOWLEDGED in CANCEL_RECONCILIATION_STATES
        assert R.CancelJournalState.REJECTED in CANCEL_RECONCILIATION_STATES
        assert (R.CancelJournalState.TARGET_RESOLVED
                not in CANCEL_RECONCILIATION_STATES)

        # COHERENCE: every blocking state has an earned way out, and the
        # way out is exactly the target read. A blocking state with no
        # edge to TARGET_RESOLVED would brick startup forever; a state
        # with that edge which did not block would be a discharge path
        # for debt nothing is watching.
        T = R.CANCEL_LEGAL_TRANSITIONS
        dischargeable = frozenset(
            s for s in R.CancelJournalState
            if R.CancelJournalState.TARGET_RESOLVED in T[s])
        assert dischargeable == CANCEL_RECONCILIATION_STATES

        # THE VALUE CHECK ALONE CANNOT SEE THE DEFECT, which is why the
        # SHAPE is pinned too. Since the settled-cancel slice the states
        # with outgoing edges are once again exactly these five -- so
        # rewriting this constant as a comprehension over
        # `CANCEL_LEGAL_TRANSITIONS` would produce an identical set and
        # every value assertion in this repository would stay green. It
        # would also silently re-classify the moment any later slice adds
        # an edge for another reason. The definition must therefore remain
        # a literal enumeration.
        import ast as _ast
        import pathlib as _pathlib
        tree = _ast.parse(
            _pathlib.Path("core/mutation_journal_replay.py").read_text())
        node = next(
            n for n in tree.body
            if isinstance(n, _ast.AnnAssign)
            and getattr(n.target, "id", None) == "CANCEL_RECONCILIATION_STATES")
        assert isinstance(node.value, _ast.Call)
        assert getattr(node.value.func, "id", None) == "frozenset"
        assert len(node.value.args) == 1
        arg = node.value.args[0]
        assert isinstance(arg, _ast.Set), (
            "a literal set of members, never a comprehension over the "
            "transition graph")
        assert len(arg.elts) == 5
        assert all(isinstance(e, _ast.Attribute) for e in arg.elts)
        assert all(getattr(e.value, "id", None) == "CancelJournalState"
                   for e in arg.elts)
        assert sorted(e.attr for e in arg.elts) == [
            "ACKNOWLEDGED", "AMBIGUOUS", "PREPARED", "REJECTED", "UNRESOLVED"]


# ---------------------------------------------------------------------------
# Target-terminality firewall
# ---------------------------------------------------------------------------

class TestTargetTerminalityFirewall:
    FORBIDDEN = ("target_terminal", "retry_allowed", "safe_to_retry",
                 "cancel_confirmed", "order_cancelled", "remaining_qty",
                 "filled_qty", "target_state", "terminal")

    def test_cancel_replay_state_exposes_no_target_claim(self):
        for name in self.FORBIDDEN:
            assert name not in CancelReplayState._fields, name

    def test_the_replay_result_exposes_no_cancel_target_claim(self):
        for name in self.FORBIDDEN:
            assert f"cancel_{name}" not in RP.ReplayResult._fields, name

    def test_an_acknowledged_cancel_makes_no_target_claim(self):
        res = replay([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED)])
        st = res.cancel_states[CID_A]
        assert st.state is R.CancelJournalState.ACKNOWLEDGED
        assert set(st._fields) == {
            "cancel_id", "target_broker_order_id", "account_fingerprint",
            "mode", "state", "prepared_seq", "last_seq", "transition_count",
            "last_observation"}

    def test_no_cancel_terminal_set_is_exported(self):
        for name in dir(RP):
            if "CANCEL" in name.upper() and "TERMINAL" in name.upper():
                pytest.fail(f"a cancel terminal set was exported: {name}")

    def test_replay_never_derives_resolution_from_empty_edges(self):
        """
        WAS "the cancel graph is intentionally incomplete, so `not
        cancel_legal_transitions(state)` would read AMBIGUOUS as finished."
        The reconciliation schema slice made that reasoning false --
        `AMBIGUOUS` has successors now -- and in doing so made the rule it
        defends MORE important, not less.

        THE HAZARD IS NOW DORMANT, WHICH IS WORSE THAN OBVIOUS. Under the
        current graph the states with outgoing edges happen to be exactly
        the states that owe a reconciliation, so a derivation would give
        the right answer today and a reader could "prove" the explicit
        constant redundant. It is not: the moment a later slice earns an
        edge out of `ACKNOWLEDGED`, a derived set would start classifying
        settled mutations as outstanding, and one out of a state that
        should still block would fail OPEN. (The settled-cancel slice
        since earned exactly those edges out of `ACKNOWLEDGED` and
        `REJECTED` and widened the explicit set to match, so the
        coincidence holds again -- which is the dormant case.) The
        assertion below is unchanged -- replay must never name the
        helper -- and it is the only thing standing between that
        coincidence and a refactor.
        """
        src = RP.__file__
        text = open(src).read()
        assert "cancel_legal_transitions" not in text

    def test_the_absent_and_closed_states_cannot_appear(self):
        assert not hasattr(R.CancelJournalState, "LOOKUP_REPORTED_ABSENT")
        assert not hasattr(R.CancelJournalState, "CLOSED")


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------

class TestIsolation:
    def test_r35_the_writer_appends_cancel_records_and_replay_still_cannot(
            self):
        """
        WAS "the writer still cannot append a cancel record". It can now.
        What this file must keep pinning is the OTHER direction: replay
        reconstructs from bytes and must never gain the ability to produce
        them, which is what keeps the reader an independent check on the
        writer rather than a second copy of it.
        """
        public = sorted(n for n in dir(J.MutationJournalWriter)
                        if n.startswith("append"))
        assert public == [
            "append_cancel_prepared", "append_cancel_prepared_at_next_seq",
            "append_cancel_transition", "append_cancel_transition_at_next_seq",
            # FULL D8 (SC-8): the seven D8 atomic-only appends, R-W1 template,
            # each refusing before any byte unless it carries THIS epoch.
            "append_d8_cancel_prepared_at_next_seq",
            "append_d8_cancel_transition_at_next_seq",
            "append_d8_pass_closed_at_next_seq",
            "append_d8_pass_not_run_at_next_seq",
            "append_d8_pass_opened_at_next_seq",
            "append_d8_target_admitted_at_next_seq",
            "append_d8_target_skip_at_next_seq",
            # Circuit-breaker L2-D1: ONE atomic-only liquidation PREPARED.
            "append_liquidation_outcome_at_next_seq",
            "append_liquidation_prepared_at_next_seq",
            # Circuit-breaker L2-R1: ONE atomic-only, non-resolving recovery
            # observation append. No exact-sequence twin.
            "append_liquidation_recovery_observation_at_next_seq",
            "append_prepared", "append_prepared_at_next_seq",
            # FULL D8 (SC-8): startup step 7a epoch, at most one per writer.
            "append_process_epoch_opened_at_next_seq",
            # Circuit-breaker L0: ONE atomic-only method for the risk-baseline
            # family. No exact-sequence twin, and no generic append.
            "append_risk_baseline_at_next_seq",
            # Circuit-breaker L2-B: ONE atomic-only accepted-trip append.
            "append_risk_trip_accepted_at_next_seq",
            # F17 S1 Stage 1: ONE atomic-only, check-only, non-discharging
            # submission determination append. No exact-sequence twin.
            "append_submission_determination_at_next_seq",
            # F17 Slice D: ONE atomic-only, non-resolving submission
            # observation append. No exact-sequence twin.
            "append_submission_observation_at_next_seq",
            "append_transition", "append_transition_at_next_seq"], public

        # Checked as AST import NAMES, not substrings: `serialize_cancel_*`
        # is a substring of the `deserialize_cancel_*` replay legitimately
        # imports, so a raw-text ban would fail on the correct import.
        import ast

        imported = set()
        for node in ast.walk(ast.parse(open(RP.__file__).read())):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported.update(a.name for a in node.names)
        for producing in ("serialize_cancel_prepared",
                          "serialize_cancel_transition", "serialize_prepared",
                          "serialize_transition", "frame_record"):
            assert producing not in imported, producing

    def test_r36_the_gate_reads_cancel_blockers_without_importing_replay(self):
        """
        WAS "the gate is untouched", NOW "the gate reads the cancel blockers
        but owns nothing about them". The change is the startup-gate
        correction: an unresolved cancellation replay accepts must block
        mutation eligibility, so the gate has to read that tuple.

        The guard did not weaken -- it got sharper. The gate must NOT import
        cancel replay or record types, must NOT concatenate the two identity
        domains, and must keep them in separate verdict fields.
        """
        import ast
        import core.mutation_replay_gate as gate
        text = open(gate.__file__).read()
        assert "cancel_reconciliation" in text
        assert "blocking_cancel_ids" in text
        # never merged into one heterogeneous tuple
        assert "replay.reconciliation + " not in text
        tree = ast.parse(text)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.update(f"{node.module}.{a.name}" for a in node.names)
        for forbidden in ("CancelReplayState", "CancelJournalState",
                          "CancelPreparedRecord", "CancelTransitionRecord",
                          "CANCEL_RECONCILIATION_STATES"):
            assert not any(i.endswith(forbidden) for i in imported), forbidden

    def test_r37_no_runtime_or_executor_consumes_cancel_replay(self):
        import pathlib
        import re

        def _r37_token(text, sym):
            return re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])"
                             % re.escape(sym), text) is not None
        assert _r37_token("self.cancel_reconciliation", "cancel_reconciliation")
        assert not _r37_token("d8_cancel_reconciliation",
                              "cancel_reconciliation")
        assert not _r37_token("D8CancelTransitionRecord",
                              "CancelTransitionRecord")
        root = pathlib.Path("core")
        users = []
        for f in sorted(root.glob("*.py")):
            if f.name in ("mutation_journal_replay.py",
                          "mutation_journal_record.py"):
                continue
            text = f.read_text()
            for sym in ("CancelReplayState", "CANCEL_RECONCILIATION_STATES",
                        "cancel_states", "cancel_reconciliation",
                        "CancelPreparedRecord", "CancelTransitionRecord"):
                if _r37_token(text, sym):        # identifier-exact (D8)
                    users.append((f.name, sym))
        # FOUR sanctioned consumers, each narrow and for a different
        # reason. The GATE reads only the blocker tuple, to decide
        # eligibility, and touches no cancel type. The WRITER holds the
        # record types it appends and the replay state it is hydrated from.
        # The cancellation BOUNDARY builds the two record types and nothing
        # else -- crucially it names no REPLAY symbol at all, which is what
        # keeps this test's headline invariant true: reconstructing history
        # is not something a mutation boundary does.
        #
        # THE STARTUP RECONCILER IS THE FOURTH, and it is the first module
        # that legitimately READS reconstructed cancel history -- that is
        # its entire job. It names the two replay-shaped facts it is handed
        # (`cancel_reconciliation`, `cancel_states`) and the transition
        # type it appends, and it does NOT name `CancelReplayState`,
        # `CANCEL_RECONCILIATION_STATES` or `CancelPreparedRecord`. The
        # first two matter most: it consumes the blocking tuple replay
        # already computed rather than re-deriving the blocking set, so
        # the explicit constant stays the one authority and this module
        # stays out of the replay module's importer census.
        #
        # Runtime, executor, orchestrator and everything else must still be
        # free of all of these.
        assert users == [
            ("cancel_boundary.py", "CancelPreparedRecord"),
            ("cancel_boundary.py", "CancelTransitionRecord"),
            ("cancel_reconciler.py", "cancel_states"),
            ("cancel_reconciler.py", "cancel_reconciliation"),
            ("cancel_reconciler.py", "CancelTransitionRecord"),
            ("mutation_journal.py", "cancel_states"),
            ("mutation_journal.py", "CancelPreparedRecord"),
            ("mutation_journal.py", "CancelTransitionRecord"),
            ("mutation_replay_gate.py", "cancel_reconciliation"),
            # F17 S1 Stage 1: the check-only determination pass READS
            # `replay.cancel_states` only to disclose which cancellations
            # reference a candidate. It names no other cancel symbol,
            # resolves no cancel debt and appends no cancel record.
            ("submission_determination.py", "cancel_states"),
        ], users

    def test_r37b_the_cancel_boundary_consumes_no_replay(self):
        """
        THE HALF OF `test_r37` WORTH STATING ON ITS OWN. Admitting the
        boundary to the record-symbol census above must not be mistaken for
        admitting it to replay. It reconstructs no history, hydrates no
        state and imports no replay module: it writes forward only, and
        what a cancellation's outcome eventually MEANS is reconciliation's
        question, which does not exist yet.
        """
        import ast
        import pathlib

        path = pathlib.Path("core/cancel_boundary.py")
        if not path.exists():
            return
        tree = ast.parse(path.read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
            elif isinstance(node, ast.Import):
                mods |= {a.name for a in node.names}
        for forbidden in ("core.mutation_journal_replay",
                          "core.mutation_replay_gate",
                          "core.mutation_journal"):
            assert forbidden not in mods, forbidden

        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for forbidden in ("CancelReplayState", "CANCEL_RECONCILIATION_STATES",
                          "cancel_states", "cancel_reconciliation",
                          "resume_journal", "classify_replay_eligibility"):
            assert forbidden not in (names | attrs), forbidden

    def test_r38_there_is_exactly_one_canonical_journal_mode(self):
        """
        WAS "the duplication is untouched". The duplication is now GONE, and
        this pins the state that replaced it.

        The old invariant -- two distinct classes -- was never desirable; it
        was carried as a writer-slice gate because replay only ever compares
        WIRE VALUES and so never noticed. A writer would have: the runtime
        carries the storage-layer mode, and the record layer's
        `_require_member` would have refused it with an error in which the
        type NAME matched but the class did not.

        What must hold now is the opposite and it is stronger: ONE class,
        owned by the record layer (where wire semantics live), re-exported
        under the old name so no import path moved.
        """
        import ast
        import pathlib

        # ONE object, not two that merely compare equal.
        assert J.JournalMode is R.JournalMode
        assert J.JournalMode.PAPER is R.JournalMode.PAPER
        assert J.JournalMode.LIVE is R.JournalMode.LIVE

        # The wire is untouched by the consolidation.
        assert J.JournalMode.PAPER.value == "paper"
        assert J.JournalMode.LIVE.value == "live"

        # Exactly one production definition. Since F12 S3 (owner-authorised,
        # D2) it lives in the standard-library leaf `journal_identity`, and
        # the record layer re-exports that same object (asserted below).
        defs = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            for node in ast.walk(ast.parse(f.read_text())):
                if isinstance(node, ast.ClassDef) and node.name == "JournalMode":
                    defs.append(f.name)
        assert defs == ["journal_identity.py"], defs
        import core.journal_identity as JI
        assert R.JournalMode is JI.JournalMode
        assert J.JournalMode is JI.JournalMode

        # The old public path still resolves, and to the same object.
        from core.mutation_journal import JournalMode as ViaStorage
        assert ViaStorage is R.JournalMode
        assert "JournalMode" in J.__all__

        # Replay still introduces no alternate or shadowing definition of
        # its own -- it imports the one canonical class like everyone else.
        text = open(RP.__file__).read()
        assert "class JournalMode" not in text
        assert RP.JournalMode is R.JournalMode

    def test_r39_r42_replay_consumes_no_broker_lookup(self):
        text = open(RP.__file__).read()
        # THE SYMBOLS, NOT THE WORD. An earlier form banned the bare string
        # "ABSENT" and tripped on this module's own prose explaining why
        # ACKNOWLEDGED and REJECTED are absent from the reconciliation set.
        for token in ("lookup_order_by_broker_order_id", "OrderLookupOutcome",
                      "LOOKUP_REPORTED_ABSENT", "alpaca_client", "alpaca."):
            assert token not in text, token


class TestHeaderModeCrossCheck:
    """
    THE MODE HALF OF THE PROVENANCE CROSS-CHECK, which the fingerprint tests
    do not cover. Found by the slice's own sensitivity campaign: deleting the
    mode comparison left every other test green, because every other journal
    here is PAPER and the record type only permits PAPER. The mismatch is
    only reachable from a LIVE journal, so that is what this builds.

    COMPARED BY WIRE VALUE. `JournalMode` exists as two distinct classes --
    storage layer and record layer -- so replay compares `.value` strings and
    never needs the two to meet. That is why this slice leaves the
    duplication alone.
    """

    def test_a_paper_cancel_record_is_refused_inside_a_live_journal(self):
        """
        The record carries the LIVE journal's OWN fingerprint, so the
        fingerprint check passes and the MODE check is what refuses. The two
        guards are independent and ordered; this isolates the second.
        """
        live_fp = J.account_fingerprint(J.JournalMode.LIVE, ACCOUNT)
        records = [header(fp=live_fp, mode="live"),
                   cancel_prepared(2, fp=live_fp)]
        p = build(records)
        with pytest.raises(JournalIntegrityError, match="claims mode"):
            RP.resume_journal(path=p, mode=J.JournalMode.LIVE,
                              account_id=ACCOUNT)

    def test_a_mismatched_fingerprint_is_caught_before_the_mode_check(self):
        """Both guards fire; the fingerprint one is first."""
        live_fp = J.account_fingerprint(J.JournalMode.LIVE, ACCOUNT)
        p = build([header(fp=live_fp, mode="live"), cancel_prepared(2)])
        with pytest.raises(JournalIntegrityError, match="fingerprint"):
            RP.resume_journal(path=p, mode=J.JournalMode.LIVE,
                              account_id=ACCOUNT)

    def test_a_paper_cancel_record_is_accepted_inside_a_paper_journal(self):
        res = replay([header(), cancel_prepared(2)])
        assert res.cancel_states[CID_A].mode == "paper"

    def test_replay_compares_mode_by_wire_value_not_enum_identity(self):
        import ast
        text = open(RP.__file__).read()
        assert "header_mode_value" in text
        assert "record.mode.value != header_mode_value" in text
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if (isinstance(node, ast.ImportFrom)
                    and node.module == "core.mutation_journal_record"):
                assert "JournalMode" not in {a.name for a in node.names}
