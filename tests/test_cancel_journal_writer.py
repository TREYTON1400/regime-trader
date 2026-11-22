"""
tests/test_cancel_journal_writer.py -- durable cancellation append.

WHY A SEPARATE FILE. `tests/test_mutation_journal.py` is scoped by its own
docstring to the writer that "cannot READ a journal", and it is already 1684
lines. The cancellation append cannot be tested within that scope: its
central property is that a journal written, closed, resumed and appended to
again replays correctly, which needs `resume_journal`. Mixing a replay
dependency into a suite that deliberately has none would blur what each file
proves, so the restart-shaped tests live here with the rest of the cancel
writer's contract.

WHAT THIS PINS. The writer may append cancellation records, and may not
append ones this build could not read back:

    the record layer proves a record is well-formed and claims PAPER
    the WRITER proves the claim matches THIS open journal, and that the
        cancellation's story so far permits what is being appended
    replay independently re-verifies the persisted bytes

Neither layer trusts the other, and the middle column is what is new.

NO BROKER, ANYWHERE. Nothing here imports a client, opens a socket, or names
an order at a venue. A cancellation record says what this process committed
to; performing it is a layer that does not exist yet.

Offline and deterministic: every journal is written under pytest's `tmp_path`.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.order_intent import IntentKind, encode_client_order_id, new_intent

ACCOUNT = "acct-cancel-writer-0001"
OTHER_ACCOUNT = "acct-cancel-writer-0002"
NOW = dt.datetime(2026, 9, 17, 12, 0, 0, tzinfo=dt.timezone.utc)
TRADE = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"

CID_A = "11111111-2222-4333-8444-555555555555"
CID_B = "66666666-7777-4888-8999-aaaaaaaaaaaa"
TARGET_A = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
TARGET_B = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"

CS = R.CancelJournalState


# ---------------------------------------------------------------------------
# Fixtures and builders
# ---------------------------------------------------------------------------

def _journal_dir(tmp_path, name="j"):
    d = tmp_path / name
    d.mkdir()
    os.chmod(d, 0o700)
    return str(d)


@pytest.fixture
def paper(tmp_path):
    """A CREATED PAPER journal and its writer."""
    d = _journal_dir(tmp_path)
    w = J.MutationJournalWriter.create(
        mode=J.JournalMode.PAPER, account_id=ACCOUNT,
        path=os.path.join(d, "journal.jsonl"), base=d)
    try:
        yield w
    finally:
        w.close()


@pytest.fixture
def live(tmp_path):
    d = _journal_dir(tmp_path, "live")
    w = J.MutationJournalWriter.create(
        mode=J.JournalMode.LIVE, account_id=ACCOUNT,
        path=os.path.join(d, "journal.jsonl"), base=d)
    try:
        yield w
    finally:
        w.close()


def prepared(writer, *, cancel_id=CID_A, target=TARGET_A, mode=None,
             fingerprint=None, seq=None):
    return R.CancelPreparedRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        account_fingerprint=writer.fingerprint if fingerprint is None
        else fingerprint,
        mode=J.JournalMode.PAPER if mode is None else mode,
        created_at=NOW, seq=writer.next_seq if seq is None else seq)


def transition(writer, state, *, cancel_id=CID_A, target=TARGET_A,
               prev=CS.PREPARED, seq=None):
    return R.CancelTransitionRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        seq=writer.next_seq if seq is None else seq, prev_state=prev,
        state=state, transition_at=NOW, last_observation=None)


def submit_prepared(writer):
    intent = new_intent(TRADE, IntentKind.ENTRY, 1)
    writer.append_prepared(R.new_prepared_record(
        intent, symbol="SPY", side=R.JournalSide.BUY,
        order_type=R.JournalOrderType.LIMIT,
        time_in_force=R.JournalTimeInForce.DAY, qty=1.0, limit_price=100.0,
        created_at=NOW, seq=writer.next_seq))
    return encode_client_order_id(intent)


def untouched(writer):
    """Everything a refusal must leave exactly as it was."""
    return (os.path.getsize(writer.path), writer.next_seq, writer.state,
            dict(writer._cancel_states))


def payloads(path):
    return [json.loads(line)["payload"]
            for line in open(path).read().strip().splitlines()]


# ---------------------------------------------------------------------------
# CW1-CW10  Journal context
# ---------------------------------------------------------------------------

class TestJournalContext:
    def test_cw1_paper_prepared_succeeds(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        recs = payloads(paper.path)
        assert recs[-1]["record_type"] == "cancel_prepared"
        assert recs[-1]["cancel_id"] == CID_A
        assert recs[-1]["mode"] == "paper"

    def test_cw2_live_journal_refuses_before_any_byte(self, live):
        """
        The record layer refuses a LIVE cancellation record outright, so this
        drives the case only the WRITER can catch: a record that correctly
        claims PAPER, handed to a journal that is not the PAPER one.
        """
        before = untouched(live)
        with pytest.raises(J.MutationJournalError) as exc:
            live.append_cancel_prepared(
                prepared(live, mode=J.JournalMode.PAPER))
        assert "live" in str(exc.value) and "paper" in str(exc.value)
        assert untouched(live) == before

    def test_cw3_fingerprint_mismatch_refused_before_any_byte(self, paper):
        foreign = J.account_fingerprint(J.JournalMode.PAPER, OTHER_ACCOUNT)
        assert foreign != paper.fingerprint
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_prepared(prepared(paper, fingerprint=foreign))
        assert "fingerprint" in str(exc.value)
        assert untouched(paper) == before

    def test_cw4_correct_fingerprint_is_accepted(self, paper):
        paper.append_cancel_prepared(
            prepared(paper, fingerprint=paper.fingerprint))
        assert payloads(paper.path)[-1]["account_fingerprint"] == \
            paper.fingerprint

    def test_cw5_mode_is_compared_by_identity_not_value(self, paper):
        """
        A stand-in enum with the same `.value` must not satisfy the check.
        This is only meaningful because the duplicate `JournalMode` classes
        were consolidated: the comparison is `is`, so a look-alike fails.
        """
        import enum

        class LookAlike(enum.Enum):
            PAPER = "paper"
            LIVE = "live"

        before = untouched(paper)
        with pytest.raises((J.MutationJournalError, R.JournalRecordError)):
            paper.append_cancel_prepared(prepared(paper,
                                                  mode=LookAlike.PAPER))
        assert untouched(paper) == before

    def test_cw6_the_api_never_asks_for_a_raw_account_id(self, paper):
        import inspect
        for name in ("append_cancel_prepared", "append_cancel_transition"):
            params = inspect.signature(
                getattr(J.MutationJournalWriter, name)).parameters
            assert set(params) == {"self", "record"}, (name, params)
        # And the writer holds no raw account id to leak.
        assert not hasattr(paper, "_account_id")
        assert paper.fingerprint != ACCOUNT

    def test_cw7_cw10_a_refusal_changes_nothing_at_all(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError):
            paper.append_cancel_prepared(prepared(paper))   # duplicate
        after = untouched(paper)
        size_b, seq_b, state_b, states_b = before
        size_a, seq_a, state_a, states_a = after
        assert size_a == size_b            # CW7  bytes
        assert seq_a == seq_b              # CW8  sequence
        assert state_a is state_b is J.WriterState.READY   # CW9 not poisoned
        assert states_a == states_b        # CW10 cancel state

    def test_cw9b_a_caller_error_never_poisons_the_writer(self, paper):
        """
        A rejected append is a caller mistake, not a durability failure. The
        writer must stay usable -- including for SUBMIT records, which have
        nothing to do with the refused cancellation.
        """
        with pytest.raises(J.MutationJournalError):
            paper.append_cancel_prepared(prepared(paper, fingerprint="0" * 32))
        assert paper.state is J.WriterState.READY
        submit_prepared(paper)
        paper.append_cancel_prepared(prepared(paper))
        assert paper.state is J.WriterState.READY


# ---------------------------------------------------------------------------
# CW11-CW21  Cancellation state machine
# ---------------------------------------------------------------------------

class TestCancelStateMachine:
    @pytest.mark.parametrize("state", [
        CS.ACKNOWLEDGED, CS.REJECTED, CS.AMBIGUOUS, CS.UNRESOLVED])
    def test_cw11_cw14_every_legal_outcome_appends(self, tmp_path, state):
        d = _journal_dir(tmp_path, state.value)
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            path=os.path.join(d, "journal.jsonl"), base=d)
        try:
            w.append_cancel_prepared(prepared(w))
            w.append_cancel_transition(transition(w, state))
            assert payloads(w.path)[-1]["state"] == state.value
            assert w._cancel_states[CID_A].state is state
        finally:
            w.close()

    def test_cw15_transition_before_prepared_is_refused(self, paper):
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_transition(transition(paper, CS.ACKNOWLEDGED))
        assert "no PREPARED" in str(exc.value)
        assert untouched(paper) == before

    def test_cw16_target_mismatch_is_refused(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_transition(
                transition(paper, CS.ACKNOWLEDGED, target=TARGET_B))
        assert TARGET_A in str(exc.value) and TARGET_B in str(exc.value)
        assert untouched(paper) == before

    def test_cw17_cw20_cw21_a_settled_cancellation_cannot_be_answered_twice(
            self, paper):
        """
        THE INVARIANT ONLY THE WRITER CAN HOLD. The record layer validates an
        edge in isolation, so `PREPARED -> REJECTED` is structurally legal
        and serialises fine. Only the writer knows this cancellation is
        already ACKNOWLEDGED, and that the claimed `prev_state` is stale.
        """
        paper.append_cancel_prepared(prepared(paper))
        paper.append_cancel_transition(transition(paper, CS.ACKNOWLEDGED))
        before = untouched(paper)

        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_transition(
                transition(paper, CS.REJECTED, prev=CS.PREPARED))
        assert "acknowledged" in str(exc.value)
        assert untouched(paper) == before

    def test_cw18_an_illegal_edge_is_refused(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        paper.append_cancel_transition(transition(paper, CS.ACKNOWLEDGED))
        before = untouched(paper)
        with pytest.raises((J.MutationJournalError, R.JournalRecordError)):
            paper.append_cancel_transition(
                transition(paper, CS.REJECTED, prev=CS.ACKNOWLEDGED))
        assert untouched(paper) == before

    def test_cw19_duplicate_prepared_is_never_idempotent(self, paper):
        """
        Byte-identical is still refused. Replay reads a second PREPARED for
        one identity as an integrity failure, so accepting it here would
        durably create a journal this build cannot read back.
        """
        record = prepared(paper)
        paper.append_cancel_prepared(record)
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_prepared(
                prepared(paper, cancel_id=record.cancel_id,
                         target=record.target_broker_order_id))
        assert "already recorded" in str(exc.value)
        assert untouched(paper) == before

    def test_cw21b_the_writer_reads_the_record_layers_transition_table(self):
        """
        The legality rule is not restated in the writer. Widening the graph
        must be one edit in the record module, not two that can disagree.
        """
        import inspect
        src = inspect.getsource(
            J.MutationJournalWriter._require_cancel_transition_locked)
        assert "CANCEL_LEGAL_TRANSITIONS[current.state]" in src
        # WAS "the graph settles after one hop", which the reconciliation
        # schema slice made false: an AMBIGUOUS attempt may later be
        # resolved by broker evidence, so the chain can be three long.
        # What this test is actually for is unchanged and is the line
        # above -- the writer must not restate the rule. The rest is
        # re-pinned to the graph as it now stands.
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.AMBIGUOUS] == frozenset(
            {CS.UNRESOLVED, CS.TARGET_RESOLVED})
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.UNRESOLVED] == frozenset(
            {CS.TARGET_RESOLVED})
        # The settled-cancel slice gave the two answered-request states the
        # same two edges the target read can earn.
        for answered in (CS.ACKNOWLEDGED, CS.REJECTED):
            assert R.CANCEL_LEGAL_TRANSITIONS[answered] == frozenset(
                {CS.UNRESOLVED, CS.TARGET_RESOLVED}), answered
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.TARGET_RESOLVED] == frozenset()


# ---------------------------------------------------------------------------
# CW22-CW26  Replay symmetry
# ---------------------------------------------------------------------------

class TestReplaySymmetry:
    def _replay(self, writer):
        path, mode = writer.path, writer.mode
        writer.close()
        resumed = RP.resume_journal(mode=mode, account_id=ACCOUNT, path=path)
        try:
            return resumed.result
        finally:
            resumed.writer.close()

    def test_cw22_prepared_replays_as_prepared(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        result = self._replay(paper)
        assert result.cancel_states[CID_A].state is CS.PREPARED
        assert result.cancel_states[CID_A].target_broker_order_id == TARGET_A

    # CW23: an answered request still owes the target read on restart.
    @pytest.mark.parametrize("state,blocks", [
        (CS.ACKNOWLEDGED, True),    # CW23
        (CS.REJECTED, True),
        (CS.AMBIGUOUS, True),       # CW24
        (CS.UNRESOLVED, True),      # CW25
    ])
    def test_cw23_cw25_outcomes_replay_with_the_right_obligation(
            self, tmp_path, state, blocks):
        d = _journal_dir(tmp_path, "rt" + state.value)
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            path=os.path.join(d, "journal.jsonl"), base=d)
        w.append_cancel_prepared(prepared(w))
        w.append_cancel_transition(transition(w, state))
        result = self._replay(w)
        assert result.cancel_states[CID_A].state is state
        assert (CID_A in result.cancel_reconciliation) is blocks
        assert result.mutation_reconciliation_required is blocks

    def test_cw26_a_writer_produced_journal_always_replays(self, paper):
        """
        The acceptance invariant: anything the supported API emits, current
        replay reads back without an integrity error.
        """
        submit_prepared(paper)
        paper.append_cancel_prepared(prepared(paper))
        paper.append_cancel_prepared(
            prepared(paper, cancel_id=CID_B, target=TARGET_B))
        paper.append_cancel_transition(transition(paper, CS.AMBIGUOUS))
        result = self._replay(paper)        # raises if replay refuses
        assert set(result.cancel_states) == {CID_A, CID_B}
        assert result.cancel_reconciliation == tuple(sorted((CID_A, CID_B)))


# ---------------------------------------------------------------------------
# CW27-CW30  Restart
# ---------------------------------------------------------------------------

class TestRestart:
    def _resume(self, path):
        return RP.resume_journal(mode=J.JournalMode.PAPER,
                                 account_id=ACCOUNT, path=path)

    def test_cw27_prepared_survives_a_restart_and_can_be_answered(
            self, tmp_path):
        """
        THE CENTRAL ACCEPTANCE TEST. A cancellation prepared before a crash
        must be answerable afterwards -- otherwise the writer can create an
        obligation no later process can discharge.
        """
        d = _journal_dir(tmp_path, "restart")
        path = os.path.join(d, "journal.jsonl")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT, path=path, base=d)
        w.append_cancel_prepared(prepared(w))
        w.close()

        resumed = self._resume(path)
        assert resumed.result.cancel_reconciliation == (CID_A,)
        w2 = resumed.writer
        w2.append_cancel_transition(transition(w2, CS.ACKNOWLEDGED))
        w2.close()

        again = self._resume(path)
        try:
            assert again.result.cancel_states[CID_A].state is CS.ACKNOWLEDGED
            # ANSWERED IS NOT DISCHARGED: the acknowledged request still
            # owes the target read after this second restart.
            assert again.result.cancel_reconciliation == (CID_A,)
            w3 = again.writer
            w3.append_cancel_transition(transition(
                w3, CS.TARGET_RESOLVED, prev=CS.ACKNOWLEDGED))
        finally:
            again.writer.close()

        final = self._resume(path)
        try:
            assert final.result.cancel_states[CID_A].state is (
                CS.TARGET_RESOLVED)
            assert final.result.cancel_reconciliation == ()
        finally:
            final.writer.close()

    def test_cw28_resume_hydrates_the_target_not_just_the_state(
            self, tmp_path):
        d = _journal_dir(tmp_path, "hydrate")
        path = os.path.join(d, "journal.jsonl")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT, path=path, base=d)
        w.append_cancel_prepared(prepared(w))
        w.close()

        resumed = self._resume(path)
        w2 = resumed.writer
        try:
            assert w2._cancel_states[CID_A].target_broker_order_id == TARGET_A
            # Proof it is the TARGET and not a placeholder: a wrong one fails.
            with pytest.raises(J.MutationJournalError):
                w2.append_cancel_transition(
                    transition(w2, CS.ACKNOWLEDGED, target=TARGET_B))
        finally:
            w2.close()

    def test_cw29_a_resolved_cancellation_cannot_be_reopened_after_resume(
            self, tmp_path):
        d = _journal_dir(tmp_path, "resolved")
        path = os.path.join(d, "journal.jsonl")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT, path=path, base=d)
        w.append_cancel_prepared(prepared(w))
        w.append_cancel_transition(transition(w, CS.ACKNOWLEDGED))
        w.close()

        resumed = self._resume(path)
        w2 = resumed.writer
        try:
            assert w2._cancel_states[CID_A].state is CS.ACKNOWLEDGED
            before = untouched(w2)
            with pytest.raises((J.MutationJournalError,
                                R.JournalRecordError)):
                w2.append_cancel_transition(
                    transition(w2, CS.REJECTED, prev=CS.PREPARED))
            assert untouched(w2) == before
            # And a duplicate PREPARED for it is still refused after resume.
            with pytest.raises(J.MutationJournalError):
                w2.append_cancel_prepared(prepared(w2))
        finally:
            w2.close()

    def test_cw30_a_new_cancellation_after_resume_uses_the_global_sequence(
            self, tmp_path):
        d = _journal_dir(tmp_path, "newafter")
        path = os.path.join(d, "journal.jsonl")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT, path=path, base=d)
        submit_prepared(w)
        w.append_cancel_prepared(prepared(w))
        w.close()

        resumed = self._resume(path)
        w2 = resumed.writer
        try:
            assert w2.next_seq == 4
            w2.append_cancel_prepared(
                prepared(w2, cancel_id=CID_B, target=TARGET_B))
        finally:
            w2.close()
        seqs = [p["seq"] for p in payloads(path)]
        assert seqs == [1, 2, 3, 4]

    def test_the_writer_copies_replay_state_rather_than_aliasing_it(
            self, tmp_path):
        """
        `ReplayResult.cancel_states` is a mappingproxy over replay's own
        reconstruction. Holding a reference would tie mutable append state to
        an object that records what was read back.
        """
        d = _journal_dir(tmp_path, "alias")
        path = os.path.join(d, "journal.jsonl")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT, path=path, base=d)
        w.append_cancel_prepared(prepared(w))
        w.close()

        resumed = self._resume(path)
        w2 = resumed.writer
        try:
            assert w2._cancel_states is not resumed.result.cancel_states
            assert isinstance(w2._cancel_states, dict)
            entry = w2._cancel_states[CID_A]
            assert isinstance(entry, J._CancelWriteState)
            assert entry._fields == ("target_broker_order_id", "state")
            # Appending must not reach back into the replay result.
            w2.append_cancel_transition(transition(w2, CS.ACKNOWLEDGED))
            assert resumed.result.cancel_states[CID_A].state is CS.PREPARED
        finally:
            w2.close()


# ---------------------------------------------------------------------------
# CW31-CW33  One sequence for both families
# ---------------------------------------------------------------------------

class TestSharedSequence:
    def test_cw31_submit_and_cancel_share_one_monotonic_sequence(self, paper):
        coid = submit_prepared(paper)                                # 2
        paper.append_cancel_prepared(prepared(paper))                # 3
        paper.append_transition(R.new_transition_record(
            client_order_id=coid, seq=paper.next_seq,
            prev_state=R.JournalState.PREPARED,
            state=R.JournalState.ACKNOWLEDGED, transition_at=NOW,
            broker_order_id="b-1"))                                  # 4
        paper.append_cancel_transition(transition(paper, CS.ACKNOWLEDGED))
        recs = payloads(paper.path)
        assert [p["seq"] for p in recs] == [1, 2, 3, 4, 5]
        assert [p["record_type"] for p in recs] == [
            "header", "prepared", "cancel_prepared", "transition",
            "cancel_transition"]

    def test_cw31b_there_is_no_second_sequence_counter(self, paper):
        assert not [a for a in vars(paper) if "seq" in a and a != "_next_seq"]
        # PROPOSAL PR-5: the D8 acknowledgement map is a MAP of past
        # positions, never a counter: str keys, int values < next_seq.
        acks = vars(paper)["_ack_position_by_cid"]
        assert type(acks) is dict
        assert all(type(k) is str and type(v) is int and v < paper.next_seq
                   for k, v in acks.items())

    def test_cw32_a_stale_sequence_on_a_cancel_record_is_refused(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError) as exc:
            paper.append_cancel_prepared(
                prepared(paper, cancel_id=CID_B, target=TARGET_B,
                         seq=paper.next_seq - 1))
        assert "diverged" in str(exc.value)
        assert untouched(paper) == before

    def test_cw33_submit_sequence_behaviour_is_unchanged(self, paper):
        submit_prepared(paper)
        intent = new_intent(TRADE, IntentKind.CLOSE, 1)
        stale = R.new_prepared_record(
            intent, symbol="SPY", side=R.JournalSide.SELL,
            order_type=R.JournalOrderType.LIMIT,
            time_in_force=R.JournalTimeInForce.DAY, qty=1.0,
            limit_price=100.0, created_at=NOW, seq=paper.next_seq - 1)
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError):
            paper.append_prepared(stale)
        assert untouched(paper) == before


# ---------------------------------------------------------------------------
# CW34-CW36  Concurrency
# ---------------------------------------------------------------------------

class TestConcurrency:
    def test_cw34_racing_the_same_cancel_id_yields_exactly_one_record(
            self, paper):
        """
        Both threads take the same sequence view AND the same identity. The
        duplicate check lives inside the append lock, so the loser cannot
        slip through between the winner's check and its write.
        """
        gate = threading.Barrier(2)
        outcomes = []

        def go():
            record = prepared(paper)
            gate.wait()
            try:
                paper.append_cancel_prepared(record)
                outcomes.append("ok")
            except Exception as exc:                # noqa: BLE001
                outcomes.append(type(exc).__name__)

        threads = [threading.Thread(target=go) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(outcomes) == ["MutationJournalError", "ok"]
        recs = [p for p in payloads(paper.path)
                if p["record_type"] == "cancel_prepared"]
        assert len(recs) == 1
        assert paper.state is J.WriterState.READY

    def test_cw35_distinct_cancellations_sharing_a_sequence_view(self, paper):
        """
        DOCUMENTS EXISTING DEBT, and asserts only what is actually true today.

        Both callers read `next_seq` before appending, so one loses the
        sequence check. The journal stays correct -- one record, one
        sequence, writer READY -- but the loser fails loudly. Making both
        succeed is the separate sequence-allocation slice (GATE E), and this
        test must NOT be read as requiring it.
        """
        gate = threading.Barrier(2)
        outcomes = []

        def go(cancel_id, target):
            record = prepared(paper, cancel_id=cancel_id, target=target)
            gate.wait()
            try:
                paper.append_cancel_prepared(record)
                outcomes.append("ok")
            except J.MutationJournalError:
                outcomes.append("refused")

        threads = [threading.Thread(target=go, args=a)
                   for a in ((CID_A, TARGET_A), (CID_B, TARGET_B))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(outcomes) == ["ok", "refused"]
        seqs = [p["seq"] for p in payloads(paper.path)]
        assert seqs == [1, 2]
        assert paper.state is J.WriterState.READY

    def test_cw36_a_submit_and_a_cancel_never_share_a_sequence(self, paper):
        gate = threading.Barrier(2)
        outcomes = []

        def cancel():
            record = prepared(paper)
            gate.wait()
            try:
                paper.append_cancel_prepared(record)
                outcomes.append("cancel-ok")
            except J.MutationJournalError:
                outcomes.append("cancel-refused")

        def submit():
            intent = new_intent(TRADE, IntentKind.ENTRY, 1)
            record = R.new_prepared_record(
                intent, symbol="SPY", side=R.JournalSide.BUY,
                order_type=R.JournalOrderType.LIMIT,
                time_in_force=R.JournalTimeInForce.DAY, qty=1.0,
                limit_price=100.0, created_at=NOW, seq=paper.next_seq)
            gate.wait()
            try:
                paper.append_prepared(record)
                outcomes.append("submit-ok")
            except J.MutationJournalError:
                outcomes.append("submit-refused")

        threads = [threading.Thread(target=cancel),
                   threading.Thread(target=submit)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(outcomes)[0].endswith("ok") or \
            sorted(outcomes)[1].endswith("ok")
        seqs = [p["seq"] for p in payloads(paper.path)]
        assert seqs == sorted(set(seqs)) == [1, 2]
        assert paper.state is J.WriterState.READY

    def test_a_transition_can_never_durably_precede_its_prepared(self, paper):
        """
        The identity does not exist in writer state until its PREPARED is
        durable, so an outcome racing ahead is refused rather than ordered
        wrongly on disk.
        """
        gate = threading.Barrier(2)
        outcomes = []

        def do_prepared():
            record = prepared(paper)
            gate.wait()
            try:
                paper.append_cancel_prepared(record)
                outcomes.append("prepared-ok")
            except J.MutationJournalError:
                outcomes.append("prepared-refused")

        def do_transition():
            record = transition(paper, CS.ACKNOWLEDGED)
            gate.wait()
            try:
                paper.append_cancel_transition(record)
                outcomes.append("transition-ok")
            except J.MutationJournalError:
                outcomes.append("transition-refused")

        threads = [threading.Thread(target=do_prepared),
                   threading.Thread(target=do_transition)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert "transition-ok" not in outcomes
        kinds = [p["record_type"] for p in payloads(paper.path)]
        assert "cancel_transition" not in kinds


# ---------------------------------------------------------------------------
# CW37-CW43  Failure atomicity and lifecycle
# ---------------------------------------------------------------------------

class TestFailureAtomicity:
    def test_cw37_a_malformed_record_never_reaches_the_lock(self, paper):
        before = untouched(paper)
        with pytest.raises(R.JournalRecordError):
            paper.append_cancel_prepared(
                prepared(paper, target="not-a-uuid"))
        assert untouched(paper) == before

    @pytest.mark.parametrize("build,exc", [
        (lambda w: prepared(w, mode=J.JournalMode.LIVE),
         R.JournalRecordError),                              # CW38 via record
        (lambda w: prepared(w, fingerprint="0" * 32),
         J.MutationJournalError),                            # CW39
    ])
    def test_cw38_cw39_context_failures_change_nothing(self, paper, build,
                                                       exc):
        before = untouched(paper)
        with pytest.raises(exc):
            paper.append_cancel_prepared(build(paper))
        assert untouched(paper) == before

    def test_cw40_cw41_state_failures_change_nothing(self, paper):
        paper.append_cancel_prepared(prepared(paper))
        for build in (lambda w: prepared(w),                       # duplicate
                      lambda w: transition(w, CS.ACKNOWLEDGED,
                                           target=TARGET_B),
                      lambda w: transition(w, CS.ACKNOWLEDGED,
                                           cancel_id=CID_B,
                                           target=TARGET_B)):
            before = untouched(paper)
            with pytest.raises(J.MutationJournalError):
                record = build(paper)
                if isinstance(record, R.CancelPreparedRecord):
                    paper.append_cancel_prepared(record)
                else:
                    paper.append_cancel_transition(record)
            assert untouched(paper) == before

    def test_cw42_a_write_failure_poisons_and_does_not_advance(self, paper,
                                                               monkeypatch):
        def boom(fd, data):
            raise OSError("device gone")

        monkeypatch.setattr(J.MutationJournalWriter, "_write_all",
                            staticmethod(boom))
        seq_before = paper.next_seq
        with pytest.raises(OSError):
            paper.append_cancel_prepared(prepared(paper))
        assert paper.state is J.WriterState.POISONED
        assert paper.next_seq == seq_before
        assert paper._cancel_states == {}

    def test_cw43_a_barrier_failure_poisons_and_does_not_advance(
            self, paper, monkeypatch):
        def boom(fd):
            raise J.JournalDurabilityError("barrier failed")

        monkeypatch.setattr(J, "_durability_barrier", boom)
        seq_before = paper.next_seq
        with pytest.raises(J.JournalDurabilityError):
            paper.append_cancel_prepared(prepared(paper))
        assert paper.state is J.WriterState.POISONED
        assert paper.next_seq == seq_before
        assert paper._cancel_states == {}

    def test_a_poisoned_writer_refuses_cancel_appends(self, paper):
        paper._poison()
        with pytest.raises(J.JournalPoisonedError):
            paper.append_cancel_prepared(prepared(paper))
        assert paper._cancel_states == {}

    def test_a_closed_writer_refuses_cancel_appends(self, tmp_path):
        d = _journal_dir(tmp_path, "closed")
        w = J.MutationJournalWriter.create(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            path=os.path.join(d, "journal.jsonl"), base=d)
        record = prepared(w)
        w.close()
        with pytest.raises(J.MutationJournalError):
            w.append_cancel_prepared(record)
        with pytest.raises(J.MutationJournalError):
            w.append_cancel_transition(transition(w, CS.ACKNOWLEDGED))


# ---------------------------------------------------------------------------
# Scope guards
# ---------------------------------------------------------------------------

class TestScope:
    def test_the_append_surface_is_exactly_four_methods(self):
        surface = sorted(n for n in dir(J.MutationJournalWriter)
                         if n.startswith("append"))
        # EIGHT NOW: four exact-sequence primitives and four atomic forms
        # that let the journal assign the sequence. Still no generic append.
        assert surface == [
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
            "append_transition", "append_transition_at_next_seq"]

    def test_there_is_no_generic_public_append(self):
        public = [n for n in dir(J.MutationJournalWriter)
                  if not n.startswith("_")]
        assert "append" not in public
        assert "append_payload" not in public

    def test_the_session_still_exposes_no_append_facade(self):
        import core.mutation_journal_session as S
        assert not [n for n in dir(S.JournalSession)
                    if n.startswith("append")]

    def test_the_writer_reaches_no_broker_and_no_authority(self):
        """
        Scoped to CODE via the AST, never the file text: `mutation_journal`
        has always named `AlpacaClient.account_identity()` in a docstring to
        say where an account id comes from, and a raw-text ban would fail on
        that prose while proving nothing about what the module does.
        """
        import ast

        tree = ast.parse(open(J.__file__).read())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
        for forbidden in ("core.alpaca_client", "AlpacaClient", "requests",
                          "core.mutation_authority", "MutationAuthority",
                          "core.mutation_lease", "MutationLeaseManager",
                          "core.submission_permit", "core.submission_boundary",
                          "core.mutation_runtime", "core.order_executor"):
            assert forbidden not in imported, forbidden

        called = {n.func.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        for forbidden in ("cancel_order_by_id",
                          "lookup_order_by_broker_order_id",
                          "submit_order", "get_order_by_id"):
            assert forbidden not in called, forbidden

    #: Who may call each atomic append, keyed BY METHOD rather than by
    #: module. A single `{submission_boundary, cancel_boundary}` allowlist
    #: would say "either boundary may call anything", and the thing worth
    #: protecting is the opposite: a submission boundary that could write a
    #: cancellation record, or a cancellation boundary that could submit an
    #: order, is a boundary that has stopped meaning what its name says.
    ATOMIC_CALLERS = {
        "append_prepared_at_next_seq": {"submission_boundary.py"},
        "append_transition_at_next_seq": {"submission_boundary.py"},
        "append_cancel_prepared_at_next_seq": {"cancel_boundary.py"},
        # TWO CALLERS, AND THEY ARE NOT INTERCHANGEABLE. The boundary
        # appends the outcome of a cancellation it just attempted; the
        # startup reconciler appends the outcome of one it only READ
        # about. Both describe an existing obligation, which is why both
        # may append a TRANSITION -- and neither gains the PREPARED form
        # above, so only the boundary can still open one.
        "append_cancel_transition_at_next_seq": {"cancel_boundary.py",
                                                 "cancel_reconciler.py"},
        # Circuit-breaker L0: the risk-off worker's durable baseline store
        # is the ONE caller of the baseline append. It is not a mutation
        # boundary and gains none of the four methods above.
        "append_risk_baseline_at_next_seq": {"risk_off_worker.py"},
    }

    def test_only_the_cancel_boundary_calls_the_cancel_append_api(self):
        """
        WAS "no production module calls the cancel append API", then "the
        cancellation boundary only". Both were true when written and both
        are false by design now: the startup reconciler appends cancel
        TRANSITIONS too.

        THE GUARD DID NOT WEAKEN, IT GAINED A SECOND NAMED SUBJECT. Each
        method still names its exact permitted callers by value, the
        submission boundary is still refused the cancel API just as the
        cancellation boundary is refused the submit API, and the PREPARED
        form still admits the boundary alone -- the reconciler may
        describe an obligation, never open one. The executor, the runtime,
        the orchestrator and everything else remain refused outright.

        AST, NOT RAW TEXT. `append_cancel_prepared` is a prefix of
        `append_cancel_prepared_at_next_seq`, and both appear in prose; an
        attribute census distinguishes the exact-sequence primitive from
        the atomic form and cannot be fooled by a docstring.
        """
        import ast
        import pathlib

        offenders = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "mutation_journal.py":
                continue
            tree = ast.parse(f.read_text())
            attrs = {n.attr for n in ast.walk(tree)
                     if isinstance(n, ast.Attribute)}
            for method, allowed in self.ATOMIC_CALLERS.items():
                if method in attrs and f.name not in allowed:
                    offenders.append((f.name, method))
            # the exact-sequence primitives stay closed to everyone
            for raw in ("append_cancel_prepared", "append_cancel_transition"):
                if raw in attrs:
                    offenders.append((f.name, raw))
        assert offenders == [], offenders

    def test_the_atomic_caller_map_is_pinned_by_value(self):
        """
        Widening a boundary's reach has to be a visible edit to this map,
        not a side effect of some other change.

        THE "EXACTLY ONE CALLER PER METHOD" CLAUSE IS GONE, AND ONLY FOR
        THE ONE METHOD THAT EARNED IT. Three of the four atomic APIs still
        have a single caller and are asserted so individually. Only
        `append_cancel_transition_at_next_seq` has two, because appending
        a cancellation OUTCOME is legitimately done from two places: the
        boundary, for an attempt it just made, and the startup reconciler,
        for one it only read about. Replacing the blanket `len == 1` with
        four per-method assertions is what keeps this a value pin rather
        than a weakened rule -- a third caller on any method still fails.
        """
        assert self.ATOMIC_CALLERS == {
            "append_prepared_at_next_seq": {"submission_boundary.py"},
            "append_transition_at_next_seq": {"submission_boundary.py"},
            "append_cancel_prepared_at_next_seq": {"cancel_boundary.py"},
            "append_cancel_transition_at_next_seq": {"cancel_boundary.py",
                                                     "cancel_reconciler.py"},
            "append_risk_baseline_at_next_seq": {"risk_off_worker.py"},
        }
        singles = ("append_prepared_at_next_seq",
                   "append_transition_at_next_seq",
                   "append_cancel_prepared_at_next_seq",
                   "append_risk_baseline_at_next_seq")
        for method in singles:
            assert len(self.ATOMIC_CALLERS[method]) == 1, method
        assert len(
            self.ATOMIC_CALLERS["append_cancel_transition_at_next_seq"]) == 2
        for method, allowed in self.ATOMIC_CALLERS.items():
            assert all(m.endswith(".py") for m in allowed), method

    def test_neither_boundary_reaches_the_other_atomic_api(self):
        """
        THE ROLE SEPARATION, STATED DIRECTLY. Spelled out rather than left
        implicit in the map, because "submission boundary writes a cancel
        record" is the specific confusion a shared allowlist would permit.
        """
        import ast
        import pathlib

        for module, forbidden in (
                ("submission_boundary.py",
                 ("append_cancel_prepared_at_next_seq",
                  "append_cancel_transition_at_next_seq")),
                ("cancel_boundary.py",
                 ("append_prepared_at_next_seq",
                  "append_transition_at_next_seq"))):
            path = pathlib.Path("core") / module
            if not path.exists():
                continue
            attrs = {n.attr for n in ast.walk(ast.parse(path.read_text()))
                     if isinstance(n, ast.Attribute)}
            for method in forbidden:
                assert method not in attrs, (module, method)

    def test_the_cancel_state_graph_widened_by_exactly_the_reviewed_edges(
            self):
        """
        WAS "was not widened". It has been, deliberately: four edges in
        the reconciliation schema slice, and four more (`ACKNOWLEDGED` and
        `REJECTED` each to `UNRESOLVED` and `TARGET_RESOLVED`) in the
        settled-cancel slice. The claim is restated rather than deleted: a
        widening beyond the reviewed set still fails here, and every state
        is pinned by value.

        `JOURNAL_SCHEMA` STAYING 1 IS THE HALF THAT DID NOT CHANGE, and it
        is the reason neither slice needed a writer or gate edit: no
        record type, no serialized key and no key set moved.
        """
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.PREPARED] == frozenset(
            {CS.ACKNOWLEDGED, CS.REJECTED, CS.AMBIGUOUS, CS.UNRESOLVED,
             CS.TARGET_RESOLVED})
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.AMBIGUOUS] == frozenset(
            {CS.UNRESOLVED, CS.TARGET_RESOLVED})
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.UNRESOLVED] == frozenset(
            {CS.TARGET_RESOLVED})
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.TARGET_RESOLVED] == frozenset()
        # The settled-cancel widening, pinned exactly so a further widening
        # (to AMBIGUOUS, PREPARED, or each other) has to say so on purpose.
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.ACKNOWLEDGED] == frozenset(
            {CS.UNRESOLVED, CS.TARGET_RESOLVED})
        assert R.CANCEL_LEGAL_TRANSITIONS[CS.REJECTED] == frozenset(
            {CS.UNRESOLVED, CS.TARGET_RESOLVED})
        assert sum(len(v) for v in R.CANCEL_LEGAL_TRANSITIONS.values()) == 12
        assert set(R.CANCEL_LEGAL_TRANSITIONS) == set(CS)
        assert J.JOURNAL_SCHEMA == 1

    def test_cancel_records_use_the_one_framing_path(self):
        """
        No second checksum, no cancel-specific file: the cancel appends hand
        their payload to the same private helper the submit appends use.
        """
        import inspect
        for name in ("append_cancel_prepared", "append_cancel_transition"):
            src = inspect.getsource(getattr(J.MutationJournalWriter, name))
            assert "_append_payload_locked" in src
            assert "frame_record" not in src
            assert "open(" not in src


# ---------------------------------------------------------------------------
# Runbook compatibility guidance
# ---------------------------------------------------------------------------

class TestRunbookCompatibilityGuidance:
    """
    Semantic tokens, not whole paragraphs: the wording may be edited, but
    these facts may not quietly disappear.
    """

    @staticmethod
    def _section():
        text = open("docs/RUNBOOK.md").read()
        start = text.index("## 8b.")
        return text[start:text.index("\n## 9.", start)]

    def test_the_section_exists_in_the_startup_refusal_area(self):
        section = self._section()
        assert "Mutation Journal" in section
        assert "Compatibility" in section

    def test_it_names_the_symptom(self):
        section = self._section()
        assert "JournalIntegrityError" in section
        assert "record_type" in section
        assert "cancel_prepared" in section
        assert "cancel_transition" in section

    def test_it_explains_the_cause(self):
        """
        The symptom tokens alone are not enough: an operator needs to be told
        WHY an intact journal is being refused. A sensitivity mutant that
        reworded this into "an older binary is fine with those record types"
        passed every other assertion in this class, so the causal claim is
        pinned on its own.
        """
        section = self._section().lower()
        assert "older" in section
        assert "does not know those record types" in section

    def test_it_says_this_is_not_corruption(self):
        section = self._section().lower()
        assert "compatibility refusal" in section
        assert "not mean the journal is corrupt" in section

    def test_it_gives_the_safe_action(self):
        section = self._section().lower()
        assert "de60e8a" in section          # the checkpoint that added them
        assert "b94c43e" not in section      # which did NOT add them
        assert "understands" in section

    def test_it_forbids_destroying_the_evidence(self):
        section = self._section().lower()
        assert "do not delete" in section
        assert "re-provision" in section
        assert "truncate" in section

    def test_it_does_not_promise_tooling_that_does_not_exist(self):
        section = self._section()
        assert "not implemented" in section.lower()
        assert "reconciliation" in section.lower()
        for overclaim in ("CancelBoundary", "automatically resolves",
                          "will reconcile"):
            assert overclaim not in section, overclaim


# ---------------------------------------------------------------------------
# The reconciliation resolution edges, exercised through the REAL writer,
# the REAL replay and the REAL gate.
# ---------------------------------------------------------------------------

class TestTargetResolvedThroughTheRealStack:
    """
    THE SCHEMA SLICE'S WHOLE CLAIM, checked end to end: adding one state
    and four edges lets a durably ambiguous cancellation be discharged by
    later evidence, and it does so WITHOUT a writer, replay or gate edit.

    Every test here drives the production writer and the production replay
    over a real temporary journal. If any of the three needed a change to
    accommodate the new state, these would fail rather than pass quietly.
    """

    @staticmethod
    def _chain(writer, states, *, cancel_id=CID_A, target=TARGET_A):
        """Append PREPARED then each state in turn, threading prev_state."""
        writer.append_cancel_prepared(prepared(writer, cancel_id=cancel_id,
                                               target=target))
        prev = CS.PREPARED
        for state in states:
            writer.append_cancel_transition(transition(
                writer, state, cancel_id=cancel_id, target=target, prev=prev))
            prev = state
        return prev

    @staticmethod
    def _replay_of(writer):
        """Close and re-read through the production resume path."""
        path, mode = writer.path, writer.mode
        writer.close()
        resumed = RP.resume_journal(mode=mode, account_id=ACCOUNT, path=path)
        try:
            return resumed.result
        finally:
            resumed.writer.close()

    # -- the three edges the reconciler will use ------------------------

    def test_prepared_may_resolve_directly(self, paper):
        """
        A crash before any outcome leaves PREPARED. Whether the DELETE was
        sent is unknowable -- but if the target is later read as final,
        the obligation is discharged regardless of that unknown.
        """
        self._chain(paper, [CS.TARGET_RESOLVED])
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert CID_A not in r.cancel_reconciliation

    def test_ambiguous_may_resolve_without_claiming_the_delete_landed(
            self, paper):
        """
        THE CENTRAL CASE. The attempt stays AMBIGUOUS in `prev_state`
        forever; only the obligation moves.
        """
        self._chain(paper, [CS.AMBIGUOUS, CS.TARGET_RESOLVED])
        rows = [p for p in payloads(paper.path)
                if p.get("record_type") == "cancel_transition"]
        assert [p["state"] for p in rows] == ["ambiguous", "target_resolved"]
        assert rows[-1]["prev_state"] == "ambiguous", (
            "the history must still say the DELETE response was ambiguous")
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert CID_A not in r.cancel_reconciliation

    def test_unresolved_may_resolve_on_a_later_pass(self, paper):
        """
        Restart reconciliation: the first pass established nothing, a
        later one obtained positive evidence.
        """
        self._chain(paper, [CS.AMBIGUOUS, CS.UNRESOLVED, CS.TARGET_RESOLVED])
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert r.cancel_states[CID_A].transition_count == 3
        assert CID_A not in r.cancel_reconciliation

    # -- what must stay blocked -----------------------------------------

    def test_unresolved_alone_still_owes_a_reconciliation(self, paper):
        self._chain(paper, [CS.AMBIGUOUS, CS.UNRESOLVED])
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is CS.UNRESOLVED
        assert CID_A in r.cancel_reconciliation, (
            "reconciliation ran and established nothing; the obligation "
            "is still outstanding")

    def test_ambiguous_alone_still_owes_a_reconciliation(self, paper):
        self._chain(paper, [CS.AMBIGUOUS])
        assert CID_A in self._replay_of(paper).cancel_reconciliation

    # -- the answered-request edges the settled-cancel slice earned -----

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    @pytest.mark.parametrize("outcome", [CS.TARGET_RESOLVED, CS.UNRESOLVED],
                             ids=["target_resolved", "unresolved"])
    def test_an_answered_mutation_owes_and_may_settle_the_target_read(
            self, paper, answered, outcome):
        """
        WAS "a settled mutation may not be resolved in this slice", the
        deferral the settled-cancel slice closes. An answered request says
        nothing about whether the target can still fill, so it blocks on
        replay and leaves by exactly the two edges the target read earns.
        """
        self._chain(paper, [answered])
        paper.append_cancel_transition(transition(
            paper, outcome, prev=answered))
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is outcome
        assert r.cancel_states[CID_A].transition_count == 2
        assert (CID_A in r.cancel_reconciliation) is (
            outcome is CS.UNRESOLVED)

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    @pytest.mark.parametrize("after", [CS.AMBIGUOUS, CS.ACKNOWLEDGED,
                                       CS.REJECTED],
                             ids=["ambiguous", "ack", "reject"])
    def test_an_answered_mutation_may_not_move_by_any_other_edge(
            self, paper, answered, after):
        """
        ONLY THE TARGET READ MOVES IT. The request was answered, so it
        cannot become ambiguous again, and it cannot be re-answered.
        """
        self._chain(paper, [answered])
        before = untouched(paper)
        with pytest.raises((R.JournalRecordError, J.MutationJournalError)):
            paper.append_cancel_transition(transition(
                paper, after, prev=answered))
        assert untouched(paper) == before

    @pytest.mark.parametrize("after", [CS.UNRESOLVED, CS.AMBIGUOUS,
                                       CS.TARGET_RESOLVED, CS.ACKNOWLEDGED],
                             ids=["unresolved", "ambiguous", "again", "ack"])
    def test_resolution_is_final(self, paper, after):
        """
        Positive evidence that an order can no longer fill is not something
        a later read withdraws -- including a duplicate resolution.
        """
        self._chain(paper, [CS.AMBIGUOUS, CS.TARGET_RESOLVED])
        before = untouched(paper)
        with pytest.raises(R.JournalRecordError):
            paper.append_cancel_transition(transition(
                paper, after, prev=CS.TARGET_RESOLVED))
        assert untouched(paper) == before

    @pytest.mark.parametrize(
        "chain,forged",
        [([CS.AMBIGUOUS], CS.PREPARED),
         ([CS.AMBIGUOUS, CS.UNRESOLVED], CS.AMBIGUOUS)],
        ids=["ambiguous_claiming_prepared", "unresolved_claiming_ambiguous"])
    def test_a_resolution_forging_its_previous_state_is_refused(
            self, paper, chain, forged):
        """
        R-S1. THE CHECK THIS PINS ONLY BECAME LOAD-BEARING WHEN THE GRAPH
        WIDENED, which is why it had no direct test until now.

        While `PREPARED` was the only state with successors, the writer's
        `record.prev_state is current.state` check was fully REDUNDANT: a
        forged previous state could only name `PREPARED`, and if the real
        current state was anything else its empty successor set refused the
        edge anyway. Widening `AMBIGUOUS` and `UNRESOLVED` into sets that
        OVERLAP `PREPARED`'s destroyed that redundancy and created eight
        (current, forged prev, next) triples that pass both the record
        layer and the writer's graph check while lying about history. Both
        cases below are such triples, and they are not one family: one
        forges `PREPARED` from `AMBIGUOUS`, the other forges `AMBIGUOUS`
        from `UNRESOLVED`, and only the writer's current-state check
        separates either from a legal append.

        THE DAMAGE IS THE HISTORY, NOT THE STATE. Both forgeries end at
        `TARGET_RESOLVED`, which is where an honest pass would have gone
        too. What they destroy is the record that the attempt was ever
        ambiguous -- the exact fact `prev_state` exists to preserve.

        REFUSED BEFORE THE WRITE, NOT CAUGHT AFTER IT. Replay independently
        rejects a forged chain, but only once the bytes are already durable
        and the journal is unreadable. Asserting the bytes, the sequence
        and the folded state are ALL untouched is what distinguishes
        "refused" from "refused eventually", and it is why this test cannot
        be satisfied by replay's later check.

        BOTH CASES MUST FAIL if `record.prev_state is not current.state`
        is removed from the writer.
        """
        self._chain(paper, chain)
        before = (untouched(paper), paper.next_seq,
                  paper._cancel_states[CID_A].state)
        with pytest.raises(J.MutationJournalError, match="currently"):
            paper.append_cancel_transition_at_next_seq(transition(
                paper, CS.TARGET_RESOLVED, prev=forged))
        assert (untouched(paper), paper.next_seq,
                paper._cancel_states[CID_A].state) == before

    @pytest.mark.parametrize(
        "actual,forged",
        [(CS.ACKNOWLEDGED, CS.PREPARED),
         (CS.REJECTED, CS.ACKNOWLEDGED)],
        ids=["acknowledged_claiming_prepared",
             "rejected_claiming_acknowledged"])
    def test_an_answered_cancel_forging_its_previous_state_is_refused(
            self, paper, actual, forged):
        """
        R-S1, FOR THE PREDECESSORS THE SETTLED-CANCEL SLICE MADE LEGAL.

        Giving `ACKNOWLEDGED` and `REJECTED` an edge to `TARGET_RESOLVED`
        created new (current, forged prev, next) triples that pass the
        record layer AND the writer's graph check -- `PREPARED` and
        `ACKNOWLEDGED` both legally reach `TARGET_RESOLVED` now -- while
        lying about history. Only `record.prev_state is current.state`
        separates each from a legal append.

        Case A erases that the request was ever answered; case B rewrites
        a refusal as an acceptance. Both must be refused BEFORE a byte is
        written: journal bytes, `next_seq` and the folded state are all
        asserted unchanged.
        """
        self._chain(paper, [actual])
        with open(paper.path, "rb") as f:
            bytes_before = f.read()
        seq_before = paper.next_seq
        state_before = paper._cancel_states[CID_A].state
        assert state_before is actual
        with pytest.raises(J.MutationJournalError, match="currently"):
            paper.append_cancel_transition_at_next_seq(transition(
                paper, CS.TARGET_RESOLVED, prev=forged))
        with open(paper.path, "rb") as f:
            assert f.read() == bytes_before
        assert paper.next_seq == seq_before
        assert paper._cancel_states[CID_A].state is state_before
        r = self._replay_of(paper)
        assert r.cancel_states[CID_A].state is actual
        assert r.cancel_reconciliation == (CID_A,)

    def test_a_resolution_naming_another_target_is_refused(self, paper):
        """
        The identity binding is unchanged by this slice, and proving it
        still holds for the NEW state is the point: a resolution that
        re-points at another order is the one corruption that could
        discharge an obligation nothing actually read.
        """
        self._chain(paper, [CS.AMBIGUOUS])
        before = untouched(paper)
        with pytest.raises(J.MutationJournalError, match="different order"):
            paper.append_cancel_transition(transition(
                paper, CS.TARGET_RESOLVED, target=TARGET_B,
                prev=CS.AMBIGUOUS))
        assert untouched(paper) == before

    # -- the gate ---------------------------------------------------------

    def test_the_gate_clears_only_once_the_obligation_is_discharged(
            self, tmp_path):
        """
        THE DEADLOCK THIS SLICE EXISTS TO MAKE ESCAPABLE, driven through
        the real gate with no gate edit: an ambiguous cancellation refuses
        startup forever today, and a resolution transition is what lets a
        future reconciler clear it.
        """
        from core.mutation_journal_session import open_journal_session
        from core.mutation_replay_gate import (ReplayEligibility,
                                               classify_replay_eligibility)

        def verdict_after(states):
            d = _journal_dir(tmp_path, "g%d" % len(states))
            path = os.path.join(d, "journal.jsonl")
            s = open_journal_session(mode=J.JournalMode.PAPER,
                                     account_id=ACCOUNT, base=d, path=path,
                                     allow_create=True)
            self._chain(s.writer, states)
            s.close()
            s2 = open_journal_session(mode=J.JournalMode.PAPER,
                                      account_id=ACCOUNT, base=d, path=path,
                                      allow_create=False)
            try:
                return classify_replay_eligibility(s2)
            finally:
                s2.close()

        blocked = verdict_after([CS.AMBIGUOUS])
        assert blocked.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert blocked.blocking_cancel_ids == (CID_A,)

        cleared = verdict_after([CS.AMBIGUOUS, CS.TARGET_RESOLVED])
        assert cleared.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert cleared.blocking_cancel_ids == ()

    def test_a_resolved_cancel_does_not_mask_an_unresolved_submission(
            self, paper):
        """
        The new state clears ONE obligation, never the journal. A resolved
        cancellation sitting beside an unresolved submission must leave
        startup exactly as unsafe as it was.
        """
        submit_prepared(paper)
        self._chain(paper, [CS.AMBIGUOUS, CS.TARGET_RESOLVED])
        r = self._replay_of(paper)
        assert r.cancel_reconciliation == ()
        assert r.reconciliation, "the submission still owes one"
        assert r.mutation_reconciliation_required
