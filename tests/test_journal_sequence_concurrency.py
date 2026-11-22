"""
tests/test_journal_sequence_concurrency.py -- one sequence, one authority.

WHY A SEPARATE FILE. `tests/test_mutation_journal.py` is scoped by its own
docstring to a writer that "cannot READ a journal" and holds no replay
import; the invariants here are only meaningful once a concurrently written
journal is read back, so proving them there would break that file's scope.
They also span two layers -- the writer that assigns sequences and the
boundary that no longer asks for them -- and need a lock-instrumentation
harness that belongs to neither existing suite.

THE DEFECT THIS CLOSES (GATE E). Business code used to read
`writer.next_seq`, build a record, and append a moment later. Two threads
reading the same value both built valid records; one was then refused
because the journal had moved, and a legitimate order submission was lost to
nothing but timing. Both order-submitting threads in this application reach
one shared writer, so it was reachable, not theoretical.

    the journal assigns the sequence, inside the lock that orders the append

THE SECOND DEFECT (IL3). A cancellation's state must be published while the
writer still holds the lock. Published after release, a second caller for the
same `cancel_id` sees no PREPARED, takes the next sequence and writes a
duplicate -- and replay then refuses the journal, so no process can resume it.
`TestIL3` opens exactly that instant deterministically.

TWO CONTRACTS, KEPT APART. The exact-sequence primitives still mean "the
caller asserts this seq is current" and still refuse a mismatch loudly; that
is a divergence detector, not an obstacle. The atomic `*_at_next_seq` forms
mean "the journal assigns it". `TestContractSeparation` pins that neither
drifts into the other.

Offline and deterministic: temp journals, no broker, no network, no sleeps as
the primary synchronisation.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import pathlib
import tempfile
import threading

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
from core.order_intent import IntentKind, new_intent

NOW = dt.datetime(2026, 9, 17, 12, 0, 0, tzinfo=dt.timezone.utc)
ACCOUNT = "acct-sequence-0001"
TRADE = "3f2504e0-4f89-11d3-9a0c-0305e82c3301"
CID_A = "11111111-2222-4333-8444-555555555555"
CID_B = "66666666-7777-4888-8999-aaaaaaaaaaaa"
TARGET_A = "a1b2c3d4-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
TARGET_B = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"
CS = R.CancelJournalState


# ---------------------------------------------------------------------------
# Scaffolding
# ---------------------------------------------------------------------------

def _writer(tmp_path, name="j", mode=None):
    d = tmp_path / name
    d.mkdir()
    os.chmod(d, 0o700)
    return J.MutationJournalWriter.create(
        mode=mode or J.JournalMode.PAPER, account_id=ACCOUNT,
        path=os.path.join(str(d), "journal.jsonl"), base=str(d))


def _payloads(path):
    return [json.loads(line)["payload"]
            for line in open(path).read().strip().splitlines()]


def _seqs(path):
    return [p["seq"] for p in _payloads(path)]


def prepared(trade=TRADE, ordinal=1, seq=R.SEQ_UNASSIGNED):
    return R.new_prepared_record(
        new_intent(trade, IntentKind.ENTRY, ordinal), symbol="SPY",
        side=R.JournalSide.BUY, order_type=R.JournalOrderType.LIMIT,
        time_in_force=R.JournalTimeInForce.DAY, qty=1.0, limit_price=100.0,
        created_at=NOW, seq=seq)


def transition(client_order_id, seq=R.SEQ_UNASSIGNED):
    return R.new_transition_record(
        client_order_id=client_order_id, seq=seq,
        prev_state=R.JournalState.PREPARED,
        state=R.JournalState.ACKNOWLEDGED, transition_at=NOW,
        broker_order_id="b-1")


def cancel_prepared(writer, cancel_id=CID_A, target=TARGET_A,
                    seq=R.SEQ_UNASSIGNED):
    return R.CancelPreparedRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        account_fingerprint=writer.fingerprint, mode=J.JournalMode.PAPER,
        created_at=NOW, seq=seq)


def cancel_transition(state, cancel_id=CID_A, target=TARGET_A,
                      prev=CS.PREPARED, seq=R.SEQ_UNASSIGNED):
    return R.CancelTransitionRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        seq=seq, prev_state=prev, state=state, transition_at=NOW,
        last_observation=None)


def _race(fns, timeout=15):
    """Release N callables simultaneously; return their outcomes."""
    gate = threading.Barrier(len(fns))
    out = []
    lock = threading.Lock()

    def wrap(fn):
        def go():
            gate.wait()
            try:
                fn()
                with lock:
                    out.append("ok")
            except Exception as exc:                      # noqa: BLE001
                with lock:
                    out.append(type(exc).__name__)
        return go

    threads = [threading.Thread(target=wrap(f)) for f in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not [t for t in threads if t.is_alive()], "deadlock"
    return out


# ---------------------------------------------------------------------------
# SQ1-SQ7  The sequence is the journal's to hand out
# ---------------------------------------------------------------------------

class TestSharedSequenceAuthority:

    def test_sq1_two_independent_prepareds_both_succeed(self, tmp_path):
        """
        THE GATE E INVARIANT AT THE WRITER. Before the fix both callers read
        the same `next_seq` and one was refused; now neither reads it at all.
        """
        w = _writer(tmp_path)
        try:
            out = _race([lambda: w.append_prepared_at_next_seq(prepared(ordinal=1)),
                         lambda: w.append_prepared_at_next_seq(prepared(ordinal=2))])
            assert out == ["ok", "ok"], out
            assert _seqs(w.path) == [1, 2, 3]
            assert w.state is J.WriterState.READY
        finally:
            w.close()

    def test_sq2_two_independent_transitions_both_succeed(self, tmp_path):
        w = _writer(tmp_path)
        try:
            a = w.append_prepared_at_next_seq(prepared(ordinal=1))
            b = w.append_prepared_at_next_seq(prepared(ordinal=2))
            out = _race([
                lambda: w.append_transition_at_next_seq(
                    transition(a.client_order_id)),
                lambda: w.append_transition_at_next_seq(
                    transition(b.client_order_id))])
            assert out == ["ok", "ok"], out
            assert _seqs(w.path) == [1, 2, 3, 4, 5]
        finally:
            w.close()

    def test_sq3_a_submit_and_a_cancel_share_one_timeline(self, tmp_path):
        w = _writer(tmp_path)
        try:
            out = _race([
                lambda: w.append_prepared_at_next_seq(prepared()),
                lambda: w.append_cancel_prepared_at_next_seq(
                    cancel_prepared(w))])
            assert out == ["ok", "ok"], out
            kinds = [p["record_type"] for p in _payloads(w.path)]
            assert sorted(kinds[1:]) == ["cancel_prepared", "prepared"]
            assert _seqs(w.path) == [1, 2, 3]
        finally:
            w.close()

    def test_sq4_two_distinct_cancellations_both_succeed(self, tmp_path):
        w = _writer(tmp_path)
        try:
            out = _race([
                lambda: w.append_cancel_prepared_at_next_seq(
                    cancel_prepared(w, CID_A, TARGET_A)),
                lambda: w.append_cancel_prepared_at_next_seq(
                    cancel_prepared(w, CID_B, TARGET_B))])
            assert out == ["ok", "ok"], out
            assert _seqs(w.path) == [1, 2, 3]
            assert set(w._cancel_states) == {CID_A, CID_B}
        finally:
            w.close()

    def test_sq5_the_same_cancellation_still_fails_semantically(self, tmp_path):
        """
        Atomic allocation must not turn a DUPLICATE into a success. The
        surviving failure is semantic, not a stale sequence -- the message
        names the cancellation, not the journal's next number.
        """
        w = _writer(tmp_path)
        try:
            errs = []

            def attempt():
                try:
                    w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
                except J.MutationJournalError as exc:
                    errs.append(str(exc))
                    raise

            out = _race([attempt, attempt])
            assert sorted(out) == ["MutationJournalError", "ok"], out
            assert len(errs) == 1
            assert "already recorded" in errs[0]
            assert "next sequence" not in errs[0], "must not be a seq failure"
            recs = [p for p in _payloads(w.path)
                    if p["record_type"] == "cancel_prepared"]
            assert len(recs) == 1
        finally:
            w.close()

    def test_sq6_sq7_every_success_is_unique_and_the_journal_replays(
            self, tmp_path):
        w = _writer(tmp_path)
        a = w.append_prepared_at_next_seq(prepared(ordinal=1))
        out = _race([
            lambda: w.append_cancel_prepared_at_next_seq(
                cancel_prepared(w, CID_A, TARGET_A)),
            lambda: w.append_cancel_prepared_at_next_seq(
                cancel_prepared(w, CID_B, TARGET_B)),
            lambda: w.append_transition_at_next_seq(
                transition(a.client_order_id))])
        assert out == ["ok", "ok", "ok"], out
        path, mode = w.path, w.mode
        seqs = _seqs(path)
        w.close()

        assert seqs == sorted(seqs) == list(range(1, len(seqs) + 1))
        assert len(seqs) == len(set(seqs))

        resumed = RP.resume_journal(mode=mode, account_id=ACCOUNT, path=path)
        try:
            assert set(resumed.result.cancel_states) == {CID_A, CID_B}
            assert len(resumed.result.acknowledged) == 1
        finally:
            resumed.writer.close()

    def test_there_is_no_second_sequence_counter(self, tmp_path):
        w = _writer(tmp_path)
        try:
            assert [a for a in vars(w) if "seq" in a] == ["_next_seq"]
            # PROPOSAL PR-5 (as cw31b): a map of positions, not a counter.
            acks = vars(w)["_ack_position_by_cid"]
            assert type(acks) is dict and all(
                type(v) is int and v < w.next_seq for v in acks.values())
        finally:
            w.close()


# ---------------------------------------------------------------------------
# P1-P7  The placeholder is never authoritative
# ---------------------------------------------------------------------------

class TestPlaceholderNonAuthority:

    def test_p1_identity_does_not_depend_on_the_placeholder(self):
        assert prepared(seq=R.SEQ_UNASSIGNED).client_order_id == \
            prepared(seq=77).client_order_id

    def test_p2_the_record_is_otherwise_identical(self):
        a = prepared(seq=R.SEQ_UNASSIGNED)
        b = prepared(seq=77)
        assert a._replace(seq=0) == b._replace(seq=0), \
            "seq is the only field the placeholder may affect"

    def test_p3_p7_the_atomic_append_replaces_it_and_returns_the_truth(
            self, tmp_path):
        w = _writer(tmp_path)
        try:
            draft = prepared()
            assert draft.seq == R.SEQ_UNASSIGNED
            durable = w.append_prepared_at_next_seq(draft)
            assert durable.seq == J.FIRST_RECORD_SEQ
            assert durable.seq == _seqs(w.path)[-1]
            assert durable.client_order_id == draft.client_order_id
            # NamedTuple replacement builds a new record; the caller's draft
            # is untouched, so nothing downstream can read a stale sequence
            # off the object it passed in.
            assert draft.seq == R.SEQ_UNASSIGNED
        finally:
            w.close()

    def test_p4_the_placeholder_never_reaches_the_journal(self, tmp_path):
        w = _writer(tmp_path)
        try:
            w.append_prepared_at_next_seq(prepared())
            w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            # seq 1 belongs to the header alone.
            records = _payloads(w.path)[1:]
            assert all(p["seq"] != R.SEQ_UNASSIGNED for p in records)
            assert all(p["seq"] >= J.FIRST_RECORD_SEQ for p in records)
        finally:
            w.close()

    def test_p5_an_exact_seq_primitive_refuses_the_placeholder(self, tmp_path):
        """
        THE SELF-DEFENDING PROPERTY. `SEQ_UNASSIGNED` is below
        `FIRST_RECORD_SEQ`, so it can never equal a live journal's next
        sequence -- a draft handed to the exact-sequence primitive by mistake
        is refused rather than accepted on a fresh journal.
        """
        assert R.SEQ_UNASSIGNED < J.FIRST_RECORD_SEQ
        w = _writer(tmp_path)
        try:
            before = os.path.getsize(w.path)
            with pytest.raises(J.MutationJournalError, match="never silently"):
                w.append_prepared(prepared())
            assert os.path.getsize(w.path) == before
            assert w.state is J.WriterState.READY
            with pytest.raises(J.MutationJournalError):
                w.append_cancel_prepared(cancel_prepared(w))
        finally:
            w.close()

    def test_p6_the_incoming_seq_is_ignored_whatever_it_is(self, tmp_path):
        """
        The atomic contract is that the caller's seq is non-authoritative, so
        a wildly wrong one must produce the same durable result as the
        placeholder. A writer that branched on `SEQ_UNASSIGNED` would fail
        this.
        """
        w = _writer(tmp_path)
        try:
            first = w.append_prepared_at_next_seq(prepared(ordinal=1, seq=999))
            second = w.append_prepared_at_next_seq(
                prepared(ordinal=2, seq=R.SEQ_UNASSIGNED))
            assert first.seq == J.FIRST_RECORD_SEQ
            assert second.seq == J.FIRST_RECORD_SEQ + 1
        finally:
            w.close()

    def test_the_writer_never_branches_on_the_placeholder(self):
        src = pathlib.Path("core/mutation_journal.py").read_text()
        tree = ast.parse(src)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert "SEQ_UNASSIGNED" not in names, (
            "the atomic methods must assign unconditionally; branching on the "
            "placeholder would give callers a value with special meaning")


# ---------------------------------------------------------------------------
# Contract separation
# ---------------------------------------------------------------------------

class TestContractSeparation:

    def test_the_exact_seq_primitives_still_refuse_a_mismatch(self, tmp_path):
        w = _writer(tmp_path)
        try:
            with pytest.raises(J.MutationJournalError, match="never silently"):
                w.append_prepared(prepared(seq=99))
            assert w.state is J.WriterState.READY
            # and still ACCEPT a correct one, so they remain usable
            w.append_prepared(prepared(seq=w.next_seq))
            assert _seqs(w.path) == [1, 2]
        finally:
            w.close()

    def test_the_atomic_methods_never_consult_the_incoming_seq(self):
        """
        Structural companion to P6: no atomic method may compare or read
        `record.seq` before replacing it.
        """
        src = pathlib.Path("core/mutation_journal.py").read_text()
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.FunctionDef)
                    and node.name.endswith("_at_next_seq")):
                continue
            body = ast.unparse(node)
            assert "record._replace(seq=self._next_seq)" in body, node.name
            assert "record.seq ==" not in body, node.name
            assert "SEQ_UNASSIGNED" not in body, node.name

    def test_no_reservation_api_exists(self):
        public = {n for n in dir(J.MutationJournalWriter)
                  if not n.startswith("_")}
        for forbidden in ("reserve_seq", "next_seq_token", "sequence_context",
                          "sequence_lease", "allocate_seq", "append"):
            assert forbidden not in public, forbidden


# ---------------------------------------------------------------------------
# Failure semantics: no sequence is consumed by a failure
# ---------------------------------------------------------------------------

class TestNoSequenceConsumedOnFailure:

    def test_a_malformed_record_consumes_no_sequence(self, tmp_path):
        w = _writer(tmp_path)
        try:
            before = (w.next_seq, os.path.getsize(w.path))
            with pytest.raises(R.JournalRecordError):
                w.append_cancel_prepared_at_next_seq(
                    cancel_prepared(w, target="not-a-uuid"))
            assert (w.next_seq, os.path.getsize(w.path)) == before
            assert w.state is J.WriterState.READY
        finally:
            w.close()

    def test_a_semantic_failure_consumes_no_sequence(self, tmp_path):
        w = _writer(tmp_path)
        try:
            w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            before = (w.next_seq, os.path.getsize(w.path))
            with pytest.raises(J.MutationJournalError):
                w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            assert (w.next_seq, os.path.getsize(w.path)) == before
        finally:
            w.close()

    def test_a_durability_failure_consumes_no_sequence(self, tmp_path,
                                                       monkeypatch):
        w = _writer(tmp_path)
        try:
            monkeypatch.setattr(J.MutationJournalWriter, "_write_all",
                                staticmethod(lambda fd, data: (
                                    _ for _ in ()).throw(OSError("gone"))))
            before = w.next_seq
            with pytest.raises(OSError):
                w.append_prepared_at_next_seq(prepared())
            assert w.next_seq == before
            assert w.state is J.WriterState.POISONED
        finally:
            w.close()

    def test_the_sequence_stays_contiguous_across_failures(self, tmp_path):
        w = _writer(tmp_path)
        try:
            w.append_prepared_at_next_seq(prepared(ordinal=1))
            with pytest.raises(R.JournalRecordError):
                w.append_cancel_prepared_at_next_seq(
                    cancel_prepared(w, target="nope"))
            w.append_prepared_at_next_seq(prepared(ordinal=2))
            assert _seqs(w.path) == [1, 2, 3], "no gap from the failure"
        finally:
            w.close()


class TestReadinessIsCheckedFirst:
    """
    A writer that cannot accept a record must say WHY it cannot, before it
    forms any opinion about the record itself. `_append_payload_locked`
    checks readiness too, so a missing check in an atomic method is
    invisible -- unless the record would ALSO fail a semantic check, in
    which case the caller is told "already recorded" about a journal that
    is really POISONED. Those mean opposite things: one says the journal is
    fine and the call was wrong, the other says bytes may be on disk.
    """

    def _poison(self, w, monkeypatch):
        monkeypatch.setattr(J.MutationJournalWriter, "_write_all",
                            staticmethod(lambda fd, data: (
                                _ for _ in ()).throw(OSError("device"))))
        with pytest.raises(OSError):
            w.append_prepared_at_next_seq(prepared())
        assert w.state is J.WriterState.POISONED

    def test_a_poisoned_writer_reports_poison_not_a_duplicate(
            self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        try:
            w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            self._poison(w, monkeypatch)
            with pytest.raises(J.JournalPoisonedError):
                w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
        finally:
            w.close()

    def test_a_closed_writer_reports_closed_not_a_duplicate(self, tmp_path):
        w = _writer(tmp_path)
        w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
        w.close()
        with pytest.raises(J.MutationJournalError, match="is closed"):
            w.append_cancel_prepared_at_next_seq(cancel_prepared(w))

    def test_the_same_holds_for_a_cancellation_outcome(self, tmp_path):
        w = _writer(tmp_path)
        w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
        w.append_cancel_transition_at_next_seq(cancel_transition(CS.ACKNOWLEDGED))
        w.close()
        # ACKNOWLEDGED is terminal, so this is ALSO an illegal transition.
        with pytest.raises(J.MutationJournalError, match="is closed"):
            w.append_cancel_transition_at_next_seq(
                cancel_transition(CS.REJECTED, prev=CS.ACKNOWLEDGED))


class TestDurableBeforeRemembered:
    """
    THE ORDER WITHIN THE LOCK MATTERS TOO. Holding the lock stops another
    thread seeing a half-finished append, but it does not stop the writer
    remembering a state it never managed to write. If publication happened
    before the durable append and the append then failed, the in-memory map
    would claim an outcome the journal does not contain -- and the honest
    retry of that very outcome would be refused as an illegal transition.
    """

    def _failing_frame(self, monkeypatch):
        calls = {"n": 0}
        real = J.frame_record

        def frame(payload):
            calls["n"] += 1
            if calls["n"] == 1:
                raise R.JournalRecordError("frame refused")
            return real(payload)

        monkeypatch.setattr(J, "frame_record", frame)
        return calls

    def test_a_failed_outcome_is_not_remembered(self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        try:
            w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            self._failing_frame(monkeypatch)

            with pytest.raises(R.JournalRecordError):
                w.append_cancel_transition_at_next_seq(
                    cancel_transition(CS.ACKNOWLEDGED))

            # Nothing durable, nothing remembered -- so the honest retry of
            # the SAME outcome is still a legal PREPARED -> ACKNOWLEDGED.
            assert w.state is J.WriterState.READY
            durable = w.append_cancel_transition_at_next_seq(
                cancel_transition(CS.ACKNOWLEDGED))
            assert durable.prev_state is CS.PREPARED
            assert durable.seq == J.FIRST_RECORD_SEQ + 1
            rows = [p for p in _payloads(w.path)
                    if p["record_type"] == "cancel_transition"]
            assert len(rows) == 1
        finally:
            w.close()

    def test_a_failed_prepared_is_not_remembered(self, tmp_path, monkeypatch):
        w = _writer(tmp_path)
        try:
            self._failing_frame(monkeypatch)
            with pytest.raises(R.JournalRecordError):
                w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            # Not remembered, so this is a first PREPARED, not a duplicate.
            durable = w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
            assert durable.seq == J.FIRST_RECORD_SEQ
        finally:
            w.close()


# ---------------------------------------------------------------------------
# IL3: publication happens under the lock that wrote the record
# ---------------------------------------------------------------------------

class _WindowLock:
    """
    Wraps the writer's real lock and holds open the instant after release.

    On the FIRST release only: release the real lock, hand control to the
    other thread, and wait for it. Anything the winner had NOT yet done when
    it released is therefore observable by the loser -- which is exactly the
    window a publication moved outside the lock would create. No sleeps: the
    handoff is two events.
    """

    def __init__(self, real):
        self._real = real
        self._armed = True
        self.released = threading.Event()
        self.other_done = threading.Event()

    def acquire(self, *a, **k):
        return self._real.acquire(*a, **k)

    def release(self):
        first = self._armed
        self._armed = False
        self._real.release()
        if first:
            self.released.set()
            self.other_done.wait(timeout=10)

    def __enter__(self):
        self._real.acquire()
        return self

    def __exit__(self, *_exc):
        self.release()
        return False


class TestIL3StatePublicationIsInsideTheLock:

    def test_a_duplicate_cannot_slip_through_the_post_release_instant(
            self, tmp_path):
        """
        THE DEFECT THIS WOULD CATCH. If `_cancel_states` were published after
        the lock released, a second caller for the same `cancel_id` would see
        no PREPARED, take the next sequence and durably write a SECOND
        PREPARED -- and replay refuses that journal, so no process could
        resume it. Here the loser runs precisely in that instant and must
        still be refused, leaving exactly one record.
        """
        w = _writer(tmp_path)
        window = _WindowLock(w._lock)
        w._lock = window
        outcomes = []

        def winner():
            try:
                w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
                outcomes.append("A-ok")
            except Exception as exc:                      # noqa: BLE001
                outcomes.append("A-" + type(exc).__name__)

        def loser():
            window.released.wait(timeout=10)
            try:
                w.append_cancel_prepared_at_next_seq(cancel_prepared(w))
                outcomes.append("B-ok")
            except Exception as exc:                      # noqa: BLE001
                outcomes.append("B-" + type(exc).__name__)
            finally:
                window.other_done.set()

        threads = [threading.Thread(target=winner),
                   threading.Thread(target=loser)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not [t for t in threads if t.is_alive()], "deadlock"

        w._lock = window._real
        path, mode = w.path, w.mode
        w.close()

        assert sorted(outcomes) == ["A-ok", "B-MutationJournalError"], outcomes
        durable = [p for p in _payloads(path)
                   if p["record_type"] == "cancel_prepared"]
        assert len(durable) == 1, "a duplicate PREPARED reached the journal"

        # And the journal it produced is readable, which a duplicate is not.
        resumed = RP.resume_journal(mode=mode, account_id=ACCOUNT, path=path)
        try:
            assert resumed.result.cancel_states[CID_A].state is CS.PREPARED
        finally:
            resumed.writer.close()

    def test_publication_is_structurally_inside_the_critical_section(self):
        """
        A companion, not a replacement: the behavioural test above is the
        primary proof. This one fails faster and says why.
        """
        src = pathlib.Path("core/mutation_journal.py").read_text()
        tree = ast.parse(src)
        for name in ("append_cancel_prepared",
                     "append_cancel_prepared_at_next_seq",
                     "append_cancel_transition",
                     "append_cancel_transition_at_next_seq"):
            fn = [n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == name][0]
            withs = [n for n in fn.body if isinstance(n, ast.With)]
            assert len(withs) == 1, name
            inside = ast.unparse(withs[0])
            assert "_publish_cancel_" in inside, name
            # nothing may follow the critical section except `return`
            after = [n for n in fn.body if not isinstance(n, (ast.With,))]
            for node in after:
                assert isinstance(node, (ast.Expr, ast.Assign)), (name, node)


# ---------------------------------------------------------------------------
# Production caller census -- GATE E is only closed if this is zero
# ---------------------------------------------------------------------------

def _core_modules():
    return sorted(pathlib.Path("core").glob("*.py"))


class TestProductionCallerCensus:

    RAW = ("append_prepared", "append_transition",
           "append_cancel_prepared", "append_cancel_transition")

    def test_no_production_module_reads_the_journal_sequence(self):
        """
        THE COMPLETION CONDITION. A writer that allocates safely is not
        closure while business code still derives a sequence itself.
        `mutation_journal.py` owns the number; `mutation_journal_replay.py`
        computes it from the bytes it verified and hands it to `_adopt`.
        Nothing else may read it.
        """
        allowed = {"mutation_journal.py", "mutation_journal_replay.py"}
        # O3 (owner-approved): EXACTLY ONE read outside the journal layer --
        # startup step 7a's stale guard, the verified startup replay's
        # `next_seq`, passed as `expected_next_seq` (the writer re-compares
        # it under its lock and refuses before any byte). Any other read,
        # anywhere, fails; the sanction is by (module, function, expression).
        sanctioned = [("orchestrator.py", "_open_process_epoch",
                       "replay.next_seq")]
        offenders = []
        for f in _core_modules():
            if f.name in allowed:
                continue
            tree = ast.parse(f.read_text())
            owner = {}
            for fn in ast.walk(tree):                 # innermost wins
                if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for n in ast.walk(fn):
                        owner[id(n)] = fn.name
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == "next_seq":
                    offenders.append((f.name, owner.get(id(node)),
                                      ast.unparse(node)))
        assert offenders == sanctioned, offenders

    def test_no_production_module_names_an_exact_seq_primitive(self):
        """
        The raw primitives remain for low-level and test use; business logic
        must go through the atomic forms so the journal owns allocation.

        ATTRIBUTES, NOT JUST CALLS. `handler = writer.append_prepared` is
        the same defect one statement later, and a call-only census reports
        zero offenders while a module holds the bound method. Definitions
        live in the writer itself, which is excluded, so nothing here
        self-matches.
        """
        offenders = []
        for f in _core_modules():
            if f.name == "mutation_journal.py":
                continue
            for node in ast.walk(ast.parse(f.read_text())):
                if isinstance(node, ast.Attribute) and node.attr in self.RAW:
                    offenders.append((f.name, node.attr, node.lineno))
        assert offenders == [], offenders

    #: Who may call each atomic append, keyed BY METHOD. Keying by module
    #: instead would let either boundary call anything the other can, and
    #: the separation is the point: a submission boundary that could write
    #: a cancellation record has stopped meaning what its name says.
    #:
    #: THE CANCEL TRANSITION FORM HAS TWO CALLERS AND THE PREPARED FORM
    #: HAS ONE. Opening a cancellation and describing one are different
    #: powers: the startup reconciler appends outcomes for obligations it
    #: only READ about, so it needs the transition form and must never
    #: reach the PREPARED form. Per-method keying is what makes that
    #: expressible at all.
    ATOMIC_CALLERS = {
        "append_prepared_at_next_seq": {"submission_boundary.py"},
        "append_transition_at_next_seq": {"submission_boundary.py"},
        "append_cancel_prepared_at_next_seq": {"cancel_boundary.py"},
        "append_cancel_transition_at_next_seq": {"cancel_boundary.py",
                                                 "cancel_reconciler.py"},
        # Circuit-breaker L0: the risk-off worker's durable baseline store
        # is the ONE caller of the baseline append. It is not a mutation
        # boundary and gains none of the four methods above.
        "append_risk_baseline_at_next_seq": {"risk_off_worker.py"},
        # Circuit-breaker L2-B: the trip coordinator's journal store is the
        # ONE caller of the accepted-trip append. Not a mutation boundary.
        "append_risk_trip_accepted_at_next_seq": {"risk_trip_coordinator.py"},
        # Circuit-breaker L2-D2B: the protected liquidation boundary is the
        # ONE caller of BOTH liquidation appends -- the PREPARED before its
        # one adapter call and the outcome after it. Nothing else may open
        # or describe a liquidation attempt.
        "append_liquidation_prepared_at_next_seq": {"liquidation_boundary.py"},
        "append_liquidation_outcome_at_next_seq": {"liquidation_boundary.py"},
        # Circuit-breaker L2-R2: the read-only recovery reader is the ONE
        # caller of the non-resolving recovery-observation append. It can
        # open no attempt and record no outcome.
        "append_liquidation_recovery_observation_at_next_seq": {
            "liquidation_recovery.py"},
        # F17: the observation recorder is the ONE caller of the
        # non-resolving submission-observation append.
        "append_submission_observation_at_next_seq": {
            "submission_observation_recorder.py"},
        # F17 S1 Stage 1: the determination pass is the ONE caller of the
        # check-only, non-discharging determination append.
        "append_submission_determination_at_next_seq": {
            "submission_determination.py"},
        # FULL D8: the shutdown coordinator is the ONE caller of each of the
        # eight D8 atomic appends (the epoch through `append_process_epoch`;
        # the other seven passed by reference to its pre-armed append gate).
        "append_process_epoch_opened_at_next_seq": {"d8_shutdown.py"},
        "append_d8_pass_opened_at_next_seq": {"d8_shutdown.py"},
        "append_d8_pass_not_run_at_next_seq": {"d8_shutdown.py"},
        "append_d8_target_admitted_at_next_seq": {"d8_shutdown.py"},
        "append_d8_target_skip_at_next_seq": {"d8_shutdown.py"},
        "append_d8_cancel_prepared_at_next_seq": {"d8_shutdown.py"},
        "append_d8_cancel_transition_at_next_seq": {"d8_shutdown.py"},
        "append_d8_pass_closed_at_next_seq": {"d8_shutdown.py"},
    }

    def test_each_boundary_is_the_only_caller_of_its_atomic_api(self):
        """
        WAS "the boundary is the only atomic caller", singular, when
        `SubmissionBoundary` was the only one, then two boundaries each
        owning a pair. The census is still per-method rather than a pooled
        allowlist, which is what lets the ONE method that legitimately
        gained a second caller gain it without loosening the other three.
        """
        callers = {}
        for f in _core_modules():
            if f.name == "mutation_journal.py":
                continue
            # STRENGTHENED (owner-approved, FULL D8 row 30): count every LOAD
            # of an `*_at_next_seq` attribute -- a call OR a bound-method
            # reference handed elsewhere -- so passing the method to a
            # wrapper cannot hide a caller.
            for node in ast.walk(ast.parse(f.read_text())):
                if (isinstance(node, ast.Attribute)
                        and isinstance(node.ctx, ast.Load)
                        and node.attr.endswith("_at_next_seq")):
                    callers.setdefault(node.attr, set()).add(f.name)
        assert callers == self.ATOMIC_CALLERS, callers
        # inline negative control: a reference-only use IS detected
        probe = ast.parse("def f(w, g):\n    g(w.append_x_at_next_seq, 1)\n")
        assert [n.attr for n in ast.walk(probe)
                if isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Load)
                and n.attr.endswith("_at_next_seq")] == ["append_x_at_next_seq"]

    def test_the_atomic_caller_map_is_pinned_by_value(self):
        """
        Widening a boundary's reach must be a visible edit to this map.

        ONE METHOD NOW HAS TWO CALLERS, and the blanket `len == 1` is
        replaced by per-method counts rather than dropped. Appending a
        cancellation OUTCOME is legitimately done from two places -- the
        boundary, for an attempt it just made, and the startup reconciler,
        for one it only read about. The other three APIs keep their single
        caller, asserted individually, so a third caller anywhere still
        fails here.
        """
        assert self.ATOMIC_CALLERS == {
            "append_prepared_at_next_seq": {"submission_boundary.py"},
            "append_transition_at_next_seq": {"submission_boundary.py"},
            "append_cancel_prepared_at_next_seq": {"cancel_boundary.py"},
            "append_cancel_transition_at_next_seq": {"cancel_boundary.py",
                                                     "cancel_reconciler.py"},
            "append_risk_baseline_at_next_seq": {"risk_off_worker.py"},
            "append_risk_trip_accepted_at_next_seq": {
                "risk_trip_coordinator.py"},
            "append_liquidation_prepared_at_next_seq": {
                "liquidation_boundary.py"},
            "append_liquidation_outcome_at_next_seq": {
                "liquidation_boundary.py"},
            "append_liquidation_recovery_observation_at_next_seq": {
                "liquidation_recovery.py"},
            "append_submission_observation_at_next_seq": {
                "submission_observation_recorder.py"},
            "append_submission_determination_at_next_seq": {
                "submission_determination.py"},
            # FULL D8 (row 30, consequential): the same eight, by value.
            "append_process_epoch_opened_at_next_seq": {"d8_shutdown.py"},
            "append_d8_pass_opened_at_next_seq": {"d8_shutdown.py"},
            "append_d8_pass_not_run_at_next_seq": {"d8_shutdown.py"},
            "append_d8_target_admitted_at_next_seq": {"d8_shutdown.py"},
            "append_d8_target_skip_at_next_seq": {"d8_shutdown.py"},
            "append_d8_cancel_prepared_at_next_seq": {"d8_shutdown.py"},
            "append_d8_cancel_transition_at_next_seq": {"d8_shutdown.py"},
            "append_d8_pass_closed_at_next_seq": {"d8_shutdown.py"},
        }
        for method in ("append_prepared_at_next_seq",
                       "append_transition_at_next_seq",
                       "append_cancel_prepared_at_next_seq",
                       "append_risk_baseline_at_next_seq",
                       "append_risk_trip_accepted_at_next_seq",
                       "append_submission_observation_at_next_seq",
                       "append_submission_determination_at_next_seq"):
            assert len(self.ATOMIC_CALLERS[method]) == 1, method
        assert len(
            self.ATOMIC_CALLERS["append_cancel_transition_at_next_seq"]) == 2

    def test_the_cancel_atomic_api_has_exactly_one_caller(self):
        """
        WAS "still has no production caller", then "exactly one". Both
        were true when written. The TRANSITION form now has exactly two,
        and the PREPARED form still has exactly one -- which is the
        distinction worth pinning: a cancellation may be DESCRIBED by the
        boundary that attempted it or by the startup reconciler that later
        read its target, but it may only be OPENED by the boundary.

        AST, NOT RAW TEXT, and that is a real change: the previous form
        matched the symbol anywhere in the file, so a docstring naming the
        method would have counted as a caller.
        """
        callers = {}
        for f in _core_modules():
            if f.name == "mutation_journal.py":
                continue
            attrs = {n.attr for n in ast.walk(ast.parse(f.read_text()))
                     if isinstance(n, ast.Attribute)}
            for symbol in ("append_cancel_prepared_at_next_seq",
                           "append_cancel_transition_at_next_seq"):
                if symbol in attrs:
                    callers.setdefault(symbol, set()).add(f.name)
        assert callers == {
            "append_cancel_prepared_at_next_seq": {"cancel_boundary.py"},
            "append_cancel_transition_at_next_seq": {"cancel_boundary.py",
                                                     "cancel_reconciler.py"},
        }, callers

    def test_seq_unassigned_is_used_only_where_expected(self):
        """
        The placeholder is a caller-side marker. Only the module that DEFINES
        it and the boundaries that hand drafts to the journal may name it;
        anywhere else would mean some other module has opinions about
        sequences again. Store context is the definition, so it is excluded
        rather than counted as a use.

        THE COUNTS ARE PART OF THE GUARD. Each boundary builds exactly two
        drafts -- a PREPARED record and an outcome record -- so the census
        pins how many times each may name the placeholder. Without that, a
        sanctioned module could start constructing arbitrary drafts and the
        set would still look correct.

        THE STARTUP RECONCILER IS THE THIRD NAMED USER, AND IT BUILDS ONE
        DRAFT, not two. It appends only outcomes, so a second occurrence
        there would mean it had learned to open a cancellation -- which is
        exactly what the count is for. Using the placeholder at all is the
        point: it is how the module stays out of sequence allocation, and
        `test_no_production_module_reads_the_journal_sequence` separately
        proves it never reads `next_seq` instead.
        """
        users = []
        for f in _core_modules():
            if f.name == "mutation_journal_record.py":
                continue                      # the definition, not a use
            for node in ast.walk(ast.parse(f.read_text())):
                if (isinstance(node, ast.Name) and node.id == "SEQ_UNASSIGNED"
                        and isinstance(node.ctx, ast.Load)):
                    users.append(f.name)
        assert sorted(set(users)) == ["cancel_boundary.py",
                                      "cancel_reconciler.py",
                                      "liquidation_boundary.py",
                                      "liquidation_recovery.py",
                                      "risk_off_worker.py",
                                      "risk_trip_coordinator.py",
                                      "submission_boundary.py",
                                      "submission_determination.py",
                                      "submission_observation_recorder.py"
                                      ], users
        assert users.count("submission_boundary.py") == 2, (
            "exactly two drafts: the PREPARED record and the transition")
        assert users.count("cancel_boundary.py") == 2, (
            "exactly two drafts: the cancel PREPARED and its outcome")
        assert users.count("cancel_reconciler.py") == 1, (
            "exactly one draft: the outcome. The reconciler never OPENS a "
            "cancellation, so a second here would be a real widening")
        # Circuit-breaker L0: the baseline store builds ONE draft kind, the
        # risk-baseline record, and nothing else.
        assert users.count("risk_off_worker.py") == 1, (
            "exactly one draft: the risk baseline")
        # Circuit-breaker L2-B: the coordinator builds ONE draft kind, the
        # accepted-trip record.
        assert users.count("risk_trip_coordinator.py") == 1, (
            "exactly one draft: the accepted risk trip")
        # Circuit-breaker L2-D2B: exactly two drafts, the liquidation
        # PREPARED and its outcome (the minimal-AMBIGUOUS fallback reuses
        # the outcome draft's fields rather than naming the placeholder).
        assert users.count("liquidation_boundary.py") == 2, (
            "exactly two drafts: the liquidation PREPARED and its outcome")
        # Circuit-breaker L2-R2: the recovery reader builds ONE draft kind,
        # the non-resolving recovery observation.
        assert users.count("liquidation_recovery.py") == 1, (
            "exactly one draft: the recovery observation")
        # F17: the observation recorder builds ONE draft kind, the
        # non-resolving submission observation.
        assert users.count("submission_observation_recorder.py") == 1, (
            "exactly one draft: the submission observation")
        # F17 S1 Stage 1: the determination pass builds ONE draft kind, the
        # check-only, non-discharging submission determination.
        assert users.count("submission_determination.py") == 1, (
            "exactly one draft: the submission determination")

    def test_the_defining_module_only_defines_it(self):
        tree = ast.parse(pathlib.Path(
            "core/mutation_journal_record.py").read_text())
        loads = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Name) and n.id == "SEQ_UNASSIGNED"
                 and isinstance(n.ctx, ast.Load)]
        assert loads == [], "the record module must not consume its own marker"
        assert "SEQ_UNASSIGNED" in R.__all__
