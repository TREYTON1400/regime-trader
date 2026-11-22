"""
R-W1 (OD-2): journal writer failure containment, at every one of the 16
append sites.

THE PROTOCOL UNDER TEST. Inside the one writer critical section an append
validates, ARMS (`WriterState.ARMED`) as the last statement before its first
byte, writes, passes the durability barrier, advances the sequence,
publishes its family state, and only then COMMITS back to READY. Any
interruption anywhere after the arm -- including a second interruption
inside the exception handler -- leaves the writer ARMED, and an ARMED writer
refuses every later append (`JournalPoisonedError`) until a verified restart
and fresh replay. Close never erases ARMED or POISONED.

Two kinds of evidence, deliberately both:

  * STRUCTURE (AST census): arm before write, barrier before sequence
    advance, every publication before the commit, nothing but `return`
    after it, the input snapshot before the lock, exactly one ARMED store
    and two READY stores.
  * BEHAVIOUR, per site and per window, with PROOF THAT EACH INJECTION
    FIRED: I2 armed-before-write, I5 after the REAL barrier returned with
    `_poison` interrupted, I6 at the first publication statement, I7 at the
    READY store inside `_commit_locked`. Each case records the bytes, a
    fresh verified replay of a byte copy, the writer state, and that a later
    append is refused without changing a byte.
"""
from __future__ import annotations

import ast
import inspect
import pathlib

import pytest

import core.mutation_journal as J
import tests.journal_fault_injection as FI
from core.mutation_journal import (
    JournalPoisonedError,
    MutationJournalError,
    WriterState,
)
from core.mutation_journal_replay import resume_journal

SITE_NAMES = sorted(FI.SITES)
#: FULL D8: the eight D8 atomic appends are helper sites too. STRUCTURAL
#: shape tests cover them here; their behavioural fault matrix is the 8x6
#: Q1-X matrix in tests/test_d8_q1x_append_faults.py (the fault-injection
#: helper module is outside this change's path set).
D8_SITE_NAMES = sorted([
    "append_process_epoch_opened_at_next_seq",
    "append_d8_pass_opened_at_next_seq",
    "append_d8_pass_not_run_at_next_seq",
    "append_d8_target_admitted_at_next_seq",
    "append_d8_target_skip_at_next_seq",
    "append_d8_cancel_prepared_at_next_seq",
    "append_d8_cancel_transition_at_next_seq",
    "append_d8_pass_closed_at_next_seq",
])
STRUCTURAL_SITE_NAMES = sorted(SITE_NAMES + D8_SITE_NAMES)
WINDOWS = ("I2_armed_before_write", "I5_post_barrier_poison_interrupted",
           "I6_publication", "I7_commit_store")
CASES = [(s, w) for s in SITE_NAMES for w in WINDOWS
         if not (s == "_append_payload" and w == "I6_publication")]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    import socket

    def _boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket, "create_connection", _boom)
    monkeypatch.setattr(socket.socket, "connect", _boom)


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def _writer_class():
    tree = ast.parse(pathlib.Path(J.__file__).read_text())
    return [n for n in tree.body if isinstance(n, ast.ClassDef)
            and n.name == "MutationJournalWriter"][0]


def _methods():
    return {f.name: f for f in _writer_class().body
            if isinstance(f, ast.FunctionDef)}


def _calls(node, name):
    return [c for c in ast.walk(node) if isinstance(c, ast.Call)
            and ast.unparse(c.func) == name]


def _site_block(fn):
    """The statement list holding the helper call (a `try` body if any)."""
    with_stmt = [s for s in fn.body if isinstance(s, ast.With)]
    assert len(with_stmt) == 1, fn.name
    block = with_stmt[0].body
    for stmt in block:
        if isinstance(stmt, ast.Try) and any(
                FI._is_call(t, "self._append_payload_locked")
                for t in stmt.body):
            return with_stmt[0], stmt.body
    return with_stmt[0], block


class TestStructure:

    def test_exactly_sixteen_helper_sites(self):
        sites = sorted(name for name, fn in _methods().items()
                       if name != "_append_payload_locked"
                       and _calls(fn, "self._append_payload_locked"))
        assert len(D8_SITE_NAMES) == 8 and len(SITE_NAMES) == 16
        assert sites == STRUCTURAL_SITE_NAMES

    def test_arm_is_the_last_statement_before_the_first_write(self):
        helper = _methods()["_append_payload_locked"]
        arms = [s.lineno for s in ast.walk(helper)
                if isinstance(s, ast.Assign)
                and ast.unparse(s.targets[0]) == "self._state"
                and ast.unparse(s.value) == "WriterState.ARMED"]
        writes = [c.lineno for c in _calls(helper, "self._write_all")]
        barriers = [c.lineno for c in _calls(helper, "_durability_barrier")]
        advances = [s.lineno for s in ast.walk(helper)
                    if isinstance(s, ast.Assign)
                    and ast.unparse(s.targets[0]) == "self._next_seq"]
        assert len(arms) == 1 and len(writes) == 1
        assert arms[0] < writes[0] < barriers[0] < advances[0]
        # Everything that can refuse without writing comes before the arm.
        for name in ("self._require_ready", "frame_record"):
            assert all(c.lineno < arms[0] for c in _calls(helper, name))

    @pytest.mark.parametrize("site", STRUCTURAL_SITE_NAMES)
    def test_commit_follows_every_publication_and_only_return_after(
            self, site):
        fn = _methods()[site]
        with_stmt, block = _site_block(fn)
        index = [i for i, s in enumerate(block)
                 if FI._is_call(s, "self._append_payload_locked")]
        assert len(index) == 1, site
        after = block[index[0] + 1:]
        commits = [i for i, s in enumerate(after)
                   if FI._is_call(s, "self._commit_locked")]
        assert len(commits) == 1, site
        tail = after[commits[0] + 1:]
        assert all(isinstance(s, ast.Return) for s in tail), site
        # Every statement between the helper and the commit is publication,
        # and there is no commit-free path out of the block.
        assert all(not isinstance(s, ast.Return)
                   for s in after[:commits[0]]), site

    @pytest.mark.parametrize("site", STRUCTURAL_SITE_NAMES)
    def test_input_snapshot_precedes_the_lock(self, site):
        fn = _methods()[site]
        with_stmt, _ = _site_block(fn)
        snaps = [c.lineno for c in ast.walk(fn) if isinstance(c, ast.Call)
                 and ast.unparse(c.func).startswith("_rw1_canonical_")]
        assert len(snaps) == 1 and snaps[0] < with_stmt.lineno, site

    def test_ready_and_armed_stores_are_exactly_where_designed(self):
        stores = {}
        for name, fn in _methods().items():
            for s in ast.walk(fn):
                if isinstance(s, ast.Assign) \
                        and ast.unparse(s.targets[0]) == "self._state":
                    stores.setdefault(ast.unparse(s.value), []).append(name)
        assert sorted(stores["WriterState.READY"]) == ["__init__",
                                                       "_commit_locked"]
        assert stores["WriterState.ARMED"] == ["_append_payload_locked"]

    def test_journal_bytes_are_written_only_by_create_and_the_helper(self):
        users = sorted(name for name, fn in _methods().items()
                       if _calls(fn, "self._write_all")
                       or _calls(fn, "cls._write_all"))
        assert users == ["_append_payload_locked", "create"]

    def test_close_never_erases_unresolved_durability(self):
        src = inspect.getsource(J.MutationJournalWriter.close)
        assert "WriterState.ARMED" in src and "WriterState.POISONED" in src


# ---------------------------------------------------------------------------
# Behaviour: controls, then every site x window
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("site", SITE_NAMES)
def test_control_unfaulted_append_commits_ready(tmp_path, site):
    s = FI.SITES[site](tmp_path)
    try:
        before = s.writer.next_seq
        s.op()
        assert s.writer.state is WriterState.READY
        assert s.writer.durability_unresolved is False
        verdict, replay_next = FI.replay_copy(s.path, s.base, s.account)
        assert (verdict, replay_next) == ("OK", before + 1)
        assert s.writer.next_seq == before + 1
    finally:
        s.close()


def _inject(site, window, s):
    """Run the faulted append; return the proof that the fault fired."""
    with FI.PoisonFault(s.writer) as poison:
        if window == "I5_post_barrier_poison_interrupted":
            fault = FI.BarrierFault()
            with pytest.raises(FI.Inject):
                with fault:
                    s.op()
            proof = fault.returned
        else:
            if window == "I2_armed_before_write":
                code = J.MutationJournalWriter._append_payload_locked.__code__
                line = FI.write_line()
            elif window == "I6_publication":
                code = getattr(J.MutationJournalWriter, site).__code__
                line = FI.publication_line(site)
            else:
                code = J.MutationJournalWriter._commit_locked.__code__
                line = FI.commit_store_line()
            fault = FI.LineFault(code, line)
            with pytest.raises(FI.Inject):
                with fault:
                    s.op()
            proof = fault.fired
    return proof, poison.entered


@pytest.mark.parametrize("site,window", CASES)
def test_fault_leaves_writer_armed_and_refusing(tmp_path, site, window):
    s = FI.SITES[site](tmp_path)
    closed = False
    try:
        before_sha, before_seq = FI.sha(s.path), s.writer.next_seq
        fired, poison_entered = _inject(site, window, s)
        assert fired is True, "the injection did not fire"
        if window in ("I2_armed_before_write",
                      "I5_post_barrier_poison_interrupted"):
            # the handler ran and its poisoning was interrupted
            assert poison_entered == 1

        # The writer is ARMED -- never READY with stale state.
        assert s.writer.state is WriterState.ARMED
        assert s.writer.durability_unresolved is True

        verdict, replay_next = FI.replay_copy(s.path, s.base, s.account)
        assert verdict == "OK"
        if window == "I2_armed_before_write":
            assert FI.sha(s.path) == before_sha       # no byte written
            assert replay_next == before_seq
        else:
            assert FI.sha(s.path) != before_sha       # the record is durable
            assert replay_next == before_seq + 1

        # Every later append is refused, with no byte changed.
        held = FI.sha(s.path)
        with pytest.raises(JournalPoisonedError, match="ARMED"):
            FI.reuse_probe(s.writer)
        assert FI.sha(s.path) == held
        assert FI.replay_copy(s.path, s.base, s.account)[0] == "OK"

        # Close never erases the unresolved state.
        s.close()
        closed = True
        assert s.writer._state is WriterState.ARMED
    finally:
        if not closed:
            s.close()


def test_append_payload_has_no_publication_statement():
    """Its only post-helper statement is the commit (covered by I7)."""
    assert FI.publication_line("_append_payload") is None


def test_verified_restart_is_the_only_way_back(tmp_path):
    s = FI.SITES["append_prepared_at_next_seq"](tmp_path)
    before = s.writer.next_seq
    with FI.PoisonFault(s.writer), pytest.raises(FI.Inject):
        with FI.BarrierFault():
            s.op()
    assert s.writer.state is WriterState.ARMED
    s.close()
    resumed = resume_journal(mode=FI.PAPER, account_id=s.account,
                             base=s.base, path=s.path)
    try:
        assert resumed.writer.state is WriterState.READY
        assert resumed.result.next_seq == before + 1
        FI.reuse_probe(resumed.writer)                # appends again
    finally:
        resumed.writer.close()


# ---------------------------------------------------------------------------
# Refusals that must stay non-poisoning, and the commit check
# ---------------------------------------------------------------------------

def test_validation_refusal_does_not_arm(tmp_path):
    import tests.test_cancel_journal_writer as CW
    s = FI.SITES["append_cancel_prepared_at_next_seq"](tmp_path)
    try:
        before = FI.sha(s.path)
        bad = CW.prepared(s.writer, fingerprint="0" * 32)
        with pytest.raises(MutationJournalError):
            s.writer.append_cancel_prepared_at_next_seq(bad)
        assert s.writer.state is WriterState.READY
        assert FI.sha(s.path) == before
        s.op()                                        # still usable
        assert s.writer.state is WriterState.READY
    finally:
        s.close()


def test_commit_with_a_mismatched_sequence_poisons(tmp_path):
    s = FI.SITES["append_prepared_at_next_seq"](tmp_path)
    try:
        with s.writer._lock:
            s.writer._state = WriterState.ARMED
            with pytest.raises(MutationJournalError, match="commit refused"):
                s.writer._commit_locked(s.writer._next_seq + 5)
        assert s.writer.state is WriterState.POISONED
    finally:
        s.close()


def test_commit_refuses_a_writer_that_is_not_armed(tmp_path):
    s = FI.SITES["append_prepared_at_next_seq"](tmp_path)
    try:
        with s.writer._lock:
            with pytest.raises(MutationJournalError, match="commit refused"):
                s.writer._commit_locked(s.writer._next_seq - 1)
        assert s.writer.state is WriterState.POISONED
    finally:
        s.close()
