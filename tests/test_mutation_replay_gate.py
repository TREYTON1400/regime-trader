"""
tests/test_mutation_replay_gate.py -- F17-5: the replay eligibility gate.

Offline only. Real journals under `tmp_path`, driven through the real
session/replay APIs; an autouse guard hard-fails any socket.

WHAT THIS SLICE LANDS. One classification: does an already-open journal
record unfinished business? `reconciliation` non-empty means new mutations
must wait; empty means the journal is clear. Nothing in production calls it
-- a census below pins ZERO production consumers, because the moment one
appears this stops being an unwired policy slice.

WHY THE JOURNALS ARE REAL. The load-bearing claim is about which STATES owe
a reconciliation, and that is the replay layer's answer, not the gate's. A
handcrafted `ReplayResult` would let this file assert whatever it liked
about `reconciliation` while proving nothing about what a real
PREPARED-then-AMBIGUOUS history actually replays to. So every state below is
reached by appending real records through the real writer, closing, and
resuming through `open_journal_session`.

THE ONE TEMPTING MISTAKE THIS FILE EXISTS TO PREVENT. A lookup that
reported an order ABSENT reads like good news. It is not: it records what
one non-strongly-consistent observation said, not what is true, and the
state is deliberately non-terminal so a later positive lookup can correct
it. `test_18` pins that it blocks.
"""

import ast
import pathlib
import socket
import time
from datetime import datetime, timezone

import pytest

from core.mutation_journal import JournalMode, MutationJournalWriter
from core.mutation_journal_record import (
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    RECONCILIATION_STATES,
    TERMINAL_STATES,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_session import (
    JournalOrigin,
    JournalSession,
    open_journal_session,
)
from core.mutation_replay_gate import (
    ReplayEligibility,
    ReplayEligibilityVerdict,
    classify_replay_eligibility,
)
from core.order_intent import IntentKind, new_intent

from tests import f17_tripwire as tw


# ---------------------------------------------------------------------------
# Offline guard
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def _refuse(*_a, **_k):
        raise AssertionError("network access attempted in an offline test")
    monkeypatch.setattr(socket.socket, "connect", _refuse, raising=True)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse, raising=True)
    monkeypatch.setattr(time, "sleep", lambda *_a, **_k: None)
    yield


# ---------------------------------------------------------------------------
# Scaffolding
# ---------------------------------------------------------------------------

UTC = timezone.utc
NOW = datetime(2026, 9, 14, 17, 30, 0, tzinfo=UTC)
ACCOUNT = "acct-test-0001"

#: Distinct canonical uuid4 texts, one per intent a test needs.
TRADES = tuple(
    "1111111%d-2222-4333-8444-555555555555" % i for i in range(8)
)

GATE = "core/mutation_replay_gate.py"


def _repo_root():
    return pathlib.Path(__file__).resolve().parent.parent


def _source(relpath):
    return (_repo_root() / relpath).read_text()


def _code_only(relpath=GATE):
    """
    The module's source with every docstring and comment removed.

    The gate's docstrings deliberately NAME what it does not do -- it does
    not open a journal, does not reach a broker, does not grant a permit. A
    whole-file substring ban would fail on the explanation and pass on
    deleting it, so the structural assertions below run against CODE.
    """
    tree = ast.parse(_source(relpath))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if (isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
    return ast.unparse(ast.fix_missing_locations(tree))


def _called(relpath=GATE):
    """Every function/method name the module actually calls."""
    tree = ast.parse(_source(relpath))
    return {n.func.id if isinstance(n.func, ast.Name)
            else getattr(n.func, "attr", "")
            for n in ast.walk(tree) if isinstance(n, ast.Call)}


def _referenced(relpath=GATE):
    """Every name and attribute the module's code touches."""
    tree = ast.parse(_source(relpath))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Attribute):
            names.add(n.attr)
        elif isinstance(n, ast.ImportFrom):
            names.add(n.module or "")
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.Import):
            names.update(a.name for a in n.names)
        elif isinstance(n, ast.keyword) and n.arg:
            names.add(n.arg)
    return names


def _path(tmp_path):
    return str(tmp_path / "mj" / "paper" / "journal.jsonl")


def _create(tmp_path, account_id=ACCOUNT):
    """A genuinely new journal under *tmp_path*. Caller closes it."""
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=account_id,
        base=str(tmp_path), path=_path(tmp_path), allow_create=True)


def _resume(tmp_path, account_id=ACCOUNT):
    """Resume the journal at *tmp_path* through the real API."""
    return open_journal_session(
        mode=JournalMode.PAPER, account_id=account_id,
        base=str(tmp_path), path=_path(tmp_path), allow_create=False)


def _prepare(writer, trade_id, kind=IntentKind.ENTRY):
    """Append one real PREPARED record; return it."""
    record = new_prepared_record(
        new_intent(trade_id, kind, 1),
        symbol="SPY", side=JournalSide.BUY,
        order_type=JournalOrderType.LIMIT,
        time_in_force=JournalTimeInForce.DAY,
        created_at=NOW, seq=writer.next_seq, qty=10.0, limit_price=100.05)
    writer.append_prepared(record)
    return record


def _transition(writer, client_order_id, prev, state, broker_order_id=None):
    """Append one real transition through the legal-edge validator."""
    writer.append_transition(new_transition_record(
        client_order_id=client_order_id, seq=writer.next_seq,
        prev_state=prev, state=state, transition_at=NOW,
        broker_order_id=broker_order_id))


def _write_history(tmp_path, builder):
    """
    Create a journal, let *builder* append real records, then close it.

    Returns whatever *builder* returned, so a test can keep the exact
    identities it created and compare them to what replay reports.
    """
    session = _create(tmp_path)
    try:
        return builder(session.writer)
    finally:
        session.close()


def _snapshot(tmp_path):
    """Everything a pure classification must leave untouched."""
    journal = pathlib.Path(_path(tmp_path))
    return {
        "bytes": journal.read_bytes(),
        "tree": sorted(p.relative_to(tmp_path).as_posix()
                       for p in tmp_path.rglob("*")),
    }


# ===========================================================================
# 1-5  CREATED AND RESUMED-CLEAR
# ===========================================================================

class TestSafeCases:

    def test_01_a_created_session_is_safe(self, tmp_path):
        """A journal this process just made has no history to owe."""
        session = _create(tmp_path)
        try:
            assert session.origin is JournalOrigin.CREATED
            assert session.replay is None
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_client_order_ids == ()
        finally:
            session.close()

    def test_02_a_resumed_empty_journal_is_safe(self, tmp_path):
        """Resumed through the real API, with nothing ever appended."""
        _create(tmp_path).close()
        session = _resume(tmp_path)
        try:
            assert session.origin is JournalOrigin.RESUMED
            assert session.replay is not None
            assert session.replay.reconciliation == ()
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_client_order_ids == ()
        finally:
            session.close()

    def test_03_a_resumed_rejected_history_is_safe(self, tmp_path):
        """REJECTED is terminal: never applied, nothing to reconcile."""
        def build(writer):
            record = _prepare(writer, TRADES[0])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED, JournalState.REJECTED)
            return record
        _write_history(tmp_path, build)
        session = _resume(tmp_path)
        try:
            assert session.replay.terminal != ()
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_client_order_ids == ()
        finally:
            session.close()

    def test_04_a_resumed_closed_history_is_safe(self, tmp_path):
        def build(writer):
            record = _prepare(writer, TRADES[1])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED, JournalState.ACKNOWLEDGED,
                        broker_order_id="broker-1")
            _transition(writer, record.client_order_id,
                        JournalState.ACKNOWLEDGED, JournalState.CLOSED)
            return record
        _write_history(tmp_path, build)
        session = _resume(tmp_path)
        try:
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        finally:
            session.close()

    def test_05_an_acknowledged_history_is_not_blocking(self, tmp_path):
        """
        THE DELIBERATE GAP. ACKNOWLEDGED is in NEITHER
        `RECONCILIATION_STATES` nor `TERMINAL_STATES`: the order's existence
        is established and its id is known, so nothing is owed -- but its
        disposition is still open, which is R2-B3a's question. This pins
        that the gap is intentional and that the gate does not invent a
        block from it.
        """
        def build(writer):
            record = _prepare(writer, TRADES[2])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED, JournalState.ACKNOWLEDGED,
                        broker_order_id="broker-2")
            return record
        record = _write_history(tmp_path, build)
        session = _resume(tmp_path)
        try:
            replay = session.replay
            assert replay.acknowledged == (record.client_order_id,)
            assert record.client_order_id not in replay.reconciliation
            assert record.client_order_id not in replay.terminal
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        finally:
            session.close()


# ===========================================================================
# 6-9  EACH BLOCKING STATE, REACHED THROUGH REAL REPLAY
# ===========================================================================

class TestBlockingStates:

    def _blocked(self, tmp_path, builder):
        record = _write_history(tmp_path, builder)
        session = _resume(tmp_path)
        try:
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert verdict.blocking_client_order_ids == \
                (record.client_order_id,)
            return session, record, verdict
        finally:
            session.close()

    def test_06_prepared_without_outcome_blocks(self, tmp_path):
        """
        The crash window made durable: the request may or may not have
        reached the broker, and local state cannot decide.
        """
        self._blocked(tmp_path, lambda w: _prepare(w, TRADES[0]))

    def test_07_ambiguous_blocks(self, tmp_path):
        def build(writer):
            record = _prepare(writer, TRADES[1])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED, JournalState.AMBIGUOUS)
            return record
        self._blocked(tmp_path, build)

    def test_08_unresolved_blocks(self, tmp_path):
        def build(writer):
            record = _prepare(writer, TRADES[2])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED, JournalState.UNRESOLVED)
            return record
        self._blocked(tmp_path, build)

    def test_09_lookup_reported_absent_blocks(self, tmp_path):
        """
        MANDATORY, AND THE ONE MOST LIKELY TO BE GOT WRONG. "The lookup said
        the order is not there" reads like safety. It is not: the state
        records what ONE observation reported, the venue's lookup is not
        promised to be strongly consistent, and the state is deliberately
        non-terminal precisely so a later positive lookup can correct it.
        Treating it as clear is how a resting GTC crypto order becomes an
        orphan nobody sweeps.
        """
        def build(writer):
            record = _prepare(writer, TRADES[3])
            _transition(writer, record.client_order_id,
                        JournalState.PREPARED,
                        JournalState.LOOKUP_REPORTED_ABSENT)
            return record
        self._blocked(tmp_path, build)

    def test_10_every_reconciliation_state_is_covered_above(self):
        """
        The four tests above are not an arbitrary selection: they are every
        member of `RECONCILIATION_STATES`. If a fifth is ever added this
        fails, rather than silently leaving a blocking state untested.
        """
        assert {s.name for s in RECONCILIATION_STATES} == {
            "PREPARED", "AMBIGUOUS", "UNRESOLVED",
            "LOOKUP_REPORTED_ABSENT"}
        assert {s.name for s in TERMINAL_STATES} == {"REJECTED", "CLOSED"}


# ===========================================================================
# 11-15  MIXED HISTORIES AND ID PRESERVATION
# ===========================================================================

def _mixed_history(writer):
    """Two clear intents and two blocked ones, interleaved."""
    rejected = _prepare(writer, TRADES[0])
    _transition(writer, rejected.client_order_id,
                JournalState.PREPARED, JournalState.REJECTED)

    blocked_a = _prepare(writer, TRADES[1])          # stays PREPARED

    closed = _prepare(writer, TRADES[2])
    _transition(writer, closed.client_order_id,
                JournalState.PREPARED, JournalState.ACKNOWLEDGED,
                broker_order_id="broker-3")
    _transition(writer, closed.client_order_id,
                JournalState.ACKNOWLEDGED, JournalState.CLOSED)

    blocked_b = _prepare(writer, TRADES[3])
    _transition(writer, blocked_b.client_order_id,
                JournalState.PREPARED, JournalState.AMBIGUOUS)
    return rejected, blocked_a, closed, blocked_b


class TestMixedAndIdentity:

    def test_11_one_blocked_intent_dominates_many_clear_ones(self, tmp_path):
        """No terminal outcome may outvote an unresolved one."""
        _, blocked_a, _, blocked_b = _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            verdict = classify_replay_eligibility(session)
            assert verdict.eligibility is \
                ReplayEligibility.RECONCILIATION_REQUIRED
            assert set(verdict.blocking_client_order_ids) == {
                blocked_a.client_order_id, blocked_b.client_order_id}
        finally:
            session.close()

    def test_12_only_blocking_identities_are_surfaced(self, tmp_path):
        """Clear intents must not leak into the blocking list."""
        rejected, _, closed, _ = _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            ids = classify_replay_eligibility(
                session).blocking_client_order_ids
            assert rejected.client_order_id not in ids
            assert closed.client_order_id not in ids
            assert len(ids) == 2
        finally:
            session.close()

    def test_13_no_blocking_identity_is_dropped(self, tmp_path):
        """
        Catches drop-first, drop-last and dedup bugs at once by using FOUR
        blocked intents -- two would let an off-by-one look correct.
        """
        def build(writer):
            records = []
            for trade, state in (
                    (TRADES[0], None),
                    (TRADES[1], JournalState.AMBIGUOUS),
                    (TRADES[2], JournalState.UNRESOLVED),
                    (TRADES[3], JournalState.LOOKUP_REPORTED_ABSENT)):
                record = _prepare(writer, trade)
                if state is not None:
                    _transition(writer, record.client_order_id,
                                JournalState.PREPARED, state)
                records.append(record)
            return records
        records = _write_history(tmp_path, build)
        session = _resume(tmp_path)
        try:
            ids = classify_replay_eligibility(
                session).blocking_client_order_ids
            assert len(ids) == 4
            assert set(ids) == {r.client_order_id for r in records}
        finally:
            session.close()

    def test_14_identities_are_passed_through_verbatim(self, tmp_path):
        """
        These strings address real broker orders. Trimming, re-casing or
        re-encoding one produces an identity that looks similar and
        addresses nothing.
        """
        _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            replay_ids = session.replay.reconciliation
            gate_ids = classify_replay_eligibility(
                session).blocking_client_order_ids
            assert gate_ids == replay_ids, "byte-for-byte, same order"
            assert all(a is b for a, b in zip(gate_ids, replay_ids)), \
                "same string objects -- nothing was rebuilt"
        finally:
            session.close()

    def test_15_the_verdict_is_immutable_and_carries_no_authority(self):
        verdict = ReplayEligibilityVerdict(
            eligibility=ReplayEligibility.SAFE_TO_MUTATE)
        assert isinstance(verdict, tuple)
        with pytest.raises(AttributeError):
            verdict.eligibility = ReplayEligibility.RECONCILIATION_REQUIRED
        # THREE FIELDS SINCE CANCEL REPLAY. `blocking_cancel_ids` was
        # appended with a default -- this very construction, passing only
        # `eligibility`, is the proof that the addition is backward
        # compatible. The two identity families stay separately typed.
        # FOUR SINCE L2-D1: `blocking_liquidation_attempt_ids` was appended
        # with a default the same way, and this construction still proves it.
        # FIVE SINCE FULL D8 (SC-9): `blocking_d8_attempt_ids` appended
        # last with the same empty default; this construction proves the
        # addition is backward compatible. The startup refusal reads it
        # DIRECTLY (no getattr default) -- see test_cancel_reconciler s6.
        assert verdict._fields == (
            "eligibility", "blocking_client_order_ids",
            "blocking_cancel_ids", "blocking_liquidation_attempt_ids",
            "blocking_d8_attempt_ids")
        assert verdict.blocking_cancel_ids == ()
        assert verdict.blocking_liquidation_attempt_ids == ()
        assert verdict.blocking_d8_attempt_ids == ()
        for leaked in ("writer", "session", "replay", "registry", "permit"):
            assert leaked not in verdict._fields


# ===========================================================================
# 16-20  INPUT CONTRACT AND PROVENANCE
# ===========================================================================

class TestInputContract:

    @pytest.mark.parametrize("bogus", [
        None, object(), "session", 42, [], {}, (None, None, None),
    ])
    def test_16_a_non_session_is_refused(self, bogus):
        with pytest.raises(TypeError):
            classify_replay_eligibility(bogus)

    def test_17_a_bare_writer_is_refused(self, tmp_path):
        session = _create(tmp_path)
        try:
            with pytest.raises(TypeError):
                classify_replay_eligibility(session.writer)
        finally:
            session.close()

    def test_18_a_replay_result_is_refused(self, tmp_path):
        """The gate takes the session, never the replay on its own."""
        _create(tmp_path).close()
        session = _resume(tmp_path)
        try:
            with pytest.raises(TypeError):
                classify_replay_eligibility(session.replay)
        finally:
            session.close()

    def test_19_a_forged_session_is_refused_by_validate(self, tmp_path):
        """
        `isinstance` ACCEPTS THIS OBJECT. A CREATED origin carrying a replay
        is buildable directly -- `JournalSession` is a NamedTuple -- and
        without `validate()` it would take the empty-journal branch and be
        classified SAFE while carrying real unresolved history.
        """
        def build(writer):
            return _prepare(writer, TRADES[0])
        record = _write_history(tmp_path, build)
        session = _resume(tmp_path)
        try:
            forged = JournalSession(writer=session.writer,
                                    origin=JournalOrigin.CREATED,
                                    replay=session.replay)
            assert isinstance(forged, JournalSession), "isinstance accepts"
            assert forged.replay.reconciliation == (record.client_order_id,)
            with pytest.raises(Exception) as excinfo:
                classify_replay_eligibility(forged)
            assert not isinstance(excinfo.value, TypeError), \
                "validate must refuse it, not the type check"
        finally:
            session.close()

    def test_19a_a_direct_subclass_is_refused_by_type(self, tmp_path):
        """
        A SUBCLASS IS NOT THE SESSION THAT WAS OPENED, and `isinstance`
        cannot tell the difference. Unlike `test_19`'s forged NamedTuple --
        which `validate()` catches because its origin and replay disagree --
        a subclass instance can be built INTERNALLY CONSISTENT: CREATED
        origin, `replay=None`, nothing for `validate()` to object to. It
        simply is not the object the journal handed out.

        So the refusal has to come from the TYPE CHECK, before any field is
        read, and this test pins that distinction: `isinstance` still says
        yes, and the gate says no anyway.
        """
        _create(tmp_path).close()
        session = _resume(tmp_path)
        try:
            class ForgedJournalSession(JournalSession):
                pass

            forged = ForgedJournalSession(session.writer,
                                          JournalOrigin.CREATED, None)
            assert isinstance(forged, JournalSession), (
                "isinstance accepts the subclass -- that is the whole point")
            assert forged.validate() is forged, (
                "the subclass is internally consistent; validate() cannot "
                "be what refuses it")

            with pytest.raises(TypeError) as excinfo:
                classify_replay_eligibility(forged)
            assert "exactly a JournalSession" in str(excinfo.value)
        finally:
            session.close()

    def test_19b_an_alias_bound_subclass_is_refused(self, tmp_path):
        """
        THE BINDING SPELLING IS IRRELEVANT AT RUNTIME. A tripwire review
        found that a subclass could be declared through a tuple-unpack
        alias that static base-resolution does not read:

            (_Base,) = (JournalSession,)
            class Forged(_Base): pass

        `type(...) is` never looks at how the base was named, so the whole
        family -- assignment, tuple-unpack, starred, walrus, `for`-target --
        is refused by one rule. This test exists to pin that the fix is a
        RUNTIME property, not a second static enumeration.
        """
        _create(tmp_path).close()
        session = _resume(tmp_path)
        try:
            (_Base,) = (JournalSession,)

            class AliasForged(_Base):
                pass

            forged = AliasForged(session.writer, JournalOrigin.CREATED, None)
            assert isinstance(forged, JournalSession)
            with pytest.raises(TypeError):
                classify_replay_eligibility(forged)
        finally:
            session.close()

    def test_19c_a_subclass_cannot_forge_safe_to_mutate(self, tmp_path):
        """
        THE SEMANTIC REGRESSION, AGAINST A REAL UNRESOLVED JOURNAL.

        This is the behaviour the exact-type check exists to stop, and it
        was demonstrated working before the fix: a journal carrying one
        unresolved PREPARED intent classifies RECONCILIATION_REQUIRED, but
        a subclass wrapping that same writer with a CREATED origin returned
        SAFE_TO_MUTATE -- which downstream would have produced an ALLOWED
        MutationAuthority over a journal that owes reconciliation.

        The assertion is deliberately two-sided: the genuine session must
        still report the blocking identity, and the substitute must RAISE
        rather than return any verdict at all.
        """
        record = _write_history(tmp_path, lambda w: _prepare(w, TRADES[0]))
        session = _resume(tmp_path)
        try:
            honest = classify_replay_eligibility(session)
            assert honest.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
            assert honest.blocking_client_order_ids == (record.client_order_id,)

            class ForgedJournalSession(JournalSession):
                pass

            forged = ForgedJournalSession(session.writer,
                                          JournalOrigin.CREATED, None)
            with pytest.raises(TypeError):
                classify_replay_eligibility(forged)
        finally:
            session.close()

    def test_20_a_resumed_session_without_replay_is_refused(self, tmp_path):
        _create(tmp_path).close()
        session = _resume(tmp_path)
        try:
            forged = JournalSession(writer=session.writer,
                                    origin=JournalOrigin.RESUMED,
                                    replay=None)
            with pytest.raises(Exception) as excinfo:
                classify_replay_eligibility(forged)
            assert not isinstance(excinfo.value, TypeError)
        finally:
            session.close()


# ===========================================================================
# 21-25  PURITY AND RESOURCE OWNERSHIP
# ===========================================================================

class TestPurity:

    def test_21_classification_changes_nothing_on_disk(self, tmp_path):
        """
        Bytes and directory tree, before and after. A journal write, a
        rotation or a stray lock file would all show here.
        """
        _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            before = _snapshot(tmp_path)
            classify_replay_eligibility(session)
            assert _snapshot(tmp_path) == before
        finally:
            session.close()

    def test_22_the_sequence_number_does_not_advance(self, tmp_path):
        _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            before = session.writer.next_seq
            classify_replay_eligibility(session)
            assert session.writer.next_seq == before
        finally:
            session.close()

    def test_23_classification_is_repeatable(self, tmp_path):
        """Twice in a row gives the same answer and leaves no trace."""
        _write_history(tmp_path, _mixed_history)
        session = _resume(tmp_path)
        try:
            first = classify_replay_eligibility(session)
            second = classify_replay_eligibility(session)
            assert first == second
        finally:
            session.close()

    def test_24_the_session_stays_open_and_usable(self, tmp_path):
        """
        The gate borrows the session; the caller still owns it. A write
        afterwards proves the writer was neither closed nor replaced.
        """
        from core.mutation_journal import WriterState
        session = _create(tmp_path)
        try:
            classify_replay_eligibility(session)
            assert session.writer.state is WriterState.READY
            _prepare(session.writer, TRADES[0])   # still appendable
        finally:
            session.close()

    def test_25_the_journal_is_reopenable_afterwards(self, tmp_path):
        """The exclusive lock is untouched, so the owner can still close."""
        _create(tmp_path).close()
        session = _resume(tmp_path)
        classify_replay_eligibility(session)
        session.close()
        again = _resume(tmp_path)                 # would raise if leaked
        try:
            assert again.origin is JournalOrigin.RESUMED
        finally:
            again.close()


# ===========================================================================
# 26-31  STRUCTURAL BOUNDARIES
# ===========================================================================

class TestStructuralBoundaries:

    def test_26_the_verdict_comes_from_replay_reconciliation(self):
        """
        THE AUTHORITY PIN. The gate must read `replay.reconciliation`, not
        re-derive it from a hard-coded state list of its own. A second list
        here could silently disagree with the journal's own after a
        state-model change, and the two would answer the same question
        differently.
        """
        referenced = _referenced()
        assert "reconciliation" in referenced
        for duplicated in ("RECONCILIATION_STATES", "JournalState",
                           "TERMINAL_STATES", "requires_reconciliation",
                           "PREPARED", "AMBIGUOUS", "UNRESOLVED",
                           "LOOKUP_REPORTED_ABSENT", "ACKNOWLEDGED"):
            assert duplicated not in referenced, duplicated

    def test_27_replay_intents_are_never_walked(self):
        """
        `intents` is the raw per-identity map. Walking it would be the
        re-derivation `test_26` forbids, arrived at by another route.
        """
        assert "intents" not in _referenced()

    def test_28_no_journal_io_occurs(self):
        called = _called()
        for forbidden in ("open_journal_session", "resume_journal",
                          "append_prepared", "append_transition",
                          "close", "write", "flush", "open"):
            assert forbidden not in called, forbidden

    def test_29_no_broker_or_network_dependency(self):
        referenced = _referenced()
        for forbidden in ("core.alpaca_client", "AlpacaClient",
                          "TradingClient", "APIError", "requests",
                          "httpx", "socket",
                          "lookup_order_by_client_order_id"):
            assert forbidden not in referenced, forbidden
        assert "alpaca" not in _code_only()

    def test_30_no_first_run_or_permit_authority(self):
        assert "allow_create" not in _source(GATE), \
            "not even in prose: this helper is not first-run authority"
        referenced = _referenced()
        for forbidden in ("SubmissionPermitRegistry", "SubmissionPermit",
                          "grant", "consume_before_send",
                          "SubmissionBoundary"):
            assert forbidden not in referenced, forbidden

    def test_31_no_writer_state_is_consulted_or_cached(self):
        """
        The writer answers its own state under the append lock; a snapshot
        here would be stale the moment it is taken.
        """
        referenced = _referenced()
        for forbidden in ("next_seq", "WriterState", "POISONED",
                          "_require_ready"):
            assert forbidden not in referenced, forbidden

    def test_32_the_module_imports_only_the_session_type(self):
        tree = ast.parse(_source(GATE))
        core_imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module \
                    and node.module.startswith("core"):
                core_imports.append(
                    (node.module, tuple(a.name for a in node.names)))
        assert core_imports == [
            ("core.mutation_journal_session", ("JournalSession",))], \
            core_imports


# ===========================================================================
# 33-36  PRODUCTION CALLER CENSUS
# ===========================================================================

class TestUnwired:

    #: The gate defines the policy; the one reviewed composition root is the
    #: only production module that may ask it. Startup does not yet ask it,
    #: and that is what `test_35` and the composition-root dormancy tests in
    #: `tests/test_mutation_authority.py` keep true.
    #: `mutation_replay_gate.py` itself, the composition root that
    #: classifies its own injected session, and the lifecycle owner -- which
    #: imports ONLY the `ReplayEligibility` enum, because startup policy has
    #: to compare the verdict against something, and comparing against a
    #: string is exactly the drift this suite exists to prevent. The owner
    #: still may not CALL the classifier: see `GATE_CALL_SITES`.
    GATE_IMPORTERS = frozenset({"mutation_replay_gate.py",
                                tw.COMPOSITION_ROOT,
                                tw.LIFECYCLE_OWNER})

    #: The only production module that may CALL the classifier.
    GATE_CALL_SITES = frozenset({tw.COMPOSITION_ROOT})

    def test_33_only_the_composition_root_imports_the_gate(self):
        """
        NARROWED, NOT DELETED. The moment a RUNTIME module imports this, the
        policy becomes live without the startup review that must accompany
        it -- and every runtime module is still refused. What changed is
        that the container which classifies its own injected session is now
        a reviewed, named exception rather than an unrepresentable one.
        """
        offenders = tw.offending_importers(
            "mutation_replay_gate", self.GATE_IMPORTERS)
        assert offenders == [], offenders

    def test_34_no_entry_point_imports_the_gate(self):
        for rel in ("main.py", "streamlit_app.py"):
            assert "mutation_replay_gate" not in _source(rel), rel

    def test_35_the_named_runtime_modules_are_clean(self):
        """Named explicitly, so a later edit to any of them fires here."""
        for rel in ("core/orchestrator.py", "core/order_executor.py",
                    "core/submission_boundary.py", "core/alpaca_client.py"):
            src = _source(rel)
            forbidden = ["mutation_replay_gate", "classify_replay_eligibility",
                         "ReplayEligibility"]
            if rel == tw.LIFECYCLE_OWNER_REL:
                # THE OWNER READS THE VERDICT; IT DOES NOT PRODUCE ONE. It
                # may name the module it imports the enum from and the enum
                # itself, because startup has to decide whether to continue.
                # `classify_replay_eligibility` stays banned: producing a
                # second verdict is what would make this a second policy.
                forbidden = ["classify_replay_eligibility"]
            for name in forbidden:
                assert name not in src, (rel, name)

    def test_36_only_the_composition_root_classifies(self):
        """
        THE CONTAINER CLASSIFIES ITS OWN INJECTED SESSION, and nothing else
        classifies at all. That placement is the whole safety argument for
        the container: if a CALLER could pass a verdict in, a caller could
        forge SAFE_TO_MUTATE, and the invariant "an authority exists iff
        replay said SAFE_TO_MUTATE" would be caller discipline rather than a
        property of construction.

        Matching the qualified call form too, so `_g.classify_replay_
        eligibility(...)` cannot slip past a walk that reads `ast.Name`.
        """
        offenders = tw.offending_construction_sites(
            self.GATE_CALL_SITES, "classify_replay_eligibility")
        assert offenders == [], offenders

    def test_36a_the_gate_allowlists_are_pinned_by_value(self):
        assert tw.LIFECYCLE_OWNER == "orchestrator.py", tw.LIFECYCLE_OWNER
        # THREE IMPORTERS, ONE CALLER, AND THE ASYMMETRY IS THE POINT. The
        # gate module itself and the composition root that classifies its
        # own session may both import AND call. The lifecycle owner may only
        # IMPORT -- it reads `ReplayEligibility` to decide whether startup
        # continues, and never produces a verdict of its own.
        assert self.GATE_IMPORTERS == frozenset(
            {"mutation_replay_gate.py", "mutation_runtime.py",
             "orchestrator.py"}), self.GATE_IMPORTERS
        assert self.GATE_CALL_SITES == frozenset(
            {"mutation_runtime.py"}), self.GATE_CALL_SITES
        assert tw.LIFECYCLE_OWNER not in self.GATE_CALL_SITES
        for entry in self.GATE_IMPORTERS | self.GATE_CALL_SITES:
            assert entry.endswith(".py")
            assert "*" not in entry and "?" not in entry, "no globbing"


# ===========================================================================
# 37-38  SCOPE OF THE VERDICT
# ===========================================================================

class TestVerdictScope:

    def test_37_only_two_outcomes_exist(self):
        """
        A third member would be a per-symbol or per-intent policy, which is
        the thing this gate deliberately is not.
        """
        assert {m.name for m in ReplayEligibility} == {
            "SAFE_TO_MUTATE", "RECONCILIATION_REQUIRED"}
        assert {m.value for m in ReplayEligibility} == {
            "safe_to_mutate", "reconciliation_required"}

    def test_38_no_broader_authority_is_exposed(self):
        """
        SAFE_TO_MUTATE says the JOURNAL is clear and nothing else -- not
        that trading is approved, the market is open, or live is enabled.
        """
        import core.mutation_replay_gate as gate
        assert gate.__all__ == [
            "ReplayEligibility", "ReplayEligibilityVerdict",
            "classify_replay_eligibility"]
        for forbidden in ("STARTUP_ALLOWED", "CREATE_ALLOWED",
                          "LIVE_ALLOWED", "RETRY_ALLOWED",
                          "SAFE_TO_RESUBMIT"):
            assert not hasattr(gate, forbidden), forbidden
            assert forbidden not in {m.name for m in ReplayEligibility}
