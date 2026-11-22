"""
tests/test_cancel_replay_startup_gate.py — unresolved cancels must block.

WHY THIS FILE EXISTS. The cancel replay slice taught `resume_journal` to
accept and reconstruct cancellation records, which changed a journal holding
an unresolved cancel from "fails closed as an unknown record type" into
"replays successfully". The eligibility gate had not been taught the same
lesson, so such a journal was classified SAFE_TO_MUTATE and a
`MutationAuthority` was granted -- while replay itself reported the
cancellation as owing reconciliation. An independent review proved that
end to end.

THE INVARIANT THIS PINS, stated once:

    a durable mutation identity that replay ACCEPTS but reports as
    unresolved MUST NOT become mutation-authorised.

AND IT PINS IT THROUGH THE REAL CHAIN. Every test in `TestStartupIntegration`
frames an actual journal on disk and runs
`open_journal_session -> MutationRuntime -> classify_replay_eligibility ->
MutationAuthority`. Asserting on a `ReplayResult` property would have passed
against the defective build -- the property was already correct; it simply
had no consumer. Only crossing the boundary catches this.

Fully offline: journals are framed with the real helpers in temp dirs. No
broker, no network, no production journal path.
"""
import datetime as dt
import os
import socket
import tempfile

import pytest

import core.mutation_journal as J
import core.mutation_journal_record as R
import core.mutation_journal_replay as RP
import core.mutation_journal_session as S
import core.mutation_runtime as RT
from core.mutation_replay_gate import (
    ReplayEligibility,
    ReplayEligibilityVerdict,
    classify_replay_eligibility,
)
from core.order_intent import IntentKind, encode_client_order_id, new_intent

ACCOUNT = "acct-startup-gate-0001"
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

def fp():
    return J.account_fingerprint(J.JournalMode.PAPER, ACCOUNT)


def header():
    return {"journal_schema": 1, "id_schema": R.CLIENT_ORDER_ID_SCHEMA,
            "record_type": "header", "mode": "paper",
            "account_fingerprint": fp(), "seq": J.HEADER_SEQ}


def cancel_prepared(seq, cancel_id=CID_A, target=TARGET_A):
    return R.serialize_cancel_prepared(R.CancelPreparedRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        account_fingerprint=fp(), mode=R.JournalMode.PAPER,
        created_at=NOW, seq=seq))


def cancel_transition(seq, state, cancel_id=CID_A, target=TARGET_A,
                      prev=R.CancelJournalState.PREPARED):
    return R.serialize_cancel_transition(R.CancelTransitionRecord(
        journal_schema=1, cancel_id=cancel_id, target_broker_order_id=target,
        seq=seq, prev_state=prev, state=state,
        transition_at=NOW, last_observation=None))


def submit_prepared(seq, kind=IntentKind.ENTRY):
    """A submit PREPARED with no transition: reconciliation-required."""
    intent = new_intent(TRADE, kind, 1)
    rec = R.new_prepared_record(
        intent, symbol="SPY", side=R.JournalSide.BUY,
        order_type=R.JournalOrderType.LIMIT,
        time_in_force=R.JournalTimeInForce.DAY, qty=1.0, limit_price=100.0,
        created_at=NOW, seq=seq)
    return R.serialize_prepared(rec), encode_client_order_id(intent)


def submit_resolved(seq, kind=IntentKind.ENTRY):
    prep, cid = submit_prepared(seq, kind)
    trans = R.serialize_transition(R.new_transition_record(
        client_order_id=cid, seq=seq + 1,
        prev_state=R.JournalState.PREPARED,
        state=R.JournalState.ACKNOWLEDGED, transition_at=NOW,
        broker_order_id="b-1"))
    return prep, trans, cid


def build(records):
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


def startup(records):
    """The REAL chain: session -> runtime -> verdict -> authority."""
    p = build(records)
    session = S.open_journal_session(mode=J.JournalMode.PAPER,
                                     account_id=ACCOUNT, path=p)
    runtime = RT.MutationRuntime(session=session)
    try:
        return (runtime.replay_verdict,
                runtime.mutation_authority,
                runtime.mutation_lease_manager,
                session.replay)
    finally:
        runtime.close()


# ---------------------------------------------------------------------------
# G1-G10  Gate unit behaviour
# ---------------------------------------------------------------------------

def result(reconciliation=(), cancel_reconciliation=()):
    return RP.ReplayResult(
        1, "rt1", J.JournalMode.PAPER, "a" * 32, 5, 6, {},
        reconciliation, (), (),
        cancel_states={}, cancel_reconciliation=cancel_reconciliation)


class _FakeSession:
    """Not used for classify() -- it requires the exact type. See below."""


class TestGateTruthTable:
    """
    Exercised through the real journal path rather than a stubbed session,
    because `classify_replay_eligibility` refuses anything that is not
    EXACTLY a `JournalSession` -- a deliberate guard this suite must not
    work around.
    """

    def test_g1_no_blockers_is_safe(self):
        prep, trans, _ = submit_resolved(2)
        verdict, auth, lease, rep = startup([header(), prep, trans])
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert verdict.blocking_client_order_ids == ()
        assert verdict.blocking_cancel_ids == ()
        assert auth is not None and lease is not None

    def test_g2_submit_blocker_only(self):
        prep, cid = submit_prepared(2)
        verdict, auth, lease, rep = startup([header(), prep])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_client_order_ids == (cid,)
        assert verdict.blocking_cancel_ids == ()
        assert auth is None and lease is None

    def test_g3_cancel_blocker_only(self):
        verdict, auth, lease, rep = startup([header(), cancel_prepared(2)])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_client_order_ids == ()
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None and lease is None

    def test_g4_both_families_blocked(self):
        prep, cid = submit_prepared(2)
        verdict, auth, lease, rep = startup(
            [header(), prep, cancel_prepared(3)])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_client_order_ids == (cid,)
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None

    @pytest.mark.parametrize("state", [
        R.CancelJournalState.ACKNOWLEDGED, R.CancelJournalState.REJECTED])
    def test_g5_g6_an_answered_cancel_blocks_until_its_target_resolves(
            self, state):
        """
        WAS "a resolved cancel does not block", with ACKNOWLEDGED and
        REJECTED as the resolved cases. They answer the REQUEST, not the
        target, so since the settled-cancel slice they block like any
        other outstanding obligation.

        THE CORRECTION IS STILL NOT OVERBROAD. The gate responds to
        replay's reconciliation POLICY, not to the mere presence of a
        cancel history: once the target read lands, the same history is
        safe.
        """
        verdict, auth, lease, rep = startup(
            [header(), cancel_prepared(2), cancel_transition(3, state)])
        assert rep.cancel_reconciliation == (CID_A,)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None

        verdict, auth, lease, rep = startup(
            [header(), cancel_prepared(2), cancel_transition(3, state),
             cancel_transition(4, R.CancelJournalState.TARGET_RESOLVED,
                               prev=state)])
        assert rep.cancel_reconciliation == ()
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert verdict.blocking_cancel_ids == ()
        assert auth is not None

    def test_g7_multiple_cancel_blockers_are_deterministic(self):
        verdict, auth, _, rep = startup(
            [header(), cancel_prepared(2),
             cancel_prepared(3, cancel_id=CID_B, target=TARGET_B)])
        assert verdict.blocking_cancel_ids == rep.cancel_reconciliation
        assert verdict.blocking_cancel_ids == tuple(sorted((CID_A, CID_B)))
        assert isinstance(verdict.blocking_cancel_ids, tuple)
        assert auth is None

    def test_g8_a_cancel_id_never_enters_the_client_order_id_field(self):
        verdict, _, _, _ = startup([header(), cancel_prepared(2)])
        assert CID_A not in verdict.blocking_client_order_ids
        assert verdict.blocking_client_order_ids == ()

    def test_g9_the_cancel_field_carries_cancel_ids_not_target_ids(self):
        """
        `blocking_cancel_ids` identifies the unresolved CANCELLATION, not the
        order it named. The target is evidence on the replay state.
        """
        verdict, _, _, rep = startup([header(), cancel_prepared(2)])
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert TARGET_A not in verdict.blocking_cancel_ids
        assert rep.cancel_states[CID_A].target_broker_order_id == TARGET_A

    def test_g10_old_verdict_construction_remains_compatible(self):
        v = ReplayEligibilityVerdict(
            eligibility=ReplayEligibility.SAFE_TO_MUTATE)
        assert v.blocking_client_order_ids == ()
        assert v.blocking_cancel_ids == ()
        v2 = ReplayEligibilityVerdict(
            ReplayEligibility.RECONCILIATION_REQUIRED, ("coid",))
        assert v2.blocking_cancel_ids == ()

    def test_a_replay_that_cannot_answer_fails_closed_in_both_families(self):
        """
        WAS a test that asserted `getattr(old, "cancel_reconciliation", ())`
        is `()` -- a tautology about `getattr` that never called the gate and
        would have passed against ANY implementation, including the
        fail-open one it was supposed to describe.

        The real contract: a replay object that cannot answer "what do you
        owe?" must stop the gate, not be read as owing nothing. Both
        families are asserted, because the whole point of the change is that
        they now behave the SAME way -- the cancel side used to degrade to
        `()` while the submit side raised.

        Driven through the real entry point. `JournalSession` is a
        NamedTuple whose `validate()` checks origin/replay coherence and the
        writer's type but NOT the replay's, so a session carrying an
        inadequate replay is constructible -- which is exactly why the gate
        must not trust it.
        """
        d = tempfile.mkdtemp()
        os.chmod(d, 0o700)
        session = S.open_journal_session(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            path=os.path.join(d, "journal.jsonl"), base=d, allow_create=True)
        try:
            class MissingCancel:
                reconciliation = ()          # answers for submissions only

            class MissingSubmit:
                cancel_reconciliation = ()   # answers for cancels only

            for replay, label in ((MissingCancel(), "cancel_reconciliation"),
                                  (MissingSubmit(), "reconciliation")):
                forged = S.JournalSession(
                    session.writer, S.JournalOrigin.RESUMED, replay)
                # The session itself is accepted -- the replay is not typed.
                forged.validate()
                with pytest.raises(AttributeError) as exc:
                    classify_replay_eligibility(forged)
                assert label in str(exc.value), label
        finally:
            session.close()

    def test_an_old_arity_replay_result_still_passes_through_the_gate(self):
        """
        THE REAL BACKWARD-COMPATIBILITY PATH, and the reason the `getattr`
        default was never needed for it.

        A `ReplayResult` built with the pre-cancel arity -- ten values, no
        cancel fields -- does not lack `cancel_reconciliation`. It RECEIVES
        it from the NamedTuple default, as `()`. So direct attribute access
        costs this case nothing, and only the objects that could never have
        come from `resume_journal` now fail.
        """
        d = tempfile.mkdtemp()
        os.chmod(d, 0o700)
        session = S.open_journal_session(
            mode=J.JournalMode.PAPER, account_id=ACCOUNT,
            path=os.path.join(d, "journal.jsonl"), base=d, allow_create=True)
        try:
            old = RP.ReplayResult(
                1, "rt1", J.JournalMode.PAPER, fp(), 5, 6, {}, (), (), ())
            assert old.cancel_reconciliation == ()
            assert dict(old.cancel_states) == {}

            verdict = classify_replay_eligibility(
                S.JournalSession(session.writer, S.JournalOrigin.RESUMED, old))
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_cancel_ids == ()
        finally:
            session.close()

    def test_the_gate_has_no_silent_fallback_for_either_family(self):
        """
        A structural companion to the test above: the fail-closed behaviour
        must not be reintroduced as a `try/except AttributeError` that hands
        back an empty tuple, which would look different and behave exactly
        like the `getattr` default it replaced.
        """
        import ast

        import core.mutation_replay_gate as gate

        src = open(gate.__file__).read()
        fn = [n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef)
              and n.name == "classify_replay_eligibility"][0]
        assert not [n for n in ast.walk(fn) if isinstance(n, ast.Try)], (
            "no try/except may wrap the blocker reads")
        # Both families read the same way: a plain attribute access.
        reads = sorted(
            n.attr for n in ast.walk(fn)
            if isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name) and n.value.id == "replay")
        # Circuit-breaker L2-D1 adds the THIRD family, read the same way.
        # FULL D8 (SC-9) adds the FOURTH family, read the same direct way.
        assert reads == ["cancel_reconciliation",
                         "d8_cancel_reconciliation",
                         "liquidation_reconciliation",
                         "reconciliation"], reads


# ---------------------------------------------------------------------------
# The mandatory real-startup integration cases
# ---------------------------------------------------------------------------

class TestStartupIntegration:
    """
    THE TESTS THE PREVIOUS SUITE LACKED. Each drives a framed journal through
    the production chain and asserts on AUTHORITY, not on a property.
    """

    @pytest.mark.parametrize("label,extra", [
        ("PREPARED", []),
        ("AMBIGUOUS", [(3, R.CancelJournalState.AMBIGUOUS)]),
        ("UNRESOLVED", [(3, R.CancelJournalState.UNRESOLVED)]),
    ])
    def test_an_unresolved_cancel_denies_mutation_authority(self, label, extra):
        records = [header(), cancel_prepared(2)]
        records += [cancel_transition(seq, st) for seq, st in extra]
        verdict, auth, lease, rep = startup(records)

        assert rep.cancel_reconciliation == (CID_A,), label
        assert rep.mutation_reconciliation_required is True, label
        assert verdict.eligibility is (
            ReplayEligibility.RECONCILIATION_REQUIRED), label
        assert verdict.blocking_cancel_ids == (CID_A,), label
        assert verdict.blocking_client_order_ids == (), label
        # THE POINT OF THE WHOLE FILE:
        assert auth is None, f"{label}: MutationAuthority was granted"
        assert lease is None, f"{label}: a lease manager was granted"

    def test_the_journal_still_replays_rather_than_failing_closed(self):
        """
        The correction blocks MUTATION; it does not undo cancel replay. The
        history is still reconstructed, which is what a later reconciliation
        slice will need.
        """
        verdict, auth, lease, rep = startup([header(), cancel_prepared(2)])
        assert set(rep.cancel_states) == {CID_A}
        assert rep.cancel_states[CID_A].state is R.CancelJournalState.PREPARED
        assert auth is None

    def test_a_submit_only_journal_is_unaffected(self):
        prep, trans, cid = submit_resolved(2)
        verdict, auth, _, rep = startup([header(), prep, trans])
        assert rep.cancel_states == {} or dict(rep.cancel_states) == {}
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert auth is not None

    def test_a_created_journal_is_still_safe(self):
        """A journal this process just created has no history, so it owes
        nothing -- the correction must not disturb that branch."""
        d = tempfile.mkdtemp()
        os.chmod(d, 0o700)
        p = os.path.join(d, "journal.jsonl")
        session = S.open_journal_session(mode=J.JournalMode.PAPER,
                                         account_id=ACCOUNT, path=p,
                                         base=d, allow_create=True)
        runtime = RT.MutationRuntime(session=session)
        try:
            assert runtime.replay_verdict.eligibility is (
                ReplayEligibility.SAFE_TO_MUTATE)
            assert runtime.replay_verdict.blocking_cancel_ids == ()
            assert runtime.mutation_authority is not None
        finally:
            runtime.close()


# ---------------------------------------------------------------------------
# Mixed family
# ---------------------------------------------------------------------------

class TestMixedFamilies:
    def test_submit_safe_plus_cancel_unresolved_blocks(self):
        prep, trans, _ = submit_resolved(2)
        verdict, auth, _, _ = startup(
            [header(), prep, trans, cancel_prepared(4)])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_client_order_ids == ()
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None

    def test_submit_unresolved_plus_cancel_resolved_blocks(self):
        prep, cid = submit_prepared(2)
        verdict, auth, _, _ = startup(
            [header(), prep, cancel_prepared(3),
             cancel_transition(4, R.CancelJournalState.ACKNOWLEDGED),
             cancel_transition(5, R.CancelJournalState.TARGET_RESOLVED,
                               prev=R.CancelJournalState.ACKNOWLEDGED)])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_client_order_ids == (cid,)
        assert verdict.blocking_cancel_ids == ()
        assert auth is None

    def test_both_resolved_is_safe(self):
        prep, trans, _ = submit_resolved(2)
        # A refused request is NOT a resolved cancel.
        verdict, auth, _, _ = startup(
            [header(), prep, trans, cancel_prepared(4),
             cancel_transition(5, R.CancelJournalState.REJECTED)])
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None

        verdict, auth, _, _ = startup(
            [header(), prep, trans, cancel_prepared(4),
             cancel_transition(5, R.CancelJournalState.REJECTED),
             cancel_transition(6, R.CancelJournalState.TARGET_RESOLVED,
                               prev=R.CancelJournalState.REJECTED)])
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert auth is not None


# ---------------------------------------------------------------------------
# Historical journals written before the settled-cancel slice
# ---------------------------------------------------------------------------

class TestHistoricalSettledCancelUpgrade:
    """
    A JOURNAL WRITTEN UNDER THE OLD RULES NEEDS NO MIGRATION. Before the
    settled-cancel slice, a journal could legally end a cancellation in
    `ACKNOWLEDGED` or `REJECTED` with no successor, and startup read it as
    safe. The same bytes, read by this build, must parse and fold
    unchanged and must now BLOCK -- by replay's interpretation alone,
    with no rewrite, conversion or special case.

    Each record below uses only edges legal before the slice
    (`PREPARED -> ACKNOWLEDGED`, `PREPARED -> REJECTED`). The two cases
    are deliberately separate tests rather than one parameterization, so
    that either can fail on its own.
    """

    @staticmethod
    def _sha(path):
        import hashlib
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def _startup_on(self, path):
        session = S.open_journal_session(mode=J.JournalMode.PAPER,
                                         account_id=ACCOUNT, path=path)
        runtime = RT.MutationRuntime(session=session)
        try:
            return (runtime.replay_verdict, runtime.mutation_authority,
                    session.replay)
        finally:
            runtime.close()

    def test_a_historical_acknowledged_tail_now_requires_reconciliation(self):
        path = build([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.ACKNOWLEDGED)])
        before = self._sha(path)
        verdict, auth, rep = self._startup_on(path)
        assert rep.cancel_states[CID_A].state is (
            R.CancelJournalState.ACKNOWLEDGED)
        assert rep.cancel_states[CID_A].transition_count == 1
        assert rep.cancel_states[CID_A].target_broker_order_id == TARGET_A
        assert rep.cancel_reconciliation == (CID_A,)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None
        # NO MIGRATION: the file is byte-identical after a full startup.
        assert self._sha(path) == before

    def test_a_historical_rejected_tail_now_requires_reconciliation(self):
        path = build([header(), cancel_prepared(2),
                      cancel_transition(3, R.CancelJournalState.REJECTED)])
        before = self._sha(path)
        verdict, auth, rep = self._startup_on(path)
        assert rep.cancel_states[CID_A].state is R.CancelJournalState.REJECTED
        assert rep.cancel_states[CID_A].transition_count == 1
        assert rep.cancel_states[CID_A].target_broker_order_id == TARGET_A
        assert rep.cancel_reconciliation == (CID_A,)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)
        assert auth is None
        assert self._sha(path) == before


# ---------------------------------------------------------------------------
# Scope guards
# ---------------------------------------------------------------------------

class TestScopeGuards:
    def test_the_gate_makes_no_target_state_claim(self):
        for name in ("target_terminal", "retry_allowed", "safe_to_retry",
                     "cancel_confirmed", "order_cancelled", "remaining_qty",
                     "filled_qty"):
            assert name not in ReplayEligibilityVerdict._fields, name

    def test_the_writer_appends_cancel_records_but_grants_no_authority(self):
        """
        WAS "the writer still cannot append a cancel record". It can now, and
        what this file cares about is unchanged by that: producing a durable
        cancellation record is not permission to mutate anything. The startup
        gate remains the only thing that decides eligibility, and the writer
        must not consult or grant it -- otherwise a journal whose unresolved
        cancellation denies authority could never have that cancellation
        resolved.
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

        text = open(J.__file__).read()
        for authority in ("MutationAuthority", "MutationLeaseManager",
                          "classify_replay_eligibility", "ReplayEligibility",
                          "SubmissionPermit"):
            assert authority not in text, authority

    def test_the_gate_consumes_no_broker_lookup(self):
        import core.mutation_replay_gate as gate
        text = open(gate.__file__).read()
        for token in ("lookup_order_by_broker_order_id", "OrderLookupOutcome",
                      "LOOKUP_REPORTED_ABSENT", "alpaca"):
            assert token not in text, token

    def test_the_gate_reads_both_tuples_from_replay(self):
        import ast
        import core.mutation_replay_gate as gate
        src = open(gate.__file__).read()
        assert "replay.reconciliation" in src
        assert "cancel_reconciliation" in src
        # the two must not be concatenated into one tuple
        assert "replay.reconciliation + " not in src

    def test_the_gate_neither_reorders_nor_deduplicates_the_blockers(self):
        """
        An EXACT census of everything `classify_replay_eligibility` calls.

        WHY A CENSUS AND NOT AN ORDER ASSERTION. `test_g7...` asserts the
        blockers come back in replay's order, but replay already emits
        `tuple(sorted(...))`, so a `tuple(set(...))` here only changes the
        order when set iteration happens to disagree with sorted order --
        which depends on `PYTHONHASHSEED`. Measured across five seeds that
        mutant was caught by exactly one of them. A behavioural assertion
        cannot close that; this one is deterministic.

        It is scoped to CODE via the AST, never the file text, so the prose
        above cannot satisfy or break it. Adding `set`, `sorted`, `reversed`
        or `frozenset` here fails immediately -- which is the point: replay
        decided both the membership and the order, and this module's only
        job is to hand them on untouched.
        """
        import ast

        import core.mutation_replay_gate as gate

        fn = [n for n in ast.walk(ast.parse(open(gate.__file__).read()))
              if isinstance(n, ast.FunctionDef)
              and n.name == "classify_replay_eligibility"][0]
        called = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Call):
                f = node.func
                called.add(f.id if isinstance(f, ast.Name)
                           else getattr(f, "attr", None))
        assert called == {"ReplayEligibilityVerdict", "TypeError",
                          "tuple", "type", "validate"}, sorted(called)

    def test_the_order_executor_is_untouched_by_this_correction(self):
        """
        The unit that added `blocking_cancel_ids` was forbidden to wire the
        executor, and nothing here may drift into it later by accident. A
        source-token check catches even an inert reference -- an unused
        class attribute naming a gate symbol has no behaviour for any other
        test to observe, so only this one would notice it.
        """
        text = open("core/order_executor.py").read()
        for token in ("blocking_cancel_ids", "blocking_client_order_ids",
                      "cancel_reconciliation", "classify_replay_eligibility",
                      "ReplayEligibilityVerdict", "ReplayEligibility",
                      "mutation_replay_gate"):
            assert token not in text, token
