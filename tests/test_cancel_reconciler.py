"""
tests/test_cancel_reconciler.py -- the startup cancellation reconciler.

WHAT THIS PINS. One read-only recovery pass over the cancellation debt a
crash left in the journal: exactly one exact broker read per obligation,
a durable transition only when the venue's answer earns it, and never a
broker mutation. The three layers are driven for real -- the production
writer, the production replay and the production gate over temporary
journals -- so a change that needed any of them to accommodate the
reconciler fails here rather than passing quietly.

THE FAKE CLIENT IS LOCAL, AND IT EXPLODES. It lives in this module rather
than in `conftest.py` precisely because it must raise on every mutation
surface: that is correct behaviour for a read-only recovery suite and
exactly wrong for the protected-mutation suites that share the fixture
file. Its `__getattr__` also refuses any attribute nobody scripted, so an
unexpected client call surfaces as a failure instead of a silent mock.

NO NETWORK ANYWHERE. Every journal is under pytest's `tmp_path` and every
broker answer is a constructed `BrokerOrderLookupResult`.
"""
from __future__ import annotations

import ast
import datetime as dt
import os
import pathlib

import pytest

import core.cancel_reconciler as CR
import core.mutation_journal as J
import core.mutation_journal_record as R
import core.order_executor as OE
from core.alpaca_client import BrokerOrderLookupResult, OrderLookupOutcome
from core.cancel_reconciler import (TargetVerdict, classify_target,
                                    reconcile_cancellation_debt)
from core.mutation_journal_session import open_journal_session
from core.mutation_replay_gate import (ReplayEligibility,
                                       classify_replay_eligibility)
from tests.test_cancel_journal_writer import (ACCOUNT, CID_A, CID_B, CS,
                                              TARGET_A, TARGET_B, prepared,
                                              submit_prepared, transition)

CID_C = "cccccccc-dddd-4eee-8fff-000000000000"
TARGET_C = "11112222-3333-4444-8555-666677778888"
CID_D = "dddddddd-eeee-4fff-8aaa-111111111111"
TARGET_D = "99998888-7777-4666-8555-444433332222"

#: Every broker-mutating surface the reconciler must never reach.
MUTATION_SURFACES = (
    "cancel_order", "cancel_order_by_id", "cancel_all_orders",
    "submit_order", "replace_order", "close_position",
    "close_all_positions", "liquidate", "liquidate_all", "_mutate_once",
)


# ---------------------------------------------------------------------------
# The read-only fake
# ---------------------------------------------------------------------------

class ExplodingClient:
    """
    Answers exactly one method and raises on everything else.

    `__getattr__` is the load-bearing half. Naming the mutation surfaces
    explicitly gives a clear failure, but the catch-all is what makes the
    guard total: a reconciler that reached for `get_order`, `_trading` or
    any other attribute would fail here rather than quietly receiving a
    Mock.
    """

    def __init__(self, answers, *, raises=None):
        self.answers = answers
        self.raises = raises
        self.reads = []

    def lookup_order_by_broker_order_id(self, order_id):
        self.reads.append(order_id)
        if self.raises is not None:
            raise self.raises
        return self.answers[order_id]

    def __getattr__(self, name):
        if name in MUTATION_SURFACES:
            raise AssertionError(
                "the reconciler called a BROKER MUTATION surface: %s" % name)
        raise AssertionError(
            "the reconciler touched an unscripted client attribute: %s" % name)


def found(order_id, status):
    return BrokerOrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                   broker_order_id=order_id,
                                   order={"status": status})


def not_found(order_id, outcome, **kw):
    return BrokerOrderLookupResult(outcome=outcome, broker_order_id=order_id,
                                   order=None, **kw)


# ---------------------------------------------------------------------------
# Journal helpers -- real writer, real replay, real gate
# ---------------------------------------------------------------------------

def _dir(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    os.chmod(d, 0o700)
    return str(d)


def build(tmp_path, chains, *, name="j", submit=False):
    """Write PREPARED plus each chain of outcomes, then close."""
    d = _dir(tmp_path, name)
    path = os.path.join(d, "journal.jsonl")
    session = open_journal_session(mode=J.JournalMode.PAPER,
                                   account_id=ACCOUNT, base=d, path=path,
                                   allow_create=True)
    writer = session.writer
    if submit:
        submit_prepared(writer)
    for cancel_id, target, states in chains:
        writer.append_cancel_prepared(
            prepared(writer, cancel_id=cancel_id, target=target))
        prev = CS.PREPARED
        for state in states:
            writer.append_cancel_transition(transition(
                writer, state, cancel_id=cancel_id, target=target, prev=prev))
            prev = state
    session.close()
    return d, path


def run(tmp_path, chains, answers, *, name="j", submit=False, raises=None):
    """One reconciliation pass, then a FRESH replay and gate from disk."""
    d, path = build(tmp_path, chains, name=name, submit=submit)
    before = open(path, "rb").read()
    session = open_journal_session(mode=J.JournalMode.PAPER,
                                   account_id=ACCOUNT, base=d, path=path,
                                   allow_create=False)
    client = ExplodingClient(answers, raises=raises)
    try:
        wrote = reconcile_cancellation_debt(
            replay=session.replay, writer=session.writer, client=client)
    finally:
        session.close()
    after = open(path, "rb").read()
    fresh = open_journal_session(mode=J.JournalMode.PAPER,
                                 account_id=ACCOUNT, base=d, path=path,
                                 allow_create=False)
    try:
        return (wrote, client, fresh.replay,
                classify_replay_eligibility(fresh), before == after)
    finally:
        fresh.close()


# ---------------------------------------------------------------------------
# The classifier, in isolation
# ---------------------------------------------------------------------------

class TestClassifier:
    """`classify_target` is pure: no journal, no client, no fixtures."""

    def test_the_vocabulary_is_exactly_these_seven(self):
        assert {v.name for v in TargetVerdict} == {
            "RESOLVED_FILLED", "RESOLVED_DEAD", "UNRESOLVED_LIVE",
            "UNRESOLVED_ABSENT", "UNRESOLVED_INCONCLUSIVE",
            "UNRESOLVED_PERMANENT_FAILURE", "UNRESOLVED_UNKNOWN_STATUS"}
        assert {v.value for v in TargetVerdict} == {
            "resolved_filled", "resolved_dead", "unresolved_live",
            "unresolved_absent", "unresolved_inconclusive",
            "unresolved_permanent_failure", "unresolved_unknown_status"}

    def test_exactly_two_members_resolve(self):
        """The set that may write TARGET_RESOLVED, pinned by value."""
        assert CR._RESOLVING == frozenset({TargetVerdict.RESOLVED_FILLED,
                                           TargetVerdict.RESOLVED_DEAD})

    @pytest.mark.parametrize("status", sorted(OE._FILLED_STATUSES))
    def test_filled_resolves(self, status):
        assert classify_target(found(TARGET_A, status)) is (
            TargetVerdict.RESOLVED_FILLED)

    @pytest.mark.parametrize("status", sorted(OE._TERMINAL_DEAD_STATUSES))
    def test_each_dead_terminal_status_resolves(self, status):
        assert classify_target(found(TARGET_A, status)) is (
            TargetVerdict.RESOLVED_DEAD)

    @pytest.mark.parametrize("status", sorted(CR._KNOWN_LIVE_STATUSES))
    def test_each_known_live_status_does_not_resolve(self, status):
        assert classify_target(found(TARGET_A, status)) is (
            TargetVerdict.UNRESOLVED_LIVE)

    @pytest.mark.parametrize(
        "status", ["", None, "wat", "CANCELLED_MAYBE", 7, object(),
                   "pending_new", "held"],
        ids=["empty", "none", "wat", "shouty", "int", "obj", "pending_new",
             "held"])
    def test_an_unclassifiable_status_never_resolves(self, status):
        assert classify_target(found(TARGET_A, status)) is (
            TargetVerdict.UNRESOLVED_UNKNOWN_STATUS)

    def test_a_missing_status_key_never_resolves(self):
        result = BrokerOrderLookupResult(outcome=OrderLookupOutcome.FOUND,
                                         broker_order_id=TARGET_A, order={})
        assert classify_target(result) is (
            TargetVerdict.UNRESOLVED_UNKNOWN_STATUS)

    @pytest.mark.parametrize("outcome,want", [
        (OrderLookupOutcome.ABSENT, TargetVerdict.UNRESOLVED_ABSENT),
        (OrderLookupOutcome.INCONCLUSIVE,
         TargetVerdict.UNRESOLVED_INCONCLUSIVE),
        (OrderLookupOutcome.PERMANENT_FAILURE,
         TargetVerdict.UNRESOLVED_PERMANENT_FAILURE),
    ], ids=["absent", "inconclusive", "permanent_failure"])
    def test_non_found_outcomes(self, outcome, want):
        assert classify_target(not_found(TARGET_A, outcome)) is want

    def test_an_unrecognised_outcome_fails_closed(self):
        """A new OrderLookupOutcome member must not resolve by arriving."""
        class Odd:
            outcome = "brand new"
            order = None
        assert classify_target(Odd()) is TargetVerdict.UNRESOLVED_INCONCLUSIVE

    def test_the_wider_cancelled_set_does_not_drive_resolution(self):
        """
        THE ONE TAXONOMY MISTAKE THAT WOULD MATTER. `_CANCELLED_STATUSES`
        exists to tell `_poll_for_fill` when to stop waiting, so it
        includes four statuses that are NOT dead. Resolving on it would
        discharge obligations whose target can still fill.
        """
        extra = OE._CANCELLED_STATUSES - (OE._FILLED_STATUSES
                                          | OE._TERMINAL_DEAD_STATUSES)
        assert extra == {"pending_cancel", "pending_replace", "replaced",
                         "suspended", "stopped", "done_for_day"}
        for status in sorted(extra):
            assert classify_target(found(TARGET_A, status)) not in (
                CR._RESOLVING), status

    def test_the_trusted_taxonomy_is_pinned_by_literal_value(self):
        """
        FIXED LITERALS, NOT THE PRODUCTION SETS. Every test parametrized
        over `_TERMINAL_DEAD_STATUSES` moves with it, so putting `stopped`
        or `done_for_day` back -- or dropping a genuinely dead status --
        would leave those tests green. This one cannot move.
        """
        assert OE._FILLED_STATUSES == {"filled"}
        assert OE._TERMINAL_DEAD_STATUSES == {
            "canceled", "cancelled", "expired", "rejected"}
        assert CR._KNOWN_LIVE_STATUSES == frozenset({
            "new", "accepted", "partially_filled", "pending_cancel",
            "pending_replace", "replaced", "suspended", "stopped",
            "done_for_day"})
        assert not (CR._KNOWN_LIVE_STATUSES
                    & (OE._FILLED_STATUSES | OE._TERMINAL_DEAD_STATUSES))

    @pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                             ids=["stopped", "done_for_day"])
    def test_a_not_dead_status_is_known_live(self, status):
        """
        `stopped`: a trade is guaranteed but has not yet occurred.
        `done_for_day`: updates resume on the next trading day. Both can
        still execute, so both are live -- recognised, never resolving.
        """
        assert classify_target(found(TARGET_A, status)) is (
            TargetVerdict.UNRESOLVED_LIVE)

    @pytest.mark.parametrize("status,want", [
        ("filled", TargetVerdict.RESOLVED_FILLED),
        ("canceled", TargetVerdict.RESOLVED_DEAD),
        ("expired", TargetVerdict.RESOLVED_DEAD),
        ("rejected", TargetVerdict.RESOLVED_DEAD),
        ("wat", TargetVerdict.UNRESOLVED_UNKNOWN_STATUS),
    ], ids=["filled", "canceled", "expired", "rejected", "unknown"])
    def test_literal_controls(self, status, want):
        assert classify_target(found(TARGET_A, status)) is want

    def test_the_reconciler_imports_the_taxonomy_rather_than_restating_it(
            self):
        """One terminal policy for the repository, not two that can drift."""
        src = pathlib.Path("core/cancel_reconciler.py").read_text()
        imported = {n.module: {a.name for a in n.names}
                    for n in ast.walk(ast.parse(src))
                    if isinstance(n, ast.ImportFrom) and n.module}
        assert imported.get("core.order_executor") == {
            "_FILLED_STATUSES", "_TERMINAL_DEAD_STATUSES"}
        # NAMES, NOT TEXT. The module's own comment explains why the wider
        # set is excluded, and a raw-text scan would read that explanation
        # as a use -- the substring trap this repository keeps rediscovering.
        used = {n.id for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Name)}
        assert "_CANCELLED_STATUSES" not in used
        # and the sets are the module's own objects, not copies
        assert CR._FILLED_STATUSES is OE._FILLED_STATUSES
        assert CR._TERMINAL_DEAD_STATUSES is OE._TERMINAL_DEAD_STATUSES


# ---------------------------------------------------------------------------
# The full decision matrix, through the real stack
# ---------------------------------------------------------------------------

_LOOKUPS = [
    ("filled", lambda: found(TARGET_A, "filled"), "resolved_filled"),
    ("dead", lambda: found(TARGET_A, "canceled"), "resolved_dead"),
    ("dead_expired", lambda: found(TARGET_A, "expired"), "resolved_dead"),
    ("dead_rejected", lambda: found(TARGET_A, "rejected"), "resolved_dead"),
    ("live", lambda: found(TARGET_A, "new"), "unresolved_live"),
    # NOT DEAD, whatever an earlier taxonomy said: each can still execute.
    ("stopped", lambda: found(TARGET_A, "stopped"), "unresolved_live"),
    ("done_for_day", lambda: found(TARGET_A, "done_for_day"),
     "unresolved_live"),
    ("unknown", lambda: found(TARGET_A, "wat"), "unresolved_unknown_status"),
    ("absent", lambda: not_found(TARGET_A, OrderLookupOutcome.ABSENT),
     "unresolved_absent"),
    ("inconclusive",
     lambda: not_found(TARGET_A, OrderLookupOutcome.INCONCLUSIVE),
     "unresolved_inconclusive"),
    ("permfail",
     lambda: not_found(TARGET_A, OrderLookupOutcome.PERMANENT_FAILURE),
     "unresolved_permanent_failure"),
]

_STARTS = [("prepared", []),
           ("ambiguous", [CS.AMBIGUOUS]),
           ("unresolved", [CS.AMBIGUOUS, CS.UNRESOLVED]),
           # The settled-cancel slice: an answered request owes the same
           # target read, with the same evidence rule.
           ("acknowledged", [CS.ACKNOWLEDGED]),
           ("rejected", [CS.REJECTED])]

MATRIX = [(sn, chain, ln, mk, note)
          for sn, chain in _STARTS for ln, mk, note in _LOOKUPS]


class TestDecisionMatrix:
    """
    55 cells: five blocking states by eleven lookup classes.

    EVERY CELL ASSERTS THE SAME SIX THINGS -- read count, read target,
    resulting state, the durable note, the fresh gate verdict and zero
    broker mutations -- because a matrix that checked only the interesting
    half is how a cell quietly starts resolving something it should not.
    """

    @pytest.mark.parametrize("start,chain,lookup,make,note", MATRIX,
                             ids=["%s-%s" % (s, l) for s, _, l, _, _ in MATRIX])
    def test_cell(self, tmp_path, start, chain, lookup, make, note):
        wrote, client, replay, verdict, unchanged = run(
            tmp_path, [(CID_A, TARGET_A, chain)], {TARGET_A: make()})

        # exactly one exact read, for exactly the journalled target
        assert client.reads == [TARGET_A]

        resolving = note in ("resolved_filled", "resolved_dead")
        state = replay.cancel_states[CID_A].state
        if resolving:
            assert state is CS.TARGET_RESOLVED
            assert wrote is True
            assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
            assert verdict.blocking_cancel_ids == ()
        elif start == "unresolved":
            # NO SELF-LOOP, AND THAT IS A VALID OUTCOME, not an error.
            assert state is CS.UNRESOLVED
            assert wrote is False
            assert unchanged, "a no-progress pass must not touch the journal"
            assert verdict.eligibility is (
                ReplayEligibility.RECONCILIATION_REQUIRED)
        else:
            assert state is CS.UNRESOLVED
            assert wrote is True
            assert verdict.eligibility is (
                ReplayEligibility.RECONCILIATION_REQUIRED)
            assert verdict.blocking_cancel_ids == (CID_A,)

        if wrote:
            observation = replay.cancel_states[CID_A].last_observation
            assert observation.note == note
            assert len(observation.note) <= R.MAX_OBSERVATION_TEXT
            # exactly one row appended on top of the history
            assert replay.cancel_states[CID_A].transition_count == (
                len(chain) + 1)
        else:
            assert replay.cancel_states[CID_A].transition_count == len(chain)

    def test_the_matrix_covers_every_verdict(self):
        """No verdict may be left untested by the table above."""
        assert {note for _, _, _, _, note in MATRIX} == {
            v.value for v in TargetVerdict}

    def test_the_matrix_covers_every_blocking_state(self):
        """
        No state replay holds open may be left untested -- including the
        two answered-request states the settled-cancel slice added.
        """
        starts = {(chain[-1] if chain else CS.PREPARED)
                  for _, chain in _STARTS}
        assert starts == {CS.PREPARED, CS.ACKNOWLEDGED, CS.REJECTED,
                          CS.AMBIGUOUS, CS.UNRESOLVED}

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    @pytest.mark.parametrize("status", sorted(CR._KNOWN_LIVE_STATUSES))
    def test_an_answered_cancel_with_a_live_target_is_not_discharged(
            self, tmp_path, answered, status):
        """
        THE HAZARD THE SLICE EXISTS FOR. An accepted DELETE can leave the
        order in `pending_cancel`, which can still fill; a refused one
        leaves it exactly as live as before. Every recognised live status
        must leave the answered obligation outstanding.
        """
        wrote, client, replay, verdict, _ = run(
            tmp_path, [(CID_A, TARGET_A, [answered])],
            {TARGET_A: found(TARGET_A, status)})
        assert client.reads == [TARGET_A]
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.UNRESOLVED
        assert replay.cancel_states[CID_A].last_observation.note == (
            "unresolved_live")
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)

    def test_ambiguity_survives_resolution(self, tmp_path):
        """
        THE CENTRAL PROPERTY. Resolving an obligation must not rewrite the
        fact that the DELETE response was ambiguous.
        """
        _, _, replay, _, _ = run(tmp_path, [(CID_A, TARGET_A, [CS.AMBIGUOUS])],
                                 {TARGET_A: found(TARGET_A, "filled")})
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_A].transition_count == 2


# ---------------------------------------------------------------------------
# `stopped` and `done_for_day` across restarts
# ---------------------------------------------------------------------------

def _restart_pass(d, path, answers):
    """One more startup over an EXISTING journal: reconcile, then re-gate."""
    session = open_journal_session(mode=J.JournalMode.PAPER,
                                   account_id=ACCOUNT, base=d, path=path,
                                   allow_create=False)
    client = ExplodingClient(answers)
    before = open(path, "rb").read()
    try:
        wrote = reconcile_cancellation_debt(
            replay=session.replay, writer=session.writer, client=client)
    finally:
        session.close()
    unchanged = before == open(path, "rb").read()
    fresh = open_journal_session(mode=J.JournalMode.PAPER,
                                 account_id=ACCOUNT, base=d, path=path,
                                 allow_create=False)
    try:
        return (wrote, client, fresh.replay,
                classify_replay_eligibility(fresh), unchanged)
    finally:
        fresh.close()


class TestNotDeadStatusesAcrossRestarts:
    """
    The obligation must stay open for as long as the target reads a status
    that can still execute, and close only on later genuinely final
    evidence. Each status is named literally so the expectation cannot
    follow a production set back into the dead taxonomy.
    """

    @pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                             ids=["stopped", "done_for_day"])
    @pytest.mark.parametrize("start,chain", _STARTS,
                             ids=[s for s, _ in _STARTS])
    def test_never_target_resolved(self, tmp_path, status, start, chain):
        wrote, client, replay, verdict, unchanged = run(
            tmp_path, [(CID_A, TARGET_A, chain)],
            {TARGET_A: found(TARGET_A, status)})
        assert client.reads == [TARGET_A]
        st = replay.cancel_states[CID_A]
        assert st.state is CS.UNRESOLVED
        assert st.state is not CS.TARGET_RESOLVED
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)
        if start == "unresolved":
            assert wrote is False and unchanged, "no self-loop row"
            assert st.transition_count == len(chain)
        else:
            assert wrote is True
            assert st.last_observation.note == "unresolved_live"
            assert st.transition_count == len(chain) + 1

    @pytest.mark.parametrize("status", ["stopped", "done_for_day"],
                             ids=["stopped", "done_for_day"])
    def test_blocked_until_later_final_evidence(self, tmp_path, status):
        """
        Start 1 reads the status: UNRESOLVED. Start 2 reads it again:
        nothing written, still blocked. Start 3 reads `canceled`: resolved,
        and only then does the fresh gate permit mutation.
        """
        d, path = build(tmp_path, [(CID_A, TARGET_A, [CS.ACKNOWLEDGED])])
        answer = {TARGET_A: found(TARGET_A, status)}

        wrote, _, replay, verdict, _ = _restart_pass(d, path, answer)
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.UNRESOLVED
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED

        wrote, _, replay, verdict, unchanged = _restart_pass(d, path, answer)
        assert wrote is False and unchanged
        assert replay.cancel_states[CID_A].state is CS.UNRESOLVED
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)

        wrote, _, replay, verdict, _ = _restart_pass(
            d, path, {TARGET_A: found(TARGET_A, "canceled")})
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_A].last_observation.note == (
            "resolved_dead")
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        assert verdict.blocking_cancel_ids == ()


# ---------------------------------------------------------------------------
# Pass-level behaviour
# ---------------------------------------------------------------------------

class TestPassBehaviour:

    def test_no_debt_means_no_broker_read_and_no_write(self, tmp_path):
        """
        A clean journal must not pay a round-trip or change timing.
        "Clean" means every cancellation reached TARGET_RESOLVED -- an
        answered request is debt, not a clean journal.
        """
        wrote, client, _, verdict, unchanged = run(
            tmp_path,
            [(CID_A, TARGET_A, [CS.ACKNOWLEDGED, CS.TARGET_RESOLVED]),
             (CID_B, TARGET_B, [CS.REJECTED, CS.TARGET_RESOLVED])], {})
        assert client.reads == []
        assert wrote is False and unchanged
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE

    def test_answered_states_are_reconciled_like_any_obligation(
            self, tmp_path):
        """
        WAS "settled states are never reconciled". ACKNOWLEDGED and
        REJECTED answer the REQUEST, not the target, so since the
        settled-cancel slice each gets exactly one exact read of its own
        target, and a terminal answer discharges it.
        """
        wrote, client, replay, verdict, _ = run(
            tmp_path,
            [(CID_A, TARGET_A, [CS.ACKNOWLEDGED]),
             (CID_B, TARGET_B, [CS.REJECTED])],
            {TARGET_A: found(TARGET_A, "canceled"),
             TARGET_B: found(TARGET_B, "filled")})
        assert client.reads == [TARGET_A, TARGET_B]
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_B].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_A].transition_count == 2
        assert replay.cancel_states[CID_B].transition_count == 2
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE

    def test_mixed_cancel_obligations_in_one_pass(self, tmp_path):
        """
        ONE PASS, FOUR KINDS OF DEBT. ACK+terminal, REJECT+live,
        PREPARED+terminal, UNRESOLVED+live. Sorted order, one read per
        cancel_id, partial progress durable, and the fresh replay blocks
        exactly the obligations that survive.
        """
        wrote, client, replay, verdict, _ = run(tmp_path, [
            (CID_A, TARGET_A, [CS.ACKNOWLEDGED]),
            (CID_B, TARGET_B, [CS.REJECTED]),
            (CID_C, TARGET_C, []),
            (CID_D, TARGET_D, [CS.AMBIGUOUS, CS.UNRESOLVED])],
            {TARGET_A: found(TARGET_A, "expired"),
             TARGET_B: found(TARGET_B, "pending_cancel"),
             TARGET_C: found(TARGET_C, "filled"),
             TARGET_D: found(TARGET_D, "new")})
        order = sorted([CID_A, CID_B, CID_C, CID_D])
        by_cid = {CID_A: TARGET_A, CID_B: TARGET_B, CID_C: TARGET_C,
                  CID_D: TARGET_D}
        assert client.reads == [by_cid[c] for c in order]
        assert wrote is True
        st = replay.cancel_states
        assert st[CID_A].state is CS.TARGET_RESOLVED
        assert st[CID_A].transition_count == 2
        assert st[CID_B].state is CS.UNRESOLVED
        assert st[CID_B].transition_count == 2
        assert st[CID_C].state is CS.TARGET_RESOLVED
        assert st[CID_C].transition_count == 1
        # no self-loop: the already-UNRESOLVED obligation gained no row
        assert st[CID_D].state is CS.UNRESOLVED
        assert st[CID_D].transition_count == 2
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == tuple(sorted((CID_B, CID_D)))
        assert replay.cancel_reconciliation == tuple(sorted((CID_B, CID_D)))

    def test_partial_progress_over_several_obligations(self, tmp_path):
        """A terminal, B live, C terminal -- one stuck target blocks nobody."""
        wrote, client, replay, verdict, _ = run(tmp_path, [
            (CID_A, TARGET_A, [CS.AMBIGUOUS]),
            (CID_B, TARGET_B, [CS.AMBIGUOUS]),
            (CID_C, TARGET_C, [CS.AMBIGUOUS])],
            {TARGET_A: found(TARGET_A, "filled"),
             TARGET_B: found(TARGET_B, "new"),
             TARGET_C: found(TARGET_C, "canceled")})
        assert sorted(client.reads) == sorted([TARGET_A, TARGET_B, TARGET_C])
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_B].state is CS.UNRESOLVED
        assert replay.cancel_states[CID_C].state is CS.TARGET_RESOLVED
        assert wrote is True
        assert verdict.eligibility is (
            ReplayEligibility.RECONCILIATION_REQUIRED)
        assert verdict.blocking_cancel_ids == (CID_B,)

    def test_obligations_are_processed_in_replays_deterministic_order(
            self, tmp_path):
        d, path = build(tmp_path, [
            (CID_B, TARGET_B, [CS.AMBIGUOUS]),
            (CID_A, TARGET_A, [CS.AMBIGUOUS])])
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)
        client = ExplodingClient({TARGET_A: found(TARGET_A, "new"),
                                  TARGET_B: found(TARGET_B, "new")})
        order = list(session.replay.cancel_reconciliation)
        try:
            reconcile_cancellation_debt(replay=session.replay,
                                        writer=session.writer, client=client)
        finally:
            session.close()
        assert order == sorted(order), "replay's tuple is already sorted"
        expected = [session.replay.cancel_states[c].target_broker_order_id
                    for c in order]
        assert client.reads == expected

    def test_two_cancellations_on_one_target_each_get_their_own_read(
            self, tmp_path):
        """
        ONE READ PER OBLIGATION, NOT PER TARGET. No memoisation, so each
        journal row's evidence is the read that actually justified it.
        """
        _, client, replay, _, _ = run(tmp_path, [
            (CID_A, TARGET_A, [CS.AMBIGUOUS]),
            (CID_B, TARGET_A, [CS.AMBIGUOUS])],
            {TARGET_A: found(TARGET_A, "canceled")})
        assert client.reads == [TARGET_A, TARGET_A]
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert replay.cancel_states[CID_B].state is CS.TARGET_RESOLVED

    def test_two_answered_cancellations_on_one_target_each_get_their_own_read(
            self, tmp_path):
        """The duplicate-target policy is unchanged for answered requests."""
        _, client, replay, _, _ = run(tmp_path, [
            (CID_A, TARGET_A, [CS.ACKNOWLEDGED]),
            (CID_B, TARGET_A, [CS.REJECTED])],
            {TARGET_A: found(TARGET_A, "new")})
        assert client.reads == [TARGET_A, TARGET_A]
        assert replay.cancel_states[CID_A].state is CS.UNRESOLVED
        assert replay.cancel_states[CID_B].state is CS.UNRESOLVED

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_a_resolved_answered_cancel_cannot_mask_submission_debt(
            self, tmp_path, answered):
        wrote, _, replay, verdict, _ = run(
            tmp_path, [(CID_A, TARGET_A, [answered])],
            {TARGET_A: found(TARGET_A, "filled")}, submit=True)
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert verdict.blocking_cancel_ids == ()
        assert verdict.blocking_client_order_ids
        assert verdict.eligibility is (
            ReplayEligibility.RECONCILIATION_REQUIRED)
        assert replay.reconciliation, "the submission still owes one"
        assert replay.mutation_reconciliation_required

    def test_a_resolved_cancel_cannot_mask_unresolved_submission_debt(
            self, tmp_path):
        wrote, _, replay, verdict, _ = run(
            tmp_path, [(CID_A, TARGET_A, [CS.AMBIGUOUS])],
            {TARGET_A: found(TARGET_A, "filled")}, submit=True)
        assert wrote is True
        assert verdict.blocking_cancel_ids == ()
        assert verdict.blocking_client_order_ids
        assert verdict.eligibility is (
            ReplayEligibility.RECONCILIATION_REQUIRED)
        assert replay.reconciliation, "the submission still owes one"
        assert replay.mutation_reconciliation_required

    def test_one_pass_makes_exactly_one_read_per_obligation(self, tmp_path):
        """No poll, no sleep, no second GET after an unresolved answer."""
        _, client, _, _, _ = run(
            tmp_path, [(CID_A, TARGET_A, [CS.AMBIGUOUS])],
            {TARGET_A: not_found(TARGET_A, OrderLookupOutcome.INCONCLUSIVE)})
        assert len(client.reads) == 1


# ---------------------------------------------------------------------------
# Failing closed
# ---------------------------------------------------------------------------

class TestFailsClosed:

    #: Every state replay holds open, each reached by a legal history.
    #: TARGET_RESOLVED is deliberately absent: it is not an obligation.
    _BLOCKING_CHAINS = [
        ("prepared", CS.PREPARED, []),
        ("acknowledged", CS.ACKNOWLEDGED, [CS.ACKNOWLEDGED]),
        ("rejected", CS.REJECTED, [CS.REJECTED]),
        ("ambiguous", CS.AMBIGUOUS, [CS.AMBIGUOUS]),
        ("unresolved", CS.UNRESOLVED, [CS.AMBIGUOUS, CS.UNRESOLVED]),
    ]
    #: (field, foreign value, the refusal that must fire). Realistic
    #: foreign values: another account's real fingerprint, and LIVE mode.
    _BINDINGS = [
        ("account_fingerprint",
         J.account_fingerprint(J.JournalMode.PAPER, "acct-somebody-else"),
         "another account"),
        ("mode", "live", "across modes"),
    ]

    @pytest.mark.parametrize(
        "field,foreign,refusal", _BINDINGS,
        ids=["account", "mode"])
    @pytest.mark.parametrize(
        "label,state,chain", _BLOCKING_CHAINS,
        ids=[c[0] for c in _BLOCKING_CHAINS])
    def test_a_foreign_obligation_is_refused_before_any_read(
            self, tmp_path, label, state, chain, field, foreign, refusal):
        """
        PROVENANCE IS CHECKED BEFORE THE NETWORK, so a mismatch can never
        become a read -- or a journal row -- about another environment.

        EVERY BLOCKING STATE, BOTH DIMENSIONS. The settled-cancel slice
        widened the obligations the reconciler accepts to include
        `ACKNOWLEDGED` and `REJECTED`; this pins that the account and mode
        binding was not narrowed to the older states along the way. Each
        dimension is poisoned alone and must be refused by ITS OWN check
        -- the message is matched -- so one check cannot stand in for the
        other.
        """
        d, path = build(tmp_path, [(CID_A, TARGET_A, chain)])
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)
        before = open(path, "rb").read()
        replay = session.replay
        # a real, currently blocking obligation in exactly this state
        assert replay.cancel_states[CID_A].state is state
        assert replay.cancel_reconciliation == (CID_A,)
        seq_before = session.writer.next_seq
        poisoned = replay.cancel_states[CID_A]._replace(**{field: foreign})
        assert getattr(poisoned, field) != getattr(
            replay.cancel_states[CID_A], field)
        replay = replay._replace(cancel_states={CID_A: poisoned})
        # ExplodingClient raises AssertionError -- not RuntimeError -- on
        # any mutation surface or unscripted attribute, so a mutation
        # attempt could not be absorbed by the `raises` below.
        client = ExplodingClient({TARGET_A: found(TARGET_A, "filled")})
        try:
            with pytest.raises(RuntimeError, match=refusal):
                reconcile_cancellation_debt(replay=replay,
                                            writer=session.writer,
                                            client=client)
            assert session.writer.next_seq == seq_before
        finally:
            session.close()
        assert client.reads == [], "refused only after a broker read"
        assert open(path, "rb").read() == before

        # the fresh fold is untouched and still owes the reconciliation
        fresh = open_journal_session(mode=J.JournalMode.PAPER,
                                     account_id=ACCOUNT, base=d, path=path,
                                     allow_create=False)
        try:
            assert fresh.replay.cancel_states[CID_A].state is state
            assert fresh.replay.cancel_reconciliation == (CID_A,)
        finally:
            fresh.close()

    def test_an_unreconcilable_state_in_the_blocking_tuple_is_refused(
            self, tmp_path):
        """
        An inconsistent replay must not widen what this slice touches.
        Since the settled-cancel slice the only state outside the five is
        TARGET_RESOLVED, so that is the one injected.
        """
        d, path = build(tmp_path, [(CID_A, TARGET_A,
                                    [CS.ACKNOWLEDGED, CS.TARGET_RESOLVED])])
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)
        replay = session.replay._replace(cancel_reconciliation=(CID_A,))
        client = ExplodingClient({})
        try:
            with pytest.raises(RuntimeError, match="not a reconcilable"):
                reconcile_cancellation_debt(replay=replay,
                                            writer=session.writer,
                                            client=client)
        finally:
            session.close()
        assert client.reads == []

    def test_an_unexpected_lookup_exception_propagates(self, tmp_path):
        """A bug must not be laundered into UNRESOLVED."""
        d, path = build(tmp_path, [(CID_A, TARGET_A, [CS.AMBIGUOUS])])
        before = open(path, "rb").read()
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)
        client = ExplodingClient({}, raises=ZeroDivisionError("bug"))
        try:
            with pytest.raises(ZeroDivisionError):
                reconcile_cancellation_debt(replay=session.replay,
                                            writer=session.writer,
                                            client=client)
        finally:
            session.close()
        assert open(path, "rb").read() == before

    def test_an_append_failure_aborts_the_pass_immediately(self, tmp_path):
        """
        Terminal evidence plus a journal that will not record it is an
        integrity failure, not a resolution. Later obligations are NOT
        attempted -- continuing to write to a journal that just refused a
        write is the inversion write-before-send exists to prevent.
        """
        d, path = build(tmp_path, [
            (CID_A, TARGET_A, [CS.AMBIGUOUS]),
            (CID_B, TARGET_B, [CS.AMBIGUOUS])])
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)

        class Boom(Exception):
            pass

        def refuse(record):
            raise Boom("disk")

        session.writer.append_cancel_transition_at_next_seq = refuse
        client = ExplodingClient({TARGET_A: found(TARGET_A, "filled"),
                                  TARGET_B: found(TARGET_B, "filled")})
        try:
            with pytest.raises(Boom):
                reconcile_cancellation_debt(replay=session.replay,
                                            writer=session.writer,
                                            client=client)
        finally:
            session.close()
        assert len(client.reads) == 1, "the second obligation was not read"

    def test_the_reconciler_never_calls_a_mutation_surface(self, tmp_path):
        """
        BEHAVIOURAL FIREWALL, across every outcome class. The fake raises
        on all ten mutation methods and on any unscripted attribute.
        """
        for label, make, _ in _LOOKUPS:
            wrote, client, _, _, _ = run(
                tmp_path, [(CID_A, TARGET_A, [CS.AMBIGUOUS])],
                {TARGET_A: make()}, name="fire" + label)
            assert client.reads == [TARGET_A], label


# ---------------------------------------------------------------------------
# Structural firewalls
# ---------------------------------------------------------------------------

class TestSettledCancelCrashWindows:
    """
    EVERY CRASH POINT AROUND AN ANSWERED CANCEL FAILS CLOSED OR KEEPS THE
    RIGHT RESOLUTION. Each test drives the real writer, replay and gate
    over a real journal, "crashing" by abandoning the process state and
    re-opening from disk.
    """

    @staticmethod
    def _verdict(d, path):
        s = open_journal_session(mode=J.JournalMode.PAPER, account_id=ACCOUNT,
                                 base=d, path=path, allow_create=False)
        try:
            return s.replay, classify_replay_eligibility(s)
        finally:
            s.close()

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_answer_durable_then_crash_before_lookup(self, tmp_path, answered):
        d, path = build(tmp_path, [(CID_A, TARGET_A, [answered])])
        replay, verdict = self._verdict(d, path)
        assert replay.cancel_states[CID_A].state is answered
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED
        assert verdict.blocking_cancel_ids == (CID_A,)

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_terminal_read_then_crash_before_append(self, tmp_path, answered):
        """
        The venue said terminal, but the process died before the row was
        durable. Nothing on disk changed, so the next start still blocks
        -- and its own pass, reading again, discharges it.
        """
        d, path = build(tmp_path, [(CID_A, TARGET_A, [answered])])
        before = open(path, "rb").read()
        session = open_journal_session(mode=J.JournalMode.PAPER,
                                       account_id=ACCOUNT, base=d, path=path,
                                       allow_create=False)

        class Crash(BaseException):
            pass

        def die(record):
            assert record.prev_state is answered
            assert record.state is CS.TARGET_RESOLVED
            raise Crash()

        session.writer.append_cancel_transition_at_next_seq = die
        client = ExplodingClient({TARGET_A: found(TARGET_A, "filled")})
        try:
            with pytest.raises(Crash):
                reconcile_cancellation_debt(replay=session.replay,
                                            writer=session.writer,
                                            client=client)
        finally:
            session.close()
        assert client.reads == [TARGET_A]
        assert open(path, "rb").read() == before
        replay, verdict = self._verdict(d, path)
        assert replay.cancel_states[CID_A].state is answered
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED

        # the next startup's own pass re-reads and discharges
        s2 = open_journal_session(mode=J.JournalMode.PAPER,
                                  account_id=ACCOUNT, base=d, path=path,
                                  allow_create=False)
        c2 = ExplodingClient({TARGET_A: found(TARGET_A, "filled")})
        try:
            reconcile_cancellation_debt(replay=s2.replay, writer=s2.writer,
                                        client=c2)
        finally:
            s2.close()
        replay, verdict = self._verdict(d, path)
        assert c2.reads == [TARGET_A]
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_unresolved_append_then_crash(self, tmp_path, answered):
        """
        A live answer recorded UNRESOLVED, then the process died. The next
        start blocks on UNRESOLVED; a still-live read writes nothing; a
        terminal one discharges.
        """
        wrote, _, replay, verdict, _ = run(
            tmp_path, [(CID_A, TARGET_A, [answered])],
            {TARGET_A: found(TARGET_A, "pending_cancel")})
        assert wrote is True
        assert replay.cancel_states[CID_A].state is CS.UNRESOLVED
        d = str(tmp_path / "j")
        path = os.path.join(d, "journal.jsonl")
        replay, verdict = self._verdict(d, path)
        assert verdict.eligibility is ReplayEligibility.RECONCILIATION_REQUIRED

        for status, want, changes in (("pending_cancel", CS.UNRESOLVED, False),
                                      ("canceled", CS.TARGET_RESOLVED, True)):
            before = open(path, "rb").read()
            s = open_journal_session(mode=J.JournalMode.PAPER,
                                     account_id=ACCOUNT, base=d, path=path,
                                     allow_create=False)
            try:
                reconcile_cancellation_debt(
                    replay=s.replay, writer=s.writer,
                    client=ExplodingClient({TARGET_A: found(TARGET_A,
                                                            status)}))
            finally:
                s.close()
            assert (open(path, "rb").read() != before) is changes
            replay, _ = self._verdict(d, path)
            assert replay.cancel_states[CID_A].state is want
        _, verdict = self._verdict(d, path)
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_target_resolved_append_then_crash_before_fresh_replay(
            self, tmp_path, answered):
        """
        The resolution is durable; the crash only loses the in-memory
        state. The next start sees TARGET_RESOLVED, owes nothing, and
        performs no read.
        """
        wrote, _, _, _, _ = run(tmp_path, [(CID_A, TARGET_A, [answered])],
                                {TARGET_A: found(TARGET_A, "filled")})
        assert wrote is True
        d = str(tmp_path / "j")
        path = os.path.join(d, "journal.jsonl")
        replay, verdict = self._verdict(d, path)
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE
        s = open_journal_session(mode=J.JournalMode.PAPER, account_id=ACCOUNT,
                                 base=d, path=path, allow_create=False)
        c = ExplodingClient({})
        try:
            assert reconcile_cancellation_debt(
                replay=s.replay, writer=s.writer, client=c) is False
        finally:
            s.close()
        assert c.reads == []

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_a_torn_resolution_is_tail_damage_never_safe(
            self, tmp_path, answered):
        """
        A resolution row cut off mid-write is not a resolution. The journal
        refuses to open as appendable, so no SAFE verdict can come from it.
        """
        wrote, _, _, _, _ = run(tmp_path, [(CID_A, TARGET_A, [answered])],
                                {TARGET_A: found(TARGET_A, "filled")})
        assert wrote is True
        d = str(tmp_path / "j")
        path = os.path.join(d, "journal.jsonl")
        data = open(path, "rb").read()
        last = data.rstrip(b"\n").rfind(b"\n") + 1
        with open(path, "wb") as f:
            f.write(data[:last + (len(data) - last) // 2])
        from core.mutation_journal_replay import JournalTailDamageError
        with pytest.raises(JournalTailDamageError) as exc:
            open_journal_session(mode=J.JournalMode.PAPER,
                                 account_id=ACCOUNT, base=d, path=path,
                                 allow_create=False)
        # the verified prefix still records the answered, blocking state
        verified = exc.value.verified
        assert verified.cancel_states[CID_A].state is answered
        assert verified.cancel_reconciliation == (CID_A,)

    @pytest.mark.parametrize("answered", [CS.ACKNOWLEDGED, CS.REJECTED],
                             ids=["acknowledged", "rejected"])
    def test_only_a_fresh_replay_sees_the_resolution(self, tmp_path, answered):
        """
        The replay the pass consumed is stale by construction: it still
        says the answered obligation blocks. Only bytes re-read off disk
        may authorise startup, which is why the gate is re-run fresh.
        """
        d, path = build(tmp_path, [(CID_A, TARGET_A, [answered])])
        s = open_journal_session(mode=J.JournalMode.PAPER, account_id=ACCOUNT,
                                 base=d, path=path, allow_create=False)
        try:
            stale = s.replay
            reconcile_cancellation_debt(
                replay=stale, writer=s.writer,
                client=ExplodingClient({TARGET_A: found(TARGET_A, "filled")}))
        finally:
            s.close()
        assert stale.cancel_states[CID_A].state is answered
        assert stale.cancel_reconciliation == (CID_A,)
        replay, verdict = self._verdict(d, path)
        assert replay.cancel_states[CID_A].state is CS.TARGET_RESOLVED
        assert verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE


class TestStructure:
    SRC = pathlib.Path("core/cancel_reconciler.py").read_text()
    TREE = ast.parse(SRC)

    def test_exactly_one_client_method_is_ever_called(self):
        """
        STRUCTURAL FIREWALL. Attribute census, so a bound method held
        without being called counts too.
        """
        client_attrs = set()
        for node in ast.walk(self.TREE):
            if (isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "client"):
                client_attrs.add(node.attr)
        assert client_attrs == {"lookup_order_by_broker_order_id"}

    #: Every identifier the module must never USE. Prose may explain why
    #: each is excluded -- that is what the docstrings are for -- so this
    #: is an AST identifier census rather than a text scan. A text scan
    #: here would forbid the module from documenting its own boundaries,
    #: and would pass the moment someone deleted the explanation.
    FORBIDDEN = MUTATION_SURFACES + (
        "_trading", "MutationAuthority", "MutationLeaseManager",
        "MutationRuntime", "CancelBoundary", "CancelPermit",
        "CancelPermitRegistry", "SubmissionBoundary", "next_seq",
        "_CANCELLED_STATUSES", "open", "dumps", "write")

    @pytest.mark.parametrize("forbidden", FORBIDDEN)
    def test_the_module_never_names_a_forbidden_surface(self, forbidden):
        used = set()
        for node in ast.walk(self.TREE):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.ImportFrom):
                used.update(a.name for a in node.names)
            elif isinstance(node, ast.Import):
                used.update(a.name for a in node.names)
        assert forbidden not in used, forbidden

    def test_it_does_not_import_the_replay_module(self):
        """
        Keeps replay's single-importer architecture intact, and keeps the
        explicit reconciliation-state constant the one authority: this
        module consumes the blocking tuple replay already computed rather
        than re-deriving the set.
        """
        for node in ast.walk(self.TREE):
            if isinstance(node, ast.ImportFrom):
                assert node.module != "core.mutation_journal_replay"
            elif isinstance(node, ast.Import):
                assert all(a.name != "core.mutation_journal_replay"
                           for a in node.names)

    def test_the_blocking_set_is_never_re_derived(self):
        """NB5. The graph must not become a second source for this set."""
        used = {n.id for n in ast.walk(self.TREE) if isinstance(n, ast.Name)}
        assert "CANCEL_LEGAL_TRANSITIONS" not in used
        assert "CANCEL_RECONCILIATION_STATES" not in used
        # and not as an import either
        for node in ast.walk(self.TREE):
            if isinstance(node, ast.ImportFrom):
                assert "CANCEL_RECONCILIATION_STATES" not in {
                    a.name for a in node.names}

    def test_the_append_goes_through_the_atomic_writer_api_only(self):
        calls = {n.func.attr for n in ast.walk(self.TREE)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)}
        assert "append_cancel_transition_at_next_seq" in calls
        assert "append_cancel_prepared_at_next_seq" not in calls, (
            "the reconciler describes obligations; it never opens one")
        assert "append_cancel_transition" not in calls

    def test_the_classifier_is_pure(self):
        """No write, no client, no logging inside the classifier."""
        fn = next(n for n in self.TREE.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "classify_target")
        called = {n.func.attr for n in ast.walk(fn)
                  if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute)}
        assert not (called & {"append_cancel_transition_at_next_seq",
                              "lookup_order_by_broker_order_id", "warning",
                              "info", "error"})

    def test_only_the_orchestrator_calls_the_reconciler(self):
        callers = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "cancel_reconciler.py":
                continue
            if "reconcile_cancellation_debt" in f.read_text():
                callers.append(f.name)
        assert callers == ["orchestrator.py"], callers

    def test_the_reconciler_is_the_only_production_writer_of_the_new_states(
            self):
        """
        PRODUCTION WRITER CENSUS. Exactly one module may construct a
        transition naming TARGET_RESOLVED or the reconciliation UNRESOLVED.
        """
        writers = []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "mutation_journal_record.py":
                continue          # the definition, not a use
            text = f.read_text()
            if "TARGET_RESOLVED" in text:
                writers.append(f.name)
        assert writers == ["cancel_reconciler.py"], writers

    def test_the_reconciler_is_the_only_production_writer_of_unresolved(
            self):
        """
        AST CENSUS of `CancelJournalState.UNRESOLVED`. Replay names it only
        as a member of the literal blocking set -- a reader -- and must
        construct no cancel transition; the reconciler is the one module
        that can write it. The other constructor of cancel transitions,
        the protected boundary, never names it.
        """
        naming, constructing = [], []
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "mutation_journal_record.py":
                continue
            tree = ast.parse(f.read_text())
            if any(isinstance(n, ast.Attribute) and n.attr == "UNRESOLVED"
                   and getattr(n.value, "id", None) in ("CancelJournalState",
                                                        "CS")
                   for n in ast.walk(tree)):
                naming.append(f.name)
            if any(isinstance(n, ast.Call)
                   and getattr(n.func, "id", None) == "CancelTransitionRecord"
                   for n in ast.walk(tree)):
                constructing.append(f.name)
        assert naming == ["cancel_reconciler.py",
                          "mutation_journal_replay.py"], naming
        assert constructing == ["cancel_boundary.py",
                                "cancel_reconciler.py"], constructing

    def test_the_reconciler_accepts_exactly_the_five_blocking_states(self):
        """
        The current-state defence is a literal tuple of exactly five named
        members, in step with replay's literal set -- never derived.
        """
        fn = next(n for n in self.TREE.body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == "reconcile_cancellation_debt")
        guards = [n for n in ast.walk(fn)
                  if isinstance(n, ast.Compare)
                  and len(n.ops) == 1 and isinstance(n.ops[0], ast.NotIn)
                  and isinstance(n.comparators[0], ast.Tuple)]
        assert len(guards) == 1
        elts = guards[0].comparators[0].elts
        assert sorted(e.attr for e in elts) == [
            "ACKNOWLEDGED", "AMBIGUOUS", "PREPARED", "REJECTED", "UNRESOLVED"]
        assert all(getattr(e.value, "id", None) == "CancelJournalState"
                   for e in elts)


class TestObservationIsNotAuthority:
    """
    THE FIXED TOKEN IS EVIDENCE, NEVER A DECISION.

    WHY THIS CLASS WAS REWRITTEN. Its first form looked for a note read
    inside an `ast.Compare`, which independent review broke four ways --
    every one of them by binding the read to a temporary first, so the
    comparison no longer contained the read. One of those bypasses is
    reachable and catastrophic: EVERY unresolved token contains the
    substring `resolved_`, so `if "resolved_" in note` would discharge
    every obligation a previous pass left outstanding, with no broker
    evidence at all. A context-shaped guard cannot see that.

    THE REPLACEMENT IS CENSUS-FIRST, SHAPE-SECOND, and the order matters.
    The census pins every production read of the field by module,
    function and count, so ANY new read anywhere fails regardless of what
    it is later used for -- that alone catches all eight documented
    attacks, because each of them needs a read the census does not know
    about. The shape check then follows each read's value through simple
    name binding and refuses the uses that could make it authoritative,
    so an authority use planted INSIDE an already-sanctioned function
    fails too.

    THE SANCTIONED SITES ARE THE ONES THE PUSHED TREE ALREADY HAS. They
    are pinned by name rather than by an allowlist of modules: the record
    layer defines, validates and serialises the field, and three sites in
    the executor interpolate it into an operator-facing message. Display
    is exactly what a closed vocabulary is for; deciding is not.
    """

    #: Every production read of the diagnostic note, pinned exactly.
    #: (module, enclosing function) -> number of reads.
    SANCTIONED_NOTE_READS = {
        # The record model owns the field: one validator and two
        # serialisers. Reading it to length-check and to write it out is
        # the opposite of deriving state from it.
        ("mutation_journal_record.py", "_validate_observation"): 1,
        ("mutation_journal_record.py", "serialize_transition"): 1,
        ("mutation_journal_record.py", "serialize_cancel_transition"): 1,
        # FULL D8: the D8 observation wire helper writes the token out as a
        # value, exactly like the two serialisers above.
        ("mutation_journal_record.py", "_d8_observation_wire"): 1,
        # Three operator-facing messages. Each interpolates the token into
        # a string; none of them branches on WHICH token it is.
        ("order_executor.py", "_cancel_error_note"): 1,
        ("order_executor.py", "_refuse_retry_after_outcome"): 1,
        ("order_executor.py", "submit_order"): 1,
    }

    @staticmethod
    def _note_reads(tree):
        """Every read of `.note` or `getattr(x, "note", ...)`, with owner."""
        owner = {}
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for n in ast.walk(fn):
                    owner.setdefault(id(n), fn)
        found = []
        for n in ast.walk(tree):
            if (isinstance(n, ast.Attribute) and n.attr == "note"
                    and not isinstance(n.ctx, ast.Store)):
                found.append((n, owner.get(id(n))))
            elif (isinstance(n, ast.Call)
                  and getattr(n.func, "id", None) == "getattr"
                  and len(n.args) >= 2
                  and isinstance(n.args[1], ast.Constant)
                  and n.args[1].value == "note"):
                found.append((n, owner.get(id(n))))
        return found

    def test_the_production_note_read_census_is_exact(self):
        """
        LAYER ONE. Every read is named; a new one anywhere fails.

        This is what makes the guard general rather than shaped to the
        bypasses that broke its predecessor. N1-N8 differ only in what
        they DO with the value; all eight must first READ it, and a read
        in a function this table does not name -- or a second read in one
        it does -- fails here before the shape check ever runs.
        """
        census = {}
        for f in sorted(pathlib.Path("core").glob("*.py")):
            for node, fn in self._note_reads(ast.parse(f.read_text())):
                key = (f.name, fn.name if fn else "<module>")
                census[key] = census.get(key, 0) + 1
        assert census == self.SANCTIONED_NOTE_READS, {
            "unexpected": sorted(set(census) - set(self.SANCTIONED_NOTE_READS)),
            "missing": sorted(set(self.SANCTIONED_NOTE_READS) - set(census)),
            "counts": {k: (self.SANCTIONED_NOTE_READS.get(k), v)
                       for k, v in census.items()
                       if self.SANCTIONED_NOTE_READS.get(k) != v},
        }

    #: HOW each sanctioned read's value may be used -- the entire allowed
    #: production surface, derived from the live tree and pinned by value.
    #:
    #: WHY A CONTRACT AND NOT A TAINT ENGINE. The previous layer tried to
    #: follow the value and refuse dangerous operations. Independent
    #: review broke it four ways -- a second alias hop, an `or ""`
    #: wrapper, a tuple/index hop, a helper call -- because a
    #: propagate-and-blacklist analysis has an endless laundering surface
    #: and every fix is one shape behind the next attack.
    #:
    #: THE INVERSION IS THE WHOLE POINT. There are exactly six reads in
    #: production, so the safe set is small enough to enumerate. Instead
    #: of asking "is this use dangerous?", this asks "is this use one of
    #: the six that already exist?" -- and anything else fails without
    #: the guard needing to understand it. A laundering chain cannot help,
    #: because the chain itself is a use that is not on the list.
    #:
    #: THE FINGERPRINT IS THE ANCESTOR CHAIN from each Load up to its
    #: enclosing statement, as (parent-node-type, field) pairs. It is
    #: exact enough that a comparison, a membership test, a string method,
    #: a subscript, an alias assignment, a call argument or a ternary
    #: condition all read differently -- and loose enough that inserting
    #: an unrelated key elsewhere in the same `return` dict does not.
    #: Line numbers are diagnostic only, never identity.
    NOTE_USE_CONTRACTS = {
        # -- VALIDATION: the field is re-wrapped, never inspected. -------
        ("mutation_journal_record.py", "_validate_observation"): (
            "attribute", None, "VALIDATION", (
                ("Call.args[]", "keyword.value", "Call.keywords[]",
                 "Return.value"),
            )),
        # -- SERIALIZATION: written out as a value in the wire dict. -----
        ("mutation_journal_record.py", "serialize_transition"): (
            "attribute", None, "SERIALIZATION", (
                ("Dict.values[]", "IfExp.orelse", "Dict.values[]",
                 "Return.value"),
            )),
        ("mutation_journal_record.py", "serialize_cancel_transition"): (
            "attribute", None, "SERIALIZATION", (
                ("Dict.values[]", "IfExp.orelse", "Dict.values[]",
                 "Return.value"),
            )),
        # FULL D8: the D8 observation wire helper returns the token as a
        # plain VALUE of the wire dict (the None case returns earlier).
        # Serialization only -- no comparison, branch or derivation.
        ("mutation_journal_record.py", "_d8_observation_wire"): (
            "attribute", None, "SERIALIZATION", (
                ("Dict.values[]", "Return.value"),
            )),
        # -- DIAGNOSTIC_FORMATTING: interpolated into operator text. -----
        # An `or` fallback inside a `%` tuple: the token is shown, never
        # asked about.
        ("order_executor.py", "submit_order"): (
            "getattr", None, "DIAGNOSTIC_FORMATTING", (
                ("BoolOp.values[]", "Tuple.elts[]", "BinOp.right",
                 "Call.args[]", "Assign.value"),
            )),
        ("order_executor.py", "_refuse_retry_after_outcome"): (
            "getattr", None, "DIAGNOSTIC_FORMATTING", (
                ("BoolOp.values[]", "Tuple.elts[]", "BinOp.right",
                 "Call.args[]", "Assign.value"),
            )),
        # THE ONLY SITE THAT BINDS A LOCAL, and both of its loads are
        # pinned: one formats the token, one asks only whether there is a
        # token to show. A THIRD load of `note` -- of any shape, including
        # `a = note` -- fails, which is what makes alias laundering
        # unnecessary to reason about.
        ("order_executor.py", "_cancel_error_note"): (
            "getattr", "note", "DIAGNOSTIC_FORMATTING", (
                ("BinOp.right", "IfExp.body", "Tuple.elts[]", "BinOp.right",
                 "Return.value"),
                ("IfExp.test", "Tuple.elts[]", "BinOp.right", "Return.value"),
            )),
    }

    @staticmethod
    def _use_chain(node, parent):
        """(parent-type, field) pairs from a Load up to its statement."""
        chain = []
        cur = node
        while id(cur) in parent:
            p = parent[id(cur)]
            field = None
            for name, value in ast.iter_fields(p):
                if value is cur:
                    field = name
                    break
                if isinstance(value, list) and any(x is cur for x in value):
                    field = name + "[]"
                    break
            chain.append("%s.%s" % (type(p).__name__, field))
            if isinstance(p, ast.stmt):
                break
            cur = p
        return tuple(chain)

    def _derive_contracts(self, root="core"):
        """Every note read in production, with its exact use contract."""
        derived = {}
        for f in sorted(pathlib.Path(root).glob("*.py")):
            tree = ast.parse(f.read_text())
            for fn in ast.walk(tree):
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                reads = [(n, form) for n in ast.walk(fn)
                         for form in [self._read_form(n)] if form]
                if not reads:
                    continue
                parent = {}
                for pnode in ast.walk(fn):
                    for child in ast.iter_child_nodes(pnode):
                        parent[id(child)] = pnode
                for node, form in reads:
                    cur = node
                    while id(cur) in parent and not isinstance(cur, ast.stmt):
                        cur = parent[id(cur)]
                    bound = None
                    if (isinstance(cur, ast.Assign) and cur.value is node
                            and len(cur.targets) == 1
                            and isinstance(cur.targets[0], ast.Name)):
                        bound = cur.targets[0].id
                    if bound:
                        uses = tuple(sorted(
                            self._use_chain(n2, parent) for n2 in ast.walk(fn)
                            if isinstance(n2, ast.Name) and n2.id == bound
                            and isinstance(n2.ctx, ast.Load)))
                    else:
                        uses = (self._use_chain(node, parent),)
                    key = (f.name, fn.name)
                    assert key not in derived, (
                        "two note reads in one function: %s" % (key,))
                    derived[key] = (form, bound, uses)
        return derived

    @staticmethod
    def _read_form(n):
        if (isinstance(n, ast.Attribute) and n.attr == "note"
                and not isinstance(n.ctx, ast.Store)):
            return "attribute"
        if (isinstance(n, ast.Call)
                and getattr(n.func, "id", None) == "getattr"
                and len(n.args) >= 2
                and isinstance(n.args[1], ast.Constant)
                and n.args[1].value == "note"):
            return "getattr"
        return None

    def test_every_production_note_use_matches_its_sanctioned_contract(self):
        """
        LAYER TWO, REPLACED. Not "is this use dangerous" but "is this use
        one of the six that already exist". Any other shape fails without
        the guard having to recognise it.

        This is also the POSITIVE CONTROL required of a guard this strict:
        it is green on the current tree, so the six legitimate uses are
        demonstrably accepted rather than the field being banned outright.
        """
        derived = self._derive_contracts()
        expected = {k: (v[0], v[1], v[3])
                    for k, v in self.NOTE_USE_CONTRACTS.items()}
        assert derived == expected, {
            "unexpected sites": sorted(set(derived) - set(expected)),
            "missing sites": sorted(set(expected) - set(derived)),
            "changed": {k: {"expected": expected[k], "actual": derived[k]}
                        for k in set(derived) & set(expected)
                        if derived[k] != expected[k]},
        }

    def test_the_sanction_manifest_itself_is_pinned(self):
        """
        THE MANIFEST IS THE SAFETY SURFACE, so a seventh entry must be a
        visible, reviewed edit rather than something a future change can
        add quietly alongside the production read it legalises.
        """
        # FULL D8 rows 8/9: the seventh site is the reviewed, visible edit.
        assert len(self.NOTE_USE_CONTRACTS) == 7
        assert sorted(self.NOTE_USE_CONTRACTS) == sorted(
            self.SANCTIONED_NOTE_READS), (
            "the two layers must name exactly the same seven sites")
        assert all(v == 1 for v in self.SANCTIONED_NOTE_READS.values()), (
            "one read per sanctioned function; a second is a new surface")
        categories = sorted({v[2] for v in self.NOTE_USE_CONTRACTS.values()})
        assert categories == ["DIAGNOSTIC_FORMATTING", "SERIALIZATION",
                              "VALIDATION"]
        # exactly one site may bind a local, and it is named.
        bound = sorted(k for k, v in self.NOTE_USE_CONTRACTS.items()
                       if v[1] is not None)
        assert bound == [("order_executor.py", "_cancel_error_note")]

    def test_the_formatting_uses_the_pushed_tree_relies_on_stay_legal(self):
        """
        THE CONTROL. B1 must not be "solved" by banning every read: the
        frozen production tree legitimately interpolates the token into
        three operator-facing messages, and a guard that rejected those
        would make the reviewed tree illegal rather than safer.
        """
        census = {}
        for f in sorted(pathlib.Path("core").glob("*.py")):
            for node, fn in self._note_reads(ast.parse(f.read_text())):
                census[(f.name, fn.name if fn else "<module>")] = True
        for site in (("order_executor.py", "_cancel_error_note"),
                     ("order_executor.py", "_refuse_retry_after_outcome"),
                     ("order_executor.py", "submit_order")):
            assert site in census, site

    def test_the_reconciler_never_reads_an_observation_at_all(self):
        """
        THE STRONGEST FORM OF THE RULE, for the one module that writes
        resolutions: it does not read the field, so it cannot be made to
        depend on it without failing the census above as well.
        """
        tree = ast.parse(pathlib.Path("core/cancel_reconciler.py").read_text())
        assert self._note_reads(tree) == []
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert "last_observation" not in names
        assert "note" not in names

    def test_no_production_module_compares_against_a_verdict_token(self):
        for f in sorted(pathlib.Path("core").glob("*.py")):
            if f.name == "cancel_reconciler.py":
                continue
            text = f.read_text()
            for verdict in TargetVerdict:
                assert verdict.value not in text, (f.name, verdict.value)

    def test_every_unresolved_token_contains_the_resolved_substring(self):
        """
        WHY LAYER TWO EXISTS, stated as an assertion so the hazard cannot
        quietly disappear from the reasoning. `"resolved_" in note` is
        true for EVERY token a still-blocking obligation can carry, so a
        substring test would discharge all of them on no evidence. If a
        future slice renames the tokens and this becomes false, the guard
        is still correct -- but the reason recorded here must be updated
        rather than silently outlived.
        """
        blocking = [v.value for v in TargetVerdict if v not in CR._RESOLVING]
        assert blocking, "there must be tokens that do not resolve"
        assert all("resolved_" in v for v in blocking), blocking


class TestStartupOrdering:
    """
    THE ACCOUNTING GUARANTEE THAT MAKES `RESOLVED_FILLED` SAFE.

    A FILLED target discharges the CANCELLATION obligation while leaving
    POSITION exposure the tracker has not seen. That is safe only because
    nothing can submit an order between the gate clearing and
    `tracker.reconcile()` completing -- so this is pinned structurally
    rather than trusted.
    """

    SRC = pathlib.Path("core/orchestrator.py").read_text()
    TREE = ast.parse(SRC)

    def _fn(self, name):
        klass = next(n for n in ast.walk(self.TREE)
                     if isinstance(n, ast.ClassDef) and n.name == "Orchestrator")
        return next(f for f in klass.body
                    if isinstance(f, ast.FunctionDef) and f.name == name)

    def test_startup_reconciles_positions_before_it_returns(self):
        calls = [n.func.attr for n in ast.walk(self._fn("_startup_components"))
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)]
        assert "sync" in calls and "reconcile" in calls
        assert calls.index("sync") < calls.index("reconcile")

    def test_bars_are_subscribed_only_after_startup_returns(self):
        """
        `_on_bar` is the only route to strategy evaluation and order
        submission, and it cannot fire before `subscribe_bars`, which
        cannot run before `_startup()` returns.
        """
        fn = self._fn("run_live")
        seq = [n for n in ast.walk(fn)
               if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr in ("_startup", "subscribe_bars")]
        names = [n.func.attr for n in seq]
        assert names.index("_startup") < names.index("subscribe_bars")
        startup_line = next(n.lineno for n in seq if n.func.attr == "_startup")
        subscribe_line = next(n.lineno for n in seq
                              if n.func.attr == "subscribe_bars")
        assert startup_line < subscribe_line

    def test_startup_components_submits_nothing(self):
        calls = {n.func.attr for n in ast.walk(self._fn("_startup_components"))
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)}
        for forbidden in ("submit_order", "cancel_order", "cancel_order_by_id",
                          "replace_order", "close_position", "liquidate",
                          "_protected_submit", "_protected_cancel"):
            assert forbidden not in calls, forbidden


class TestStartupIntegration:

    SRC = pathlib.Path("core/orchestrator.py").read_text()
    TREE = ast.parse(SRC)

    def test_exactly_one_bootstrap_call_site(self):
        """
        ONE WAY TO OBTAIN A RUNTIME. The loop may execute it twice; a
        second literal call site would be a second path to mutation
        authority.
        """
        calls = [n for n in ast.walk(self.TREE) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None) == "bootstrap_mutation_runtime"]
        assert len(calls) == 1
        assert [k.arg for k in calls[0].keywords] == ["client"]

    def test_exactly_one_reconciler_call_site(self):
        calls = [n for n in ast.walk(self.TREE) if isinstance(n, ast.Call)
                 and getattr(n.func, "id", None)
                 == "reconcile_cancellation_debt"]
        assert len(calls) == 1
        assert sorted(k.arg for k in calls[0].keywords) == [
            "client", "replay", "writer"]

    def test_the_runtime_itself_is_never_handed_to_the_reconciler(self):
        """
        The reconciler must not receive the cancel boundary, the
        submission boundary or the permit registry that a runtime carries.
        """
        call = next(n for n in ast.walk(self.TREE) if isinstance(n, ast.Call)
                    and getattr(n.func, "id", None)
                    == "reconcile_cancellation_debt")
        for kw in call.keywords:
            assert not (isinstance(kw.value, ast.Name)
                        and kw.value.id == "runtime")

    def test_the_reconciler_result_is_never_the_authorisation(self):
        """
        FINAL GATE IS SOLE AUTHORITY. The call is a bare statement: its
        bool is not assigned, not tested and not returned, so it cannot
        appear in the predicate that lets startup continue.
        """
        fn = next(f for f in ast.walk(self.TREE)
                  if isinstance(f, ast.FunctionDef) and f.name == "_startup")
        for node in ast.walk(fn):
            if (isinstance(node, ast.Call)
                    and getattr(node.func, "id", None)
                    == "reconcile_cancellation_debt"):
                parent_is_bare = any(
                    isinstance(p, ast.Expr) and p.value is node
                    for p in ast.walk(fn))
                assert parent_is_bare, (
                    "the reconciler's return value must not be consumed")

    @staticmethod
    def _startup_loop(tree):
        fn = next(f for f in ast.walk(tree)
                  if isinstance(f, ast.FunctionDef) and f.name == "_startup")
        return fn, next(n for n in ast.walk(fn) if isinstance(n, ast.While)
                        and any(isinstance(c, ast.Call)
                                and getattr(c.func, "id", None)
                                == "bootstrap_mutation_runtime"
                                for c in ast.walk(n)))

    def test_the_break_condition_is_exactly_the_safe_gate(self):
        """
        B2-A. THE OLD FORM ONLY CHECKED THAT THE DUMPED TEST CONTAINED
        THE WORDS `SAFE_TO_MUTATE`, so `if verdict is SAFE or reconciled:`
        passed it -- and that mutant lets startup continue on the SECOND
        iteration whatever the fresh verdict says, making "the reconciler
        ran" the authorisation. That is the exact inversion the fresh
        replay exists to forbid.

        THE CONDITION IS NOW PINNED BY SHAPE, not by substring: a single
        `is` comparison of `verdict.eligibility` against
        `ReplayEligibility.SAFE_TO_MUTATE`, with no `BoolOp` anywhere in
        it. Anything disjoined onto the gate fails here.
        """
        _, loop = self._startup_loop(self.TREE)
        breaking = [n for n in ast.walk(loop) if isinstance(n, ast.If)
                    and any(isinstance(b, ast.Break) for b in n.body)]
        assert len(breaking) == 1, "exactly one conditional break"
        test = breaking[0].test
        assert not any(isinstance(n, ast.BoolOp) for n in ast.walk(test)), (
            "the gate must not be disjoined with anything: %s"
            % ast.dump(test))
        assert isinstance(test, ast.Compare), ast.dump(test)
        assert len(test.ops) == 1 and isinstance(test.ops[0], ast.Is)
        assert isinstance(test.left, ast.Attribute)
        assert test.left.attr == "eligibility"
        right = test.comparators[0]
        assert isinstance(right, ast.Attribute)
        assert right.attr == "SAFE_TO_MUTATE"
        assert getattr(right.value, "id", None) == "ReplayEligibility"
        # and only ONE break exists in the whole loop
        assert len([n for n in ast.walk(loop)
                    if isinstance(n, ast.Break)]) == 1

    def test_the_latch_is_read_in_the_refusal_condition(self):
        """
        B2-B. ASSIGNED IS NOT ENOUGH. The old guard proved `reconciled`
        was set; it never proved anything consulted it. Dropping it from
        the refusal test leaves a write-only name and an unbounded
        bootstrap/reconcile/release loop against the venue.
        """
        _, loop = self._startup_loop(self.TREE)
        raising = [n for n in ast.walk(loop) if isinstance(n, ast.If)
                   and any(isinstance(b, ast.Raise) for b in ast.walk(n))]
        assert raising, "the loop must have a refusal branch"
        reads = [n for r in raising for n in ast.walk(r.test)
                 if isinstance(n, ast.Name) and n.id == "reconciled"
                 and isinstance(n.ctx, ast.Load)]
        assert reads, (
            "`reconciled` must be READ in the refusal condition, or a "
            "second reconciliation pass is reachable")
        assigns = [n for n in ast.walk(loop) if isinstance(n, ast.Assign)
                   and any(getattr(t, "id", None) == "reconciled"
                           for t in n.targets)]
        assert len(assigns) == 1 and assigns[0].value.value is True, (
            "exactly one latch set, and never reset inside the loop")

    def test_the_normal_path_releases_before_returning_to_the_bootstrap(self):
        """
        B2-C. THE OLD GUARD ACCEPTED THE EXCEPTION-PATH RELEASE. It
        asserted only that some release appeared after the reconcile
        call, which the `except BaseException` handler satisfies on its
        own -- so deleting the straight-line release passed.

        This walks the loop body at STATEMENT level: after the statement
        containing the reconciliation call there must be a top-level
        `self._release_mutation_runtime()` before control returns to the
        top. A release nested inside a handler does not count.
        """
        _, loop = self._startup_loop(self.TREE)
        idx = None
        for i, st in enumerate(loop.body):
            if any(isinstance(n, ast.Call)
                   and getattr(n.func, "id", None)
                   == "reconcile_cancellation_debt" for n in ast.walk(st)):
                idx = i
        assert idx is not None, "the reconcile call must be in the loop body"
        after = loop.body[idx + 1:]
        releases = [st for st in after
                    if isinstance(st, ast.Expr)
                    and isinstance(st.value, ast.Call)
                    and isinstance(st.value.func, ast.Attribute)
                    and st.value.func.attr == "_release_mutation_runtime"]
        assert len(releases) == 1, (
            "exactly one straight-line release between the pass and the "
            "next bootstrap; got %d" % len(releases))
        latch = [i for i, st in enumerate(after)
                 if isinstance(st, ast.Assign)
                 and any(getattr(t, "id", None) == "reconciled"
                         for t in st.targets)]
        assert latch and after.index(releases[0]) < latch[0], (
            "release must precede the latch, so the flock is dropped "
            "before the loop repeats")



# ---------------------------------------------------------------------------
# B2 -- the startup loop, driven BEHAVIOURALLY through the real _startup.
# ---------------------------------------------------------------------------

class _Verdict:
    """A replay verdict with only the two fields the loop reads."""

    def __init__(self, eligibility, cancel_ids=(), submit_ids=(), d8_ids=()):
        self.eligibility = eligibility
        self.blocking_cancel_ids = tuple(cancel_ids)
        self.blocking_client_order_ids = tuple(submit_ids)
        # The real verdict always carries the liquidation family (L2-D1),
        # defaulting to empty; the refusal message reads it directly.
        self.blocking_liquidation_attempt_ids = ()
        # FULL D8 (SC-9): the real verdict always carries the D8 family,
        # read DIRECTLY by the startup refusal (no default; see s6).
        self.blocking_d8_attempt_ids = tuple(d8_ids)


class _Session:
    def __init__(self):
        # F17 K1 (reviewed fixture correction): a well-formed, empty PAPER
        # replay. K1 refuses a malformed replay, so `object()` would stop
        # startup before the loop behaviour these tests pin.
        from types import SimpleNamespace
        from core.mutation_journal import JournalMode
        self.replay = SimpleNamespace(
            acknowledged=(), intents={}, mode=JournalMode.PAPER)
        self.writer = object()


class _LiquidationAuthorizer:
    """A real SAFE runtime always carries one (circuit-breaker L2-C)."""

    def __init__(self):
        self.declared = []

    def declare_execution_policy(self, *, dry_run):
        self.declared.append(dry_run)


class _Runtime:
    def __init__(self, verdict):
        self.replay_verdict = verdict
        self.session = _Session()
        self.liquidation_authorizer = _LiquidationAuthorizer()


class TestStartupLoopBehaviour:
    """
    THE ROOT CAUSE OF B2, ADDRESSED DIRECTLY.

    Before this class the startup loop was pinned only by AST shape, and
    three mutations of it therefore survived: breaking on `reconciled`,
    dropping the latch from the refusal, and deleting the straight-line
    release. Structural guards can be shaped to the mutant that motivated
    them; an event trace of the real `_startup` cannot.

    THE REAL METHOD RUNS. Only the things outside this slice's question
    are replaced -- the broker client, the halt-file probe, the runtime
    factory, the reconciler, the release helper and the component
    construction that follows a SAFE verdict. The loop itself, the
    verdict test, the latch and the refusal are production code.

    THE FAKE RECONCILER RETURNS True IN EVERY CASE, deliberately. If the
    bool were ever consulted for permission, S3 would proceed instead of
    refusing, and that is the whole point of returning it.
    """

    @staticmethod
    def _orchestrator(monkeypatch, verdicts, trace):
        from core.orchestrator import Orchestrator
        import core.orchestrator as ORCH
        import core.alpaca_client as AC

        orch = object.__new__(Orchestrator)
        orch.session_id = "s-test"
        orch._dry_run = True              # skips the market-hours probe
        orch._symbols = ("SPY",)
        orch.config = {}
        orch._trade_logger = None
        orch._mutation_bootstrap_attempted = False
        orch._mutation_runtime = None

        # F17 K1 (authorized fixture correction): a client that resolves to
        # PAPER, which K1 re-checks. Nothing else on it is reachable.
        from types import SimpleNamespace
        monkeypatch.setattr(AC, "AlpacaClient",
                            lambda *a, **k: SimpleNamespace(is_paper=True),
                            raising=True)

        class _NoLock:
            def __init__(self, *a, **k):
                pass

            def exists(self):
                return False

        monkeypatch.setattr(ORCH, "Path", _NoLock, raising=True)

        pending = list(verdicts)

        def _bootstrap(*, client):
            trace.append("bootstrap%d" % (len(
                [e for e in trace if e.startswith("bootstrap")]) + 1))
            assert pending, (
                "bootstrap called more times than the test scripted -- the "
                "loop is not bounded")
            return _Runtime(pending.pop(0))

        def _reconcile(*, replay, writer, client):
            trace.append("reconcile")
            assert trace.count("reconcile") <= 1, (
                "more than one reconciliation pass in one startup")
            return True                   # NEVER permission

        def _release():
            trace.append("release%d" % (len(
                [e for e in trace if e.startswith("release")]) + 1))
            orch._mutation_runtime = None

        def _components():
            trace.append("startup_components")

        monkeypatch.setattr(ORCH, "bootstrap_mutation_runtime", _bootstrap,
                            raising=True)
        monkeypatch.setattr(ORCH, "reconcile_cancellation_debt", _reconcile,
                            raising=True)
        monkeypatch.setattr(orch, "_release_mutation_runtime", _release,
                            raising=False)
        monkeypatch.setattr(orch, "_startup_components", _components,
                            raising=False)
        return orch

    SAFE = ReplayEligibility.SAFE_TO_MUTATE
    BLOCKED = ReplayEligibility.RECONCILIATION_REQUIRED

    def test_s1_safe_immediately(self, monkeypatch):
        """One bootstrap, no reconciliation, startup proceeds."""
        trace = []
        orch = self._orchestrator(monkeypatch, [_Verdict(self.SAFE)], trace)
        orch._startup()
        assert trace == ["bootstrap1", "startup_components"], trace
        assert trace.count("reconcile") == 0

    def test_s5_d8_debt_refuses_with_exact_r33_before_any_reconcile(
            self, monkeypatch):
        """
        FULL D8 (SC-9, exercised): D8 debt refuses startup FIRST with the
        exact R-33 text -- even when cancellation debt is ALSO present, so
        the legacy reconciler would otherwise run. No reconcile, no second
        bootstrap, no components.
        """
        from core.mutation_replay_gate import D8_STARTUP_REFUSAL_TEMPLATE
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=("cid-1",),
                      d8_ids=("att-1", "att-2"))],
            trace)
        with pytest.raises(RuntimeError) as err:
            orch._startup()
        assert str(err.value) == D8_STARTUP_REFUSAL_TEMPLATE.format(
            ids="att-1, att-2")
        assert trace == ["bootstrap1", "release1"], trace
        assert trace.count("reconcile") == 0
        assert "startup_components" not in trace

    def test_s6_a_verdict_without_the_d8_field_fails_closed(self,
                                                             monkeypatch):
        """NO MISSING-DEBT FALLBACK: a verdict object lacking the D8 family
        is not treated as "no D8 debt"; startup raises and proceeds no
        further."""
        class _Incomplete(_Verdict):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                del self.blocking_d8_attempt_ids
        trace = []
        orch = self._orchestrator(
            monkeypatch, [_Incomplete(self.BLOCKED, cancel_ids=("cid-1",))],
            trace)
        with pytest.raises(AttributeError):
            orch._startup()
        assert trace.count("reconcile") == 0
        assert "startup_components" not in trace

    def test_s2_blocked_with_no_cancel_debt(self, monkeypatch):
        """
        Submission-only debt is not recoverable here, so the journal is
        refused exactly as before: no pass, no second bootstrap.
        """
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=(), submit_ids=("coid-1",))],
            trace)
        with pytest.raises(RuntimeError):
            orch._startup()
        assert trace == ["bootstrap1", "release1"], trace
        assert trace.count("reconcile") == 0
        assert trace.count("startup_components") == 0

    def test_s3_cancel_debt_still_blocked_after_the_pass(self, monkeypatch):
        """
        THE CASE THAT CATCHES THE WORST MUTANT. The pass runs, the
        reconciler returns True, and the SECOND verdict is still blocked
        -- so startup must refuse. Anything that treats "the reconciler
        ran" or "the reconciler returned True" as permission proceeds
        here instead.

        The trace also pins the lifecycle: release1 strictly before
        bootstrap2.
        """
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=("cid-1",)),
             _Verdict(self.BLOCKED, cancel_ids=("cid-1",))],
            trace)
        with pytest.raises(RuntimeError):
            orch._startup()
        assert trace == ["bootstrap1", "reconcile", "release1",
                         "bootstrap2", "release2"], trace
        assert trace.index("release1") < trace.index("bootstrap2")
        assert trace.count("reconcile") == 1
        assert trace.count("bootstrap1") + trace.count("bootstrap2") == 2
        assert "startup_components" not in trace

    def test_s4_cancel_debt_cleared_by_the_pass(self, monkeypatch):
        """
        Startup proceeds -- and it proceeds because the SECOND verdict is
        SAFE, not because the pass happened. S3 is the control that
        proves the difference.
        """
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=("cid-1",)),
             _Verdict(self.SAFE)],
            trace)
        orch._startup()
        assert trace == ["bootstrap1", "reconcile", "release1",
                         "bootstrap2", "startup_components"], trace
        assert trace.index("release1") < trace.index("bootstrap2")
        assert trace.count("reconcile") == 1

    def test_the_pass_never_runs_twice_even_if_debt_persists(self,
                                                             monkeypatch):
        """
        ONE PASS PER STARTUP, proved by exhaustion rather than by shape:
        the fake scripts exactly two verdicts and aborts on a third
        bootstrap, and the reconciler aborts on a second call. A loop
        that reset or ignored the latch fails here deterministically
        instead of hanging.
        """
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=("cid-1",)),
             _Verdict(self.BLOCKED, cancel_ids=("cid-1",))],
            trace)
        with pytest.raises(RuntimeError):
            orch._startup()
        assert len([e for e in trace if e.startswith("bootstrap")]) == 2
        assert trace.count("reconcile") == 1

    def test_the_reconciler_return_value_is_not_permission(self,
                                                           monkeypatch):
        """
        The fake returns True in every case above. S3 still refuses, so
        the bool demonstrably does not authorise anything; only the fresh
        verdict does.
        """
        trace = []
        orch = self._orchestrator(
            monkeypatch,
            [_Verdict(self.BLOCKED, cancel_ids=("cid-1",)),
             _Verdict(self.BLOCKED, cancel_ids=("cid-1",))],
            trace)
        with pytest.raises(RuntimeError) as exc:
            orch._startup()
        assert "reconcil" in str(exc.value).lower()
        assert "startup_components" not in trace

    def test_a_reconciler_failure_releases_and_propagates(self,
                                                          monkeypatch):
        """
        The pass raising must not leave the journal locked, and must not
        be converted into a refusal that looks like ordinary debt.
        """
        import core.orchestrator as ORCH
        trace = []
        orch = self._orchestrator(
            monkeypatch, [_Verdict(self.BLOCKED, cancel_ids=("cid-1",))],
            trace)

        def _boom(*, replay, writer, client):
            trace.append("reconcile")
            raise ZeroDivisionError("disk")

        monkeypatch.setattr(ORCH, "reconcile_cancellation_debt", _boom,
                            raising=True)
        with pytest.raises(ZeroDivisionError):
            orch._startup()
        assert trace == ["bootstrap1", "reconcile", "release1"], trace
        assert "startup_components" not in trace
