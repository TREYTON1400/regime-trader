"""
mutation_replay_gate.py

Whether an already-open journal leaves this process free to mutate, or owes
reconciliation first (audit F17-5).

ONE QUESTION, ASKED ONCE AT STARTUP. A resumed journal may carry intents
whose outcome was never established -- an order PREPARED but never confirmed
sent, an AMBIGUOUS response, an inconclusive lookup. Until those are
resolved against the broker, this process does not know what exposure
already exists, and every new submission would be sized from a position set
it cannot see.

    reconciliation obligations outstanding  ->  RECONCILIATION_REQUIRED
    none outstanding                        ->  SAFE_TO_MUTATE

"Reconciliation obligations" means BOTH mutation families the journal can
record: unresolved submissions and unresolved cancellations. The rule was
always written that way; until cancel replay existed there was only one
family to read, and reading only submissions afterwards would have made
SAFE_TO_MUTATE say something the journal did not support.

WHY THE BLOCK IS ALL-OR-NOTHING. An unresolved intent is an ACCOUNT-level
fact, not a per-symbol one: `RiskManager` sizes from equity and buying power
and `CircuitBreaker` from realised P&L, so an order that may already have
filled corrupts every later sizing decision, not just the one for its own
symbol. A per-symbol or per-intent gate would also be a second policy that
must stay consistent with the journal -- and the repository's own precedent,
`trading_halted.lock`, halts everything and requires manual clearance.

THE REPLAY LAYER IS THE AUTHORITY, NOT THIS MODULE. `ReplayResult` already
computes `reconciliation` from `RECONCILIATION_STATES` while reconstructing
intents, so this module reads that field rather than re-deriving it. The
duplication it avoids is not typing: a second hard-coded state list here
could silently disagree with the journal's own after a state-model change,
and the two would then answer the same question differently. There is one
list, and it lives where the states are defined.

UNWIRED BY DESIGN (this slice). Nothing in production calls this; a census
test pins ZERO production consumers. It is landed on its own so the policy
-- which states block, and whether the block is global -- is settled and
reviewed before startup depends on it.

WHAT THIS IS NOT. Not first-run authority: whether a journal may be created
at all is a startup decision this module never sees, and it takes no
parameter that could express one. Not permission to submit: that is the
`SubmissionPermitRegistry`'s, granted per identity after a durable PREPARED.
Not a broker check: nothing here reads a venue, and an outstanding
obligation is discharged by reconciliation, which does not exist yet. Not
live-trading approval: a SAFE_TO_MUTATE verdict says the JOURNAL is clear
and nothing else.

A NOTE ON "SAFE". The name is scoped deliberately and narrowly. It answers
"does the journal record unfinished business?" -- never "is trading
approved", "is this account funded", "is the market open", or "is live
enabled". Every one of those has its own gate elsewhere, and this verdict
must never be read as standing in for any of them.
"""

from __future__ import annotations

from enum import Enum
from typing import NamedTuple, Optional, Tuple

from core.mutation_journal_session import JournalSession

__all__ = [
    "ReplayEligibility",
    "ReplayEligibilityVerdict",
    "classify_replay_eligibility",
]


class ReplayEligibility(Enum):
    """
    What a journal's replayed state says about new mutations.

    TWO MEMBERS, AND NO THIRD IS COMING. A "degraded" or "partial" member
    would be a per-symbol or per-intent policy, and the reasons that is
    wrong are in the module docstring. The VALUE is the stable token,
    matching every other enum in this layer: if a verdict is ever logged,
    `.value` is what may be written, never `.name` and never `str(...)`.
    """

    #: The journal records no outstanding reconciliation obligation of ANY
    #: mutation family -- neither a submission nor a cancellation.
    SAFE_TO_MUTATE = "safe_to_mutate"
    #: At least one mutation's outcome was never established -- a submission
    #: or a cancellation. New mutations must wait until those are resolved
    #: against the broker. The FAMILY is reported by the verdict's two id
    #: tuples; the eligibility itself is deliberately family-blind, because
    #: an unresolved mutation is an account-level fact either way.
    RECONCILIATION_REQUIRED = "reconciliation_required"


class ReplayEligibilityVerdict(NamedTuple):
    """
    The classification, and the identities that produced it.

    IMMUTABLE, AND CARRYING NO AUTHORITY OF ITS OWN. It holds no session, no
    writer, no replay object and no permit, so it cannot be used to append a
    record, grant a permit, open a journal or reach a broker. It is evidence
    about a journal, not a handle on one -- which is why a caller may pass
    it around freely without passing along the ability to act.

    `blocking_client_order_ids` is EXACTLY what replay reported, in replay's
    own order, with no normalisation of any kind. These strings address real
    broker orders: trimming, re-casing or re-encoding one would produce an
    identity that looks similar and addresses nothing.

    `blocking_cancel_ids` is the same promise for CANCELLATION identities,
    and it is a separate field precisely because the two are not the same
    kind of thing. A `cancel_id` is journal-local -- the venue never sees it,
    so it addresses no broker order and must never be handed to anything
    that expects one. Either tuple being non-empty means the same thing for
    eligibility; only the remedy differs.
    """

    #: SAFE_TO_MUTATE or RECONCILIATION_REQUIRED.
    eligibility: ReplayEligibility
    #: The unresolved SUBMISSION identities, in replay's own order.
    blocking_client_order_ids: Tuple[str, ...] = ()
    #: The unresolved CANCELLATION identities, in replay's own order.
    #:
    #: A SECOND TUPLE RATHER THAN MORE ENTRIES IN THE FIRST. A `cancel_id` is
    #: a journal-local correlation id the venue never receives; a
    #: `client_order_id` addresses a real broker order. Putting one in the
    #: other's tuple would make the field above's contract false and would
    #: hand an operator an identity that looks like an order handle and
    #: addresses nothing. The ELIGIBILITY is what says "blocked"; these two
    #: say "by what", and they stay separately typed.
    #:
    #: Appended with a default so every existing construction -- production
    #: and test -- keeps working unchanged.
    blocking_cancel_ids: Tuple[str, ...] = ()
    #: The outstanding LIQUIDATION attempt identities, in replay's order.
    #:
    #: A THIRD TUPLE, FOR THE SAME REASON THE SECOND EXISTS. An attempt id
    #: is journal-local correlation for one bulk liquidation; it addresses
    #: no broker order and is not a cancellation operation. A durable
    #: liquidation PREPARED is outstanding mutation intent whose broker
    #: outcome is unknown, so it blocks exactly as the other two families
    #: do. The accepted risk trip it was prepared for is HALT state and
    #: never appears here. Appended with a default, like the second.
    blocking_liquidation_attempt_ids: Tuple[str, ...] = ()
    #: FULL D8. The attempt ids of every durable `d8_cancel_prepared_v1`, in
    #: replay's order. A FOURTH family, journal-local, addressing no broker
    #: order by itself. Blocks FOREVER (C-3): no supported procedure clears
    #: it, and it never reaches the legacy cancellation reconciler.
    #: Appended with a default, like the two before it.
    blocking_d8_attempt_ids: Tuple[str, ...] = ()


#: C-5 R-33 (owner-marked A; DR-21 meaning). "Nothing was cancelled, cleared,
#: adopted or written" describes ONLY this startup check's own actions; it
#: does not prove that no earlier process sent a cancellation.
D8_STARTUP_REFUSAL_TEMPLATE = (
    "Startup refused: D8 cancellation debt for attempt(s) {ids}. Nothing was "
    "cancelled, cleared, adopted or written. Broker state is unknown. No "
    "supported procedure discharges this debt: preserve the journal and "
    "escalate.")


def d8_startup_refusal(verdict: "ReplayEligibilityVerdict") -> Optional[str]:
    """
    The exact R-33 refusal for a verdict carrying D8 debt, or None.
    Reads the field DIRECTLY: a verdict that cannot answer raises.
    """
    ids = tuple(verdict.blocking_d8_attempt_ids)
    if not ids:
        return None
    return D8_STARTUP_REFUSAL_TEMPLATE.format(ids=", ".join(ids))


def classify_replay_eligibility(
    session: JournalSession,
) -> ReplayEligibilityVerdict:
    """
    Classify *session*'s replayed state. Reads only; changes nothing.

    OBSERVATIONALLY PURE. No byte is written, no sequence advances, no lock
    moves, no file is created and no broker is contacted. Calling this twice
    returns the same verdict and leaves the journal exactly as it was.

    PROVENANCE IS CHECKED, NOT ASSUMED, AND THE CHECK IS EXACT-TYPE.
    `JournalSession` is a NamedTuple, so a hand-built one that
    `open_journal_session` would never have returned -- a CREATED origin
    carrying a replay, say -- must not be classified through the
    empty-journal branch. `validate()` is what refuses that, and it is
    called before any field is read.

    WHY `type(...) is` AND NOT `isinstance`. An independent review showed
    what `isinstance` costs here: a SUBCLASS satisfies it, and a subclass is
    free to carry any origin its author likes. Given a genuine session whose
    journal owes reconciliation,

        class Forged(JournalSession): pass
        classify_replay_eligibility(Forged(session.writer, CREATED, None))

    returned SAFE_TO_MUTATE -- `validate()` sees a coherent CREATED session
    and passes, because the object really is internally consistent; it is
    simply not the session that was opened. No factory was called, so no
    amount of guarding the constructors could have caught it. `type(...) is`
    cannot be satisfied by a subclass at all, which closes the entire family
    -- however the substitute type was spelled or bound.

    THE WRITER'S STATE IS DELIBERATELY NOT CONSULTED. Whether the writer is
    READY, POISONED or CLOSED is a different question from whether the
    journal records unfinished business, and it is one the writer answers
    for itself under the same lock as each append. Reading it here would be
    a snapshot that is stale the moment it is taken.

    Args:
        session: An already-open, already-validated `JournalSession`. This
            function neither opens nor closes one.

    Returns:
        ReplayEligibilityVerdict: SAFE_TO_MUTATE with both blocking tuples
        empty, or RECONCILIATION_REQUIRED with the exact identities replay
        reported, each in its own family's tuple.

    Raises:
        TypeError: *session* is not EXACTLY a `JournalSession`. A subclass
            is refused: it can satisfy every structural check while
            carrying an origin the real session never had.
        MutationJournalError: the session's origin and replay disagree, or
            its writer is not a real journal writer.
    """
    if type(session) is not JournalSession:
        raise TypeError(
            f"session must be exactly a JournalSession, got {session!r} of "
            f"type {type(session).__name__}. This gate classifies an "
            f"already-open session; it never obtains one, and a subclass is "
            f"not one -- it can carry any origin its author chose."
        )

    # Refuses a forged session before any field of it is trusted.
    session.validate()

    replay = session.replay
    if replay is None:
        # A CREATED journal, which `validate()` has just confirmed is the
        # only origin allowed to carry no replay. A journal this process
        # just created has no history, so it can owe nothing.
        return ReplayEligibilityVerdict(
            eligibility=ReplayEligibility.SAFE_TO_MUTATE,
            blocking_client_order_ids=(),
            blocking_cancel_ids=(),
            blocking_liquidation_attempt_ids=(),
            blocking_d8_attempt_ids=(),
        )

    # BOTH MUTATION FAMILIES, BECAUSE THE JOURNAL HOLDS BOTH. A submission
    # and a cancellation are different operations with different identities,
    # but "does this journal owe a reconciliation?" is ONE question, and the
    # answer must not depend on which family happens to owe it. Reading only
    # the submissions was how a journal recording an unresolved cancellation
    # could still be classified SAFE_TO_MUTATE -- the exact opposite of what
    # this enum member promises.
    #
    # BOTH READ DIRECTLY, WHICH IS THE POINT. `cancel_reconciliation` was
    # briefly read through `getattr` with an `()` default, for a
    # compatibility case that does not exist: a `ReplayResult` built with
    # the old positional arity ALREADY receives the field from its
    # NamedTuple default, and a `ReplayResult` cannot be pickled at all
    # (one of its fields is a mappingproxy), so there is no older pickle
    # to degrade from. What the default did buy was a fail-OPEN path -- a
    # replay object missing the attribute read as "owes nothing" and the
    # journal was classified SAFE_TO_MUTATE -- while the submission line
    # directly above it fail-CLOSED on exactly the same malformation.
    #
    # An asymmetry like that at a safety boundary is worth more than the
    # convenience of a hand-built test double. Both lines now raise on a
    # replay object that cannot answer the question, and NEITHER is wrapped
    # in a try/except that would put the silent default back.
    blocking_submits = tuple(replay.reconciliation)
    blocking_cancels = tuple(replay.cancel_reconciliation)
    # THE THIRD FAMILY, READ THE SAME WAY: directly, with no default, so a
    # replay object that cannot answer fails closed rather than reading as
    # "owes nothing".
    blocking_liquidations = tuple(replay.liquidation_reconciliation)
    # FULL D8: THE FOURTH FAMILY, read directly, never defaulted. Every
    # durable D8 PREPARED blocks forever, whatever outcome followed it.
    blocking_d8 = tuple(replay.d8_cancel_reconciliation)

    if not blocking_submits and not blocking_cancels \
            and not blocking_liquidations and not blocking_d8:
        return ReplayEligibilityVerdict(
            eligibility=ReplayEligibility.SAFE_TO_MUTATE,
            blocking_client_order_ids=(),
            blocking_cancel_ids=(),
            blocking_liquidation_attempt_ids=(),
            blocking_d8_attempt_ids=(),
        )

    # Passed through verbatim, both of them. Replay decided which identities
    # owe a reconciliation; re-deciding that here would be a second opinion
    # on a question already answered by the layer that read the bytes. The
    # two tuples stay in their own domains so a reader never has to guess
    # which kind of identity it is holding.
    return ReplayEligibilityVerdict(
        eligibility=ReplayEligibility.RECONCILIATION_REQUIRED,
        blocking_client_order_ids=blocking_submits,
        blocking_cancel_ids=blocking_cancels,
        blocking_liquidation_attempt_ids=blocking_liquidations,
        blocking_d8_attempt_ids=blocking_d8,
    )
