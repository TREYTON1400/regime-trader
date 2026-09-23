"""
core/cancel_reconciler.py -- READ-ONLY STARTUP RECOVERY for cancellation debt.

WHAT THIS IS. After a crash, the journal can hold cancellation obligations
whose outcome this process never learned: a `PREPARED` attempt that may or
may not have reached the venue, an `AMBIGUOUS` one whose `DELETE` response
was lost, an `ACKNOWLEDGED` or `REJECTED` one whose request was answered
but whose target was never read back as dead, or an `UNRESOLVED` one an
earlier pass could not settle. Replay
reports them, the gate refuses to start, and until now nothing could ever
clear them -- an ambiguous cancellation bricked every subsequent startup.
This module is the one thing that can: at startup, before any mutation-
capable component exists, it reads each target order EXACTLY ONCE and
appends a resolution only when the venue's own answer earns it.

WHAT THIS IS NOT, and every line below depends on the distinction:

  * NOT a live cancellation retry. No `DELETE` is issued, ever. The
    attempt's fate stays exactly as ambiguous as the journal says it is.
  * NOT automatic authority restoration. Nothing here grants, restores or
    rearms `MutationAuthority`; there is no lease, no permit and no
    boundary. Recovery is a RESTART whose fresh replay either clears or
    does not.
  * NOT the mutation authority. THE FINAL REPLAY GATE IS. This module's
    return value is a bool for logging, and the caller must not branch on
    it for permission -- the only thing that may permit startup to
    continue is a fresh `ReplayEligibility` verdict computed from bytes
    re-read off disk after this pass.

THE EVIDENCE RULE IS POSITIVE-ONLY. `TARGET_RESOLVED` is written when, and
only when, an exact read of the target returns a status this repository
already trusts as final -- `filled`, or one of the dead-terminal statuses.
Everything else leaves the obligation outstanding. In particular ABSENT IS
NOT RESOLUTION: the absence code has not been probed against
`/orders/{id}` in this repository, and "the venue does not know this
order" is not the same fact as "this order can no longer fill". An
unknown, missing or malformed status is not resolution either, for the
same reason -- a status this build cannot classify establishes nothing.

WHY A TERMINAL TARGET DISCHARGES AN UNKNOWN DELETE. The obligation asks
"can this order still create exposure nothing is tracking?", not "did my
DELETE arrive?". Terminality is a property of the TARGET, so it answers
the first question identically in both worlds -- the one where the DELETE
landed and the one where it never left. That is why `PREPARED` may resolve
directly without the DELETE's fate ever becoming known.

OBSERVATION IS DIAGNOSTIC, NEVER AUTHORITY. Each transition carries a
fixed token from the closed `TargetVerdict` vocabulary so an operator can
see WHY a row was written, plus whatever structured fields the lookup
already parsed. Nothing may parse that token back: the only statement
about whether a cancellation is discharged is `CancelJournalState`, as
reconstructed by replay.

ONE PASS PER STARTUP, ENFORCED BY THE CALLER. This function performs
exactly one exact read per blocking obligation and returns. It contains no
loop over attempts, no poll and no sleep; the next reconciliation attempt
is the next process start.
"""
from __future__ import annotations

import datetime as _datetime
import logging
from enum import Enum
from typing import Any

from core.alpaca_client import OrderLookupOutcome
from core.mutation_journal_record import (
    SEQ_UNASSIGNED,
    CancelJournalState,
    CancelTransitionRecord,
    Observation,
)
# THE TERMINAL TAXONOMY IS IMPORTED, NEVER RESTATED. One set of statuses
# decides "this order is dead" for the whole repository. Copying the two
# frozensets here would create a second terminality policy free to drift
# from the one the protected cancellation already uses, and a drift in
# THIS direction -- resolving an obligation the other layer would still
# consider live -- discharges a debt that is genuinely outstanding.
#
# `_CANCELLED_STATUSES` IS DELIBERATELY NOT IMPORTED. It is the wider set
# that tells `_poll_for_fill` when to stop waiting, so it includes
# `pending_cancel`, `pending_replace`, `replaced` and `suspended` -- none
# of which is dead. An order in `pending_cancel` can still fill.
from core.order_executor import _FILLED_STATUSES, _TERMINAL_DEAD_STATUSES

logger = logging.getLogger(__name__)

__all__ = [
    "TargetVerdict",
    "classify_target",
    "reconcile_cancellation_debt",
]


#: Venue statuses this build RECOGNISES as still-alive-or-undecided.
#:
#: ENUMERATED RATHER THAN DERIVED AS "everything else", because the two
#: answers differ exactly where it matters. A status this build has never
#: seen is not evidence that the order is live; it is evidence of nothing,
#: and the two must not collapse into one verdict. Keeping the live set
#: closed is what lets an unrecognised string fall through to
#: `UNRESOLVED_UNKNOWN_STATUS` instead of being read as a known live
#: order -- both leave the obligation outstanding today, but only one of
#: them says so honestly in the journal, and a future slice that treats
#: "known live" as grounds for any action must not inherit the other.
#:
#: `stopped` and `done_for_day` are here, not in the dead set: Alpaca
#: documents a `stopped` order as guaranteed a trade that has not yet
#: occurred, and a `done_for_day` one as receiving updates again on the next
#: trading day. Neither proves the target can no longer fill.
_KNOWN_LIVE_STATUSES = frozenset({
    "new",
    "accepted",
    "partially_filled",
    "pending_cancel",
    "pending_replace",
    "replaced",
    "suspended",
    "stopped",
    "done_for_day",
})


class TargetVerdict(Enum):
    """
    What one exact read established about one cancellation's target.

    SEVEN MEMBERS, AND ONLY THE FIRST TWO DISCHARGE ANYTHING. The five
    `UNRESOLVED_*` members are not one value because an operator reading
    the journal after a refused startup needs to know WHICH kind of
    nothing was established -- "the order is still working" and "the read
    timed out" call for different actions, and collapsing them would make
    the durable evidence useless at exactly the moment it is consulted.

    THE VALUES ARE THE `Observation.note` VOCABULARY. It is closed, fixed
    and short, which is what keeps unbounded broker text out of a durable
    record. Nothing parses it back -- see the module docstring.
    """

    #: The target filled. It cannot fill again; the obligation is
    #: discharged. Says nothing about whether the DELETE ever landed.
    RESOLVED_FILLED = "resolved_filled"
    #: The target reached a trusted dead-terminal status. Also discharged,
    #: and also silent about the DELETE -- the order may have died for a
    #: reason entirely unrelated to this cancellation.
    RESOLVED_DEAD = "resolved_dead"
    #: FOUND, with a status this build recognises as not-yet-dead.
    UNRESOLVED_LIVE = "unresolved_live"
    #: The venue reported the order absent. NOT resolution: see the module
    #: docstring on why 404 is not terminality.
    UNRESOLVED_ABSENT = "unresolved_absent"
    #: The read did not establish anything -- 5xx, timeout, reset, a
    #: rate-limited call, or an answer about a different order.
    UNRESOLVED_INCONCLUSIVE = "unresolved_inconclusive"
    #: The request cannot succeed as issued, and says nothing about
    #: whether the order exists.
    UNRESOLVED_PERMANENT_FAILURE = "unresolved_permanent_failure"
    #: FOUND, but the status is missing, empty, non-string or a value this
    #: build does not know. Establishes nothing.
    UNRESOLVED_UNKNOWN_STATUS = "unresolved_unknown_status"


#: The only two verdicts that may write `TARGET_RESOLVED`.
_RESOLVING = frozenset({TargetVerdict.RESOLVED_FILLED,
                        TargetVerdict.RESOLVED_DEAD})


def classify_target(result: Any) -> TargetVerdict:
    """
    Read one lookup result and say what it established. PURE.

    No network, no journal, no logging, no authority and no lease: this is
    a total function from an observation to a verdict, which is what makes
    the whole decision table testable without a broker or a file.

    FAILS CLOSED ON EVERY AXIS. An outcome this build does not recognise
    yields `UNRESOLVED_INCONCLUSIVE` rather than falling through to a
    resolving default -- a new `OrderLookupOutcome` member must not be
    able to discharge an obligation by arriving.

    Args:
        result: a `BrokerOrderLookupResult`. Read defensively so a
            malformed order dict degrades to a verdict rather than
            raising into the middle of a reconciliation pass.

    Returns:
        TargetVerdict: exactly one member.
    """
    outcome = getattr(result, "outcome", None)

    if outcome is OrderLookupOutcome.FOUND:
        order = getattr(result, "order", None)
        raw = order.get("status") if isinstance(order, dict) else None
        # The client shapes the order through `_order_to_dict`, so the
        # status arrives as a plain value; `.value` is still unwrapped
        # first because an enum would otherwise stringify as its repr.
        raw = getattr(raw, "value", raw)
        status = raw.lower() if isinstance(raw, str) else ""
        if status in _FILLED_STATUSES:
            return TargetVerdict.RESOLVED_FILLED
        if status in _TERMINAL_DEAD_STATUSES:
            return TargetVerdict.RESOLVED_DEAD
        if status in _KNOWN_LIVE_STATUSES:
            return TargetVerdict.UNRESOLVED_LIVE
        # Missing, empty, non-string, or a value this build has never
        # seen. NOT read as live, and never as resolved.
        return TargetVerdict.UNRESOLVED_UNKNOWN_STATUS

    if outcome is OrderLookupOutcome.ABSENT:
        return TargetVerdict.UNRESOLVED_ABSENT
    if outcome is OrderLookupOutcome.PERMANENT_FAILURE:
        return TargetVerdict.UNRESOLVED_PERMANENT_FAILURE
    # INCONCLUSIVE, and anything unrecognised.
    return TargetVerdict.UNRESOLVED_INCONCLUSIVE


def _observation(result: Any, verdict: TargetVerdict) -> Observation:
    """
    Bounded diagnostics for one transition.

    STRUCTURED FIELDS ONLY, and the note is a fixed token from a closed
    vocabulary rather than anything the venue said. `result.detail` is
    deliberately NOT carried: it is already a fixed token, but it is the
    CLIENT's vocabulary, and mixing two closed vocabularies in one field
    makes neither one closed. A raw body, an exception message or a
    rendering of the order dict could all carry unbounded broker text into
    a durable record, which is the one thing `Observation` exists to
    prevent.
    """
    return Observation(
        http_status=getattr(result, "http_status", None),
        broker_code=getattr(result, "broker_code", None),
        # Class NAME only -- the client's own contract, never a message.
        exception_type=getattr(result, "exception_type", None),
        note=verdict.value,
    )


def reconcile_cancellation_debt(*, replay, writer, client) -> bool:
    """
    One read-only reconciliation pass over this journal's cancel debt.

    THE THREE ARGUMENTS ARE THE WHOLE SURFACE, and the omissions are the
    contract. A `MutationRuntime` is NOT taken, although the caller holds
    one: it carries a `CancelBoundary`, a `SubmissionBoundary` and a
    permit registry this function must never touch, and accepting it would
    make "performs no mutation" a discipline rather than a fact about the
    signature.

    ORDER IS REPLAY'S, NOT THIS FUNCTION'S. The blocking tuple is already
    the deterministic sorted list of obligations, computed by replay from
    its own authoritative explicit set of reconciliation states. This
    module neither imports that set nor re-derives it from the transition
    graph -- the two happen to coincide under the current graph, which is
    exactly why deriving it would be a defect no test could see.

    EVERY OBLIGATION IS ATTEMPTED, and one stuck target does not prevent
    discharging the others. The gate decides globally afterwards.

    A FAILED APPEND ABORTS THE PASS. If the venue said "terminal" and the
    journal would not record it, the journal's integrity is in question,
    and continuing to write to it -- or continuing to start -- on that
    basis is the inversion write-before-send exists to prevent. The
    exception propagates and later ids are not attempted.

    Args:
        replay: the `ReplayResult` this startup reconstructed.
        writer: the `MutationJournalWriter` that owns the append position
            and holds the journal's exclusive `flock`.
        client: an `AlpacaClient`. Exactly one method is ever called on
            it, `lookup_order_by_broker_order_id`.

    Returns:
        bool: whether any transition was durably appended. DIAGNOSTIC
        ONLY -- this is not permission to mutate, and the caller must not
        branch on it to authorise startup.

    Raises:
        RuntimeError: an obligation names another account or mode, or a
            state that cannot legally be reconciled. Raised BEFORE any
            broker read for that obligation.
    """
    blocking = tuple(replay.cancel_reconciliation)
    if not blocking:
        # NO DEBT, NO NETWORK. A clean journal must not pay a broker
        # round-trip, and startup timing must be unchanged for it.
        return False

    logger.warning(
        "Cancellation reconciliation: %d outstanding obligation(s); "
        "read-only recovery, no cancellation will be re-sent.",
        len(blocking))

    wrote = False
    resolved = 0
    for cancel_id in blocking:
        current = replay.cancel_states[cancel_id]

        # -- provenance, BEFORE the network -------------------------------
        #
        # DEFENCE IN DEPTH, NOT A REDUNDANT CHECK. Bootstrap derives the
        # account and mode from the client, the session refuses a header
        # that disagrees, and replay cross-checks each record against that
        # header. What none of them covers is a folded obligation whose
        # own provenance disagrees with the header it was folded under,
        # and the consequence of being wrong here is a read -- and then a
        # journal row -- about an order at another account or in another
        # mode. Nothing is repaired; a mismatch is refused.
        if current.account_fingerprint != replay.account_fingerprint:
            raise RuntimeError(
                f"cancellation {cancel_id!r} was prepared under account "
                f"fingerprint {current.account_fingerprint!r}, but this "
                f"journal replayed under {replay.account_fingerprint!r}. "
                f"Refusing to read an order for another account.")
        if current.mode != replay.mode.value:
            raise RuntimeError(
                f"cancellation {cancel_id!r} was prepared in "
                f"{current.mode!r} mode, but this journal replayed as "
                f"{replay.mode.value!r}. Refusing to read across modes.")

        # A state replay does not hold open cannot be reconciled, and an
        # id that arrives here in one means the object is inconsistent.
        # Fail closed rather than widening the slice by accident.
        if current.state not in (CancelJournalState.PREPARED,
                                 CancelJournalState.ACKNOWLEDGED,
                                 CancelJournalState.REJECTED,
                                 CancelJournalState.AMBIGUOUS,
                                 CancelJournalState.UNRESOLVED):
            raise RuntimeError(
                f"cancellation {cancel_id!r} is {current.state.value} and "
                f"is not a reconcilable obligation, yet replay reported it "
                f"as blocking. Refusing to act on an inconsistent replay.")

        # -- the one broker operation, exactly once -----------------------
        result = client.lookup_order_by_broker_order_id(
            current.target_broker_order_id)
        verdict = classify_target(result)

        if verdict in _RESOLVING:
            next_state = CancelJournalState.TARGET_RESOLVED
        elif current.state is CancelJournalState.UNRESOLVED:
            # NO SELF-LOOP, AND NO ERROR. A later pass that establishes
            # nothing has nothing legal to say: `UNRESOLVED` is already
            # what the journal records and already blocks. Writing a row
            # to announce no progress would be noise the graph correctly
            # refuses. This is a valid outcome, not a failure.
            logger.warning(
                "  cancel %s: %s -- still outstanding, nothing to record",
                cancel_id, verdict.value)
            continue
        else:
            next_state = CancelJournalState.UNRESOLVED

        # -- the append ---------------------------------------------------
        #
        # `prev_state` IS THE REPLAYED CURRENT STATE, never an assumption
        # and never a value carried over from an earlier iteration. The
        # writer independently refuses a record whose `prev_state` is not
        # the state it holds, which is what makes a stale or forged claim
        # fail before a byte is written rather than after.
        writer.append_cancel_transition_at_next_seq(CancelTransitionRecord(
            journal_schema=replay.journal_schema,
            cancel_id=cancel_id,
            target_broker_order_id=current.target_broker_order_id,
            seq=SEQ_UNASSIGNED,
            prev_state=current.state,
            state=next_state,
            transition_at=_datetime.datetime.now(_datetime.timezone.utc),
            last_observation=_observation(result, verdict),
        ))
        wrote = True
        if next_state is CancelJournalState.TARGET_RESOLVED:
            resolved += 1
        logger.warning("  cancel %s: %s -> %s (%s)", cancel_id,
                       current.state.value, next_state.value, verdict.value)

    logger.warning(
        "Cancellation reconciliation complete: %d of %d discharged. The "
        "replay gate, not this pass, decides whether startup continues.",
        resolved, len(blocking))
    return wrote
