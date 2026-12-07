"""
mutation_journal_record.py

Semantic record model for the mutation journal (audit F17-3a).

WHAT THIS OWNS. One question: what does a journal record MEAN? The record
shapes, the journal state set, which state transitions are legal, and the
pure translation between those objects and JSON-compatible primitives. It is
PURE -- no filesystem, no broker, no clock, no threads, no environment, no
mutable global state -- and at F17-3a it is UNUSED BY PRODUCTION.

WHAT THIS DOES NOT OWN, AND MUST NOT BE READ AS CLAIMING.

  * DURABILITY. Nothing here writes anything, so nothing here is durable,
    fsynced or persisted. A record built by this module exists only in
    memory. The write path, its `fsync` contract and its failure semantics
    are F17-3b's, and the word "durable" is deliberately absent from every
    guarantee below.
  * REPLAY AND INTEGRITY VERIFICATION OF A WHOLE JOURNAL. This module
    validates ONE record, or ONE transition against ONE prior state. Reading
    a file, ordering its records, detecting a gap in the middle of it and
    classifying tail damage are F17-3c's.
  * RECONCILIATION. Nothing here contacts Alpaca or interprets broker
    evidence. It only records what evidence class a transition CLAIMS.
  * ORDINAL, SEQ AND IDENTITY ALLOCATION. The caller supplies every one.

THE TWO SCHEMAS ARE INDEPENDENT, AND CONFLATING THEM WOULD BE A DEFECT.

  * `JOURNAL_SCHEMA` governs the LOCAL RECORD REPRESENTATION -- which fields
    exist and how they are spelled in JSON.
  * `CLIENT_ORDER_ID_SCHEMA` (F17-2, currently "rt1") governs the BROKER
    CORRELATION IDENTITY -- the encoded `client_order_id` string.

Changing one does not change the other. Adding a diagnostic field to a
record must not imply that identities submitted to the broker changed;
re-spelling an identity must not imply every stored record is unreadable.
Both are recorded on every record so a reader can tell which pair it holds.
No migration machinery is built here: an unknown or newer `JOURNAL_SCHEMA`
is simply invalid input and fails closed.

PREPARED IS THE STATE THAT MATTERS. `PREPARED` means:

    this intent MAY OR MAY NOT have been submitted to the broker, and local
    state alone CANNOT decide which.

That is not a resumable state. After a restart it is a RECONCILIATION
OBLIGATION, and it must never be read as licence to submit again -- the
whole reason the identity is recorded before submission is that a lost
response leaves exactly this ambiguity, and the recorded
`client_order_id` is the only handle on it.

PREPARED HAS TWO READINGS, AND ONLY ONE OF THEM IS DURABLE. This is the
subtlety a future caller is most likely to get wrong.

  * IN THE WRITING PROCESS, between durably recording PREPARED and sending
    the request, that process holds ADDITIONAL IN-MEMORY KNOWLEDGE: "this
    request has not been sent yet." That knowledge licenses exactly one
    submit attempt.
  * AFTER A RESTART, the byte-identical record carries NONE of that. It
    means only "may or may not have been submitted."

The distinction is process-local control flow, NOT a durable fact, and it is
deliberately not encoded -- which is also why no SUBMITTING state exists
(see `JournalState`). The consequence is a hard rule:

    NO code may infer permission to submit merely from reading PREPARED
    out of the journal.

F17-5 must carry first-submit permission as process-local control flow, in
the same call that wrote the record. A replayed PREPARED is evidence of an
obligation to reconcile, never of a right to send.

NOT AN IDEMPOTENCY CLAIM. Alpaca's duplicate-`client_order_id` semantics are
UNDOCUMENTED and were deliberately not tested during the F17 paper probe.
Nothing here makes resubmission safe.

CALLER OBLIGATIONS CARRIED FORWARD FROM THE F17-2 REVIEW, documented here
because this is the last step before wiring, and enforced at F17-5:

  * REBALANCE. Future wiring MUST mint a fresh `trade_id` per rebalance
    batch. Leg ordinals restart per batch, so a reused batch `trade_id`
    would alias leg 1 of one batch onto leg 1 of another. This module can
    only partly detect that -- two PREPARED records sharing a
    `client_order_id` but disagreeing on immutable fields are a conflict
    (`prepared_records_conflict`) -- and an exactly identical replay is
    indistinguishable from a duplicate here.
  * BRACKET. The identity covers the bracket PARENT this application
    submits. Venue-created take-profit and stop-loss child legs receive no
    application intent identity, so one PREPARED record with
    `IntentKind.BRACKET` accounts for ONE broker order, not three.

A BRACKET RECORD IS NOT A FULL REQUEST RECONSTRUCTION. `submit_bracket_order`
sends `order_class=OrderClass.BRACKET`, `take_profit=TakeProfitRequest(...)`
and `stop_loss=StopLossRequest(...)` alongside the parent's own fields. NONE
of those is captured here: there is no durable `order_class` field, no
take-profit parameters, no stop-loss parameters, and no identity for the
venue-created children. A PREPARED record therefore does NOT reproduce the
complete Alpaca bracket request, byte-for-byte or otherwise.

That is acceptable for F17's purpose, and only for that purpose: these
records exist to CORRELATE an ambiguous submission and to detect conflicting
reuse of an identity, and F17 never automatically resubmits from a journal
record, so nothing needs to rebuild the request. If a future behaviour ever
requires exact request reconstruction -- replay, an audit export, a
venue dispute -- the journal schema must evolve DELIBERATELY, with a
`JOURNAL_SCHEMA` bump, rather than by quietly widening this record.
"""
from __future__ import annotations

import datetime as _datetime
import math
import uuid as _uuid
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, Optional, Tuple

from core.journal_identity import JournalMode
from core.order_intent import (
    CLIENT_ORDER_ID_SCHEMA,
    IntentKind,
    OrderIntent,
    encode_client_order_id,
    new_intent,
)

__all__ = [
    "JournalRecordError",
    "JOURNAL_SCHEMA",
    "SEQ_UNASSIGNED",
    "JournalState",
    "JournalSide",
    "JournalOrderType",
    "JournalTimeInForce",
    "JournalMode",
    "LEGAL_TRANSITIONS",
    "TERMINAL_STATES",
    "RECONCILIATION_STATES",
    "TRANSITION_EVIDENCE",
    "MAX_OBSERVATION_TEXT",
    "PREPARED_KEYS",
    "TRANSITION_KEYS",
    "OBSERVATION_KEYS",
    "Observation",
    "PreparedRecord",
    "TransitionRecord",
    "JournalHeader",
    "new_prepared_record",
    "new_transition_record",
    "verify_prepared_identity",
    "is_terminal",
    "requires_reconciliation",
    "legal_transitions",
    "serialize_prepared",
    "deserialize_prepared",
    "serialize_transition",
    "deserialize_transition",
    "transitions_are_identical",
    "transitions_conflict",
    "prepared_records_conflict",
    # -- cancel durable record primitive (F17) ------------------------------
    "CancelJournalState",
    "CANCEL_LEGAL_TRANSITIONS",
    "CANCEL_PREPARED_KEYS",
    "CANCEL_TRANSITION_KEYS",
    "CancelPreparedRecord",
    "CancelTransitionRecord",
    "cancel_legal_transitions",
    "serialize_cancel_prepared",
    "deserialize_cancel_prepared",
    "serialize_cancel_transition",
    "deserialize_cancel_transition",
    # -- risk-baseline durable record (circuit-breaker L0) -------------------
    "RiskBaselineKind",
    "RiskBaselineOrigin",
    "RISK_BASELINE_KEYS",
    "RiskBaselineRecord",
    "RiskBaselineState",
    "EMPTY_RISK_BASELINES",
    "iso_week_key",
    "risk_baseline_successor_error",
    "apply_risk_baseline",
    "serialize_risk_baseline",
    "deserialize_risk_baseline",
    # -- accepted risk trip: the durable halt (circuit-breaker L2-B) ---------
    "RiskTripStatus",
    "RISK_TRIP_ACCEPTED_KEYS",
    "RiskTripAcceptedRecord",
    "risk_trip_key_material",
    "risk_trip_successor_error",
    "serialize_risk_trip_accepted",
    "deserialize_risk_trip_accepted",
    # -- durable liquidation intent (circuit-breaker L2-D1) ------------------
    "LiquidationOperation",
    "LIQUIDATION_PREPARED_KEYS",
    "LiquidationPreparedRecord",
    "liquidation_attempt_key_material",
    "liquidation_prepared_error",
    "serialize_liquidation_prepared",
    "deserialize_liquidation_prepared",
    # -- liquidation outcome (circuit-breaker L2-D2A) -----------------------
    "LiquidationOutcomeState",
    "LiquidationPositionResult",
    "LiquidationMalformation",
    "MAX_LIQUIDATION_OBSERVATIONS",
    "MAX_LIQUIDATION_SYMBOL_TEXT",
    "LIQUIDATION_OUTCOME_KEYS",
    "LIQUIDATION_OBSERVATION_KEYS",
    "LiquidationPositionObservation",
    "LIQUIDATION_EVIDENCE_KEYS",
    "LiquidationEvidence",
    "LiquidationOutcomeRecord",
    "liquidation_outcome_error",
    "serialize_liquidation_outcome",
    "deserialize_liquidation_outcome",
    # -- liquidation recovery observation (circuit-breaker L2-R1) ------------
    "LiquidationLookupDisposition",
    "LiquidationOrderStatus",
    "LIQUIDATION_RECOVERY_KEYS",
    "LiquidationRecoveryObservationRecord",
    "liquidation_recovery_error",
    "apply_liquidation_recovery",
    "serialize_liquidation_recovery",
    "deserialize_liquidation_recovery",
    # -- submission recovery observation (F17 Slice D) -----------------------
    "SubmissionObservationKind",
    "SubmissionOrderStatus",
    "OwnershipSource",
    "SUBMISSION_MISMATCH_FIELDS",
    "SUBMISSION_OBSERVATION_KEYS",
    "SUBMISSION_EVIDENCE_KEYS",
    "SUBMISSION_HTTP_STATUS_MIN",
    "SUBMISSION_HTTP_STATUS_MAX",
    "SUBMISSION_BROKER_CODE_MIN",
    "SUBMISSION_BROKER_CODE_MAX",
    "MAX_SUBMISSION_OBSERVATION_SEQ",
    "MAX_SUBMISSION_OBSERVATION_FRAME_BYTES",
    "MAX_SUBMISSION_OBSERVED_AT_TEXT",
    "SubmissionLookupEvidence",
    "SubmissionRecoveryObservationRecord",
    "SubmissionObservationState",
    "EMPTY_SUBMISSION_OBSERVATIONS",
    "submission_observation_error",
    "broker_ownership_error",
    "apply_submission_observation",
    "serialize_submission_observation",
    "deserialize_submission_observation",
    # -- submission determination (F17 S1 Stage 1; check-only) ---------------
    "SubmissionDeterminationReason",
    "S1_INSUFFICIENT_REASONS",
    "DeterminationSuitability",
    "DeterminationStaleReason",
    "S1_DEAD_STATUSES",
    "S1_ORDER_CLASSES",
    "S1_DETERMINATION_POLICY_ID",
    "MAX_S1_REFERENCING_CANCEL_IDS",
    "MAX_SUBMISSION_DETERMINATION_FRAME_BYTES",
    "SUBMISSION_DETERMINATION_KEYS",
    "SubmissionDeterminationRecord",
    "SubmissionDeterminationState",
    "EMPTY_SUBMISSION_DETERMINATIONS",
    "liquidation_created_order_ids",
    "liquidation_sweep_present",
    "referencing_cancel_ids",
    "submission_determination_error",
    "apply_submission_determination",
    "determination_suitability",
    "serialize_submission_determination",
    "deserialize_submission_determination",
    "PROCESS_EPOCH_OPENED_RECORD_TYPE",
    "D8_PASS_OPENED_RECORD_TYPE",
    "D8_PASS_NOT_RUN_RECORD_TYPE",
    "D8_TARGET_ADMITTED_RECORD_TYPE",
    "D8_TARGET_SKIP_RECORD_TYPE",
    "D8_CANCEL_PREPARED_RECORD_TYPE",
    "D8_CANCEL_TRANSITION_RECORD_TYPE",
    "D8_PASS_CLOSED_RECORD_TYPE",
    "D8_RECORD_TYPES",
    "D8_MAX_TARGETS",
    "PROCESS_EPOCH_OPENED_KEYS",
    "D8_PASS_OPENED_KEYS",
    "D8_PASS_NOT_RUN_KEYS",
    "D8_TARGET_ADMITTED_KEYS",
    "D8_TARGET_SKIP_KEYS",
    "D8_CANCEL_PREPARED_KEYS",
    "D8_CANCEL_TRANSITION_KEYS",
    "D8_PASS_CLOSED_KEYS",
    "D8NotRunReason",
    "D8SkipDisposition",
    "D8CancelState",
    "D8CloseResult",
    "D8CloseReason",
    "D8_LEGAL_TRANSITIONS",
    "D8_ADMITTED_SKIPS",
    "D8_NOT_ADMITTED_SKIPS",
    "D8_COMPLETE_SKIPS",
    "D8_COMPLETE_STATES",
    "ProcessEpochOpenedRecord",
    "D8PassOpenedRecord",
    "D8PassNotRunRecord",
    "D8TargetAdmittedRecord",
    "D8TargetSkipRecord",
    "D8CancelPreparedRecord",
    "D8CancelTransitionRecord",
    "D8PassClosedRecord",
    "serialize_process_epoch_opened",
    "deserialize_process_epoch_opened",
    "serialize_d8_pass_opened",
    "deserialize_d8_pass_opened",
    "serialize_d8_pass_not_run",
    "deserialize_d8_pass_not_run",
    "serialize_d8_target_admitted",
    "deserialize_d8_target_admitted",
    "serialize_d8_target_skip",
    "deserialize_d8_target_skip",
    "serialize_d8_cancel_prepared",
    "deserialize_d8_cancel_prepared",
    "serialize_d8_cancel_transition",
    "deserialize_d8_cancel_transition",
    "serialize_d8_pass_closed",
    "deserialize_d8_pass_closed",
    "D8_SERIALIZERS",
    "D8_DESERIALIZERS",
    "D8Target",
    "D8Inventory",
    "D8TargetState",
    "D8OperationState",
    "D8JournalState",
    "EMPTY_D8_STATE",
    "D8OwnershipContext",
    "d8_conflict_targets",
    "d8_inventory",
    "d8_record_error",
    "apply_d8_record",
    "d8_blocking_attempt_ids",
    "d8_epochs_without_activity",
]


class JournalRecordError(ValueError):
    """
    A journal record could not be formed from, or read back from, the given
    inputs.

    Subclasses ValueError so it reads as the input fault it is.

    Raised for every invalid construction, every illegal transition and every
    integrity mismatch. There is deliberately no "returned verdict" variant:
    a malformed record is not a policy outcome a caller can act on, and
    continuing with a degraded record would defeat the purpose of keeping
    one. Corruption is detected, never repaired.
    """


#: Version of the LOCAL RECORD REPRESENTATION. Independent of
#: `CLIENT_ORDER_ID_SCHEMA` -- see the module docstring. An int rather than a
#: string because it versions a wire format this application owns entirely,
#: unlike the identity schema whose prefix appears inside a broker-visible
#: string.
JOURNAL_SCHEMA: int = 1

#: The `seq` a record carries before the journal has assigned it one.
#:
#: WHY A RECORD MAY EXIST WITHOUT A SEQUENCE AT ALL. A caller has to build a
#: PREPARED record before it is durable, because the record is what DERIVES
#: `client_order_id`, and that identity must reach the broker request before
#: anything is written. But the journal sequence is the writer's to hand out,
#: under the lock that orders every append -- a caller that reads it first and
#: writes later is describing a journal that may already have moved on.
#:
#: SELF-DEFENDING, AND THAT IS THE WHOLE POINT OF THE VALUE. `1` is positive,
#: so a record carrying it passes structural validation and can be built and
#: drift-checked normally. It is also below `FIRST_RECORD_SEQ`, which is the
#: lowest sequence any appendable record can ever take, so it can NEVER equal
#: a live journal's next sequence. A placeholder record handed by mistake to
#: one of the exact-sequence append primitives is therefore refused by the
#: existing divergence check rather than quietly accepted on a fresh journal.
#: The placeholder cannot be mistaken for authoritative sequence state,
#: because using it as such always raises.
#:
#: This constant is a CALLER-SIDE marker. The writer never branches on it:
#: its atomic append methods replace whatever sequence arrives, so there is
#: no value a caller can pass that the writer would treat as special.
SEQ_UNASSIGNED: int = 1

#: Ceiling on any free-text diagnostic field. Not a venue rule and not
#: ratified policy: it is a defensive implementation ceiling, chosen so a
#: journal cannot be inflated by an unbounded broker message and so a raw
#: response body cannot be smuggled into a diagnostic field. Over-long text
#: is REFUSED rather than truncated, because truncating is a silent
#: coercion and the caller should decide what to summarise.
MAX_OBSERVATION_TEXT: int = 200

# ---------------------------------------------------------------------------
# Allowed key sets -- the strict deserialization contract
# ---------------------------------------------------------------------------

# EXACT key sets, not minimums. Deserialization refuses a stored object
# carrying any key not listed, as well as any object missing one.
#
# UNKNOWN KEYS ARE REFUSED, NOT IGNORED, and the reason is specific rather
# than tidiness. Silently dropping an unrecognised key means a record can
# carry an authoritative-looking field -- a stray `broker_order_id` or
# `state` on a PREPARED object, a second `qty` -- that a reader believes is
# in force while this module discards it. That is a silent divergence
# between what the file says and what the application believes, which is the
# one failure class this journal exists to make impossible. It is also the
# only place the module previously departed from "corruption is detected,
# never repaired".
#
# The cost is that a record written by a NEWER build, carrying a field this
# build does not know, fails to load. That is intended: the `journal_schema`
# gate already refuses such a record, and a lenient key policy would let a
# newer record through the schema gate's intent by the back door.
#
# Duplicate keys WITHIN one JSON object are NOT visible here -- `json.loads`
# keeps the last and this module never sees the text. That remains a storage
# parser concern for F17-3b/3c.
PREPARED_KEYS: frozenset = frozenset({
    "journal_schema", "id_schema", "record_type", "client_order_id",
    "trade_id", "kind", "ordinal", "symbol", "side", "order_type",
    "time_in_force", "created_at", "seq", "qty", "notional", "limit_price",
})

TRANSITION_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "client_order_id", "seq", "prev_state",
    "state", "transition_at", "broker_order_id", "last_observation",
})

OBSERVATION_KEYS: frozenset = frozenset({
    "http_status", "broker_code", "exception_type", "note",
})


class JournalState(Enum):
    """
    The state of one broker-order intent, as recorded locally.

    Seven states. Three candidates from the F17-3 design review were
    deliberately NOT adopted, and the reasons are part of the contract:

      * SUBMITTING cannot be written at the moment it would be true.
        Recording it before the HTTP call costs a second write and leaves
        the identical crash window; recording it after is meaningless.
        `PREPARED` already carries "may have been sent", which is the honest
        reading of that window.
      * RECONCILED is a transition QUALIFIER, not a state. Every outcome of
        reconciliation is one of ACKNOWLEDGED / LOOKUP_REPORTED_ABSENT /
        UNRESOLVED, and a separate RECONCILED would be ambiguous about
        which.
      * TERMINAL is a PROPERTY of states, not a state -- see
        `TERMINAL_STATES`. Making it a member would lose which terminal
        outcome occurred.
    """

    #: Identity and order parameters recorded; submission NOT established.
    #: MAY OR MAY NOT have reached the broker. Local state cannot decide.
    #: On restart this is a reconciliation obligation, NEVER a licence to
    #: resubmit.
    PREPARED = "prepared"

    #: The broker returned an order object whose client_order_id matched.
    #: A broker order exists and its id is known. Its DISPOSITION -- fills,
    #: timeout, cancellation, partial fills -- belongs to R2-B3a, not here.
    ACKNOWLEDGED = "acknowledged"

    #: The venue definitively refused the request, so it was never applied
    #: (F15's permanent statuses: 400, 401, 403, 422). No broker order
    #: exists under this identity and none ever will.
    REJECTED = "rejected"

    #: An ambiguous outcome was OBSERVED by the submitting process -- 5xx,
    #: 409, a timeout, a reset. The request may or may not have been
    #: applied. Distinct from PREPARED, which is the same uncertainty with
    #: NO observation at all because the process died.
    AMBIGUOUS = "ambiguous"

    #: A broker lookup for this exact client_order_id returned the
    #: established absence response -- HTTP 404 with Alpaca code 40410000 --
    #: AT THAT OBSERVATION.
    #:
    #: THE NAME IS THE CONTRACT, AND IT IS DELIBERATELY NARROW. This state
    #: records what a lookup REPORTED, not what is true. It does NOT mean:
    #:
    #:   * the order never existed;
    #:   * the order cannot exist now;
    #:   * the venue guarantees that lookup was strongly consistent;
    #:   * a replacement submission is safe.
    #:
    #: NON-RESUBMITTABLE, BUT NOT TERMINAL -- two different properties that
    #: an earlier revision wrongly collapsed into one. Terminality was used
    #: as the mechanism to prevent resubmission, which also made the state
    #: unfalsifiable: a later positive lookup could not be recorded. That is
    #: reachable in this repository, not hypothetical -- see the GTC orphan
    #: risk documented in `OrderExecutor._time_in_force_for`, where a crypto
    #: order can rest at the venue indefinitely after a crash while startup
    #: sweeps nothing. Absence is now correctable by strictly stronger
    #: evidence; refusal to resubmit lives in this docstring and in F17-5,
    #: never in the shape of the graph.
    LOOKUP_REPORTED_ABSENT = "lookup_reported_absent"

    #: Reconciliation was attempted and did not establish an outcome -- a
    #: malformed 404, a 5xx or a timeout on the LOOKUP, an unparseable body.
    #: Not terminal: later evidence may still settle it.
    UNRESOLVED = "unresolved"

    #: An acknowledged broker order reached a broker-terminal status. The
    #: intent is finished and archivable.
    CLOSED = "closed"


class JournalSide(Enum):
    """
    Order side.

    Values match the repository's existing spelling (`OrderSideLocal` and
    `OrderSide` in `core/order_executor.py` both use "buy"/"sell", and
    `OrderRecord.side` holds those strings), so a journal line and an order
    log line read the same.
    """

    BUY = "buy"
    SELL = "sell"


class JournalOrderType(Enum):
    """
    The order type as SENT TO THE VENUE.

    Only the two Alpaca request types this application constructs.
    Deliberately NOT modelled: `OrderRecord.order_type` also carries the
    repository-local labels "bracket" and "limit_retry". Those describe
    WHICH APPLICATION PATH produced the order, which `IntentKind` already
    records -- carrying them here too would create two authorities for the
    same fact and let them disagree. A bracket parent is a LIMIT order whose
    intent kind is BRACKET; a bounded retry is a LIMIT order whose intent
    kind is BOUNDED_BUY_RETRY.
    """

    MARKET = "market"
    LIMIT = "limit"


class JournalTimeInForce(Enum):
    """
    Time in force, using Alpaca's own wire values.

    Only the two values this application can produce.
    `OrderExecutor._time_in_force_for` is the single source of every
    time-in-force literal in the repository (enforced by
    `tests/test_time_in_force.py`) and returns GTC for crypto, DAY for
    equity.

    Alpaca additionally defines opg, cls, ioc and fok. They are NOT modelled
    here on purpose: an unmodelled value fails closed and forces a
    deliberate addition, which is safer than accepting a time-in-force this
    application has never been designed to reconcile.
    """

    DAY = "day"
    GTC = "gtc"


#: `JournalMode` is defined in the standard-library-only leaf
#: `core.journal_identity` (F12 S3) and re-exported here as the SAME object,
#: so `from core.mutation_journal_record import JournalMode` is unchanged and
#: every `_require_member` / `_enum_from_value` identity check still holds.
#: Imported at the top of this module.


# ---------------------------------------------------------------------------
# Transition model
# ---------------------------------------------------------------------------

#: The complete legal transition graph. Absence from this table is not an
#: oversight: an edge that is not listed FAILS LOUDLY.
#:
#: Terminal states map to an empty frozenset, so "terminal" and "has no
#: outgoing edges" are the same fact rather than two facts that could drift.
LEGAL_TRANSITIONS: "Mapping[JournalState, frozenset]" = {
    JournalState.PREPARED: frozenset({
        JournalState.ACKNOWLEDGED,
        JournalState.REJECTED,
        JournalState.AMBIGUOUS,
        # REQUIRED FOR RESTART RECONCILIATION, and this was not obvious.
        # After a crash the new process never OBSERVED an ambiguous
        # failure, so it has no evidence for an AMBIGUOUS transition and
        # must not fabricate one. Reconciliation therefore has to record
        # its outcome directly from PREPARED.
        JournalState.LOOKUP_REPORTED_ABSENT,
        JournalState.UNRESOLVED,
    }),
    JournalState.AMBIGUOUS: frozenset({
        JournalState.ACKNOWLEDGED,
        JournalState.LOOKUP_REPORTED_ABSENT,
        JournalState.UNRESOLVED,
    }),
    JournalState.UNRESOLVED: frozenset({
        JournalState.ACKNOWLEDGED,
        JournalState.LOOKUP_REPORTED_ABSENT,
    }),
    # ONE OUTGOING EDGE, AND ONLY UPWARD. A lookup reporting absence is a
    # statement about one observation, not about history, so strictly
    # STRONGER later evidence -- a positive lookup returning the order --
    # must be recordable. Weaker or merely uncertain evidence must not move
    # the state backward, so there is deliberately no edge to AMBIGUOUS,
    # UNRESOLVED, REJECTED or PREPARED: those would let a failed or
    # inconclusive later lookup erase a definite observation.
    #
    # This state is NON-RESUBMITTABLE. That is NOT enforced by terminality
    # -- see the member docstring for why conflating the two was the defect
    # this corrects.
    JournalState.LOOKUP_REPORTED_ABSENT: frozenset({
        JournalState.ACKNOWLEDGED,
    }),
    # EXACTLY ONE OUTGOING EDGE, deliberately. An acknowledged order's
    # disposition belongs to R2-B3a, which reads it by broker order id,
    # cancels, and computes the remaining quantity. If that re-read fails,
    # B3a already fails closed ("order unreadable") -- that is "the order
    # exists but its status is unreadable", which is a DIFFERENT question
    # from "does an order exist at all". Allowing ACKNOWLEDGED -> AMBIGUOUS
    # or -> UNRESOLVED would merge the two and lose which one an operator
    # is looking at.
    JournalState.ACKNOWLEDGED: frozenset({JournalState.CLOSED}),
    JournalState.REJECTED: frozenset(),
    JournalState.CLOSED: frozenset(),
}

#: States with no outgoing transitions. Derived from the table rather than
#: written out, so the two can never disagree.
TERMINAL_STATES: frozenset = frozenset(
    state for state, onward in LEGAL_TRANSITIONS.items() if not onward
)

#: States whose truth is NOT ESTABLISHED LOCALLY and which therefore remain
#: an outstanding reconciliation / operator obligation.
#:
#: LOOKUP_REPORTED_ABSENT IS INCLUDED, and the reason is the same one that
#: made it non-terminal: a single non-strongly-consistent lookup does not
#: establish the truth, so the intent still owes continued observation. If
#: it were excluded, the state would become a silent dead end -- which is
#: precisely the defect the terminality correction removes. Including it is
#: what lets a later sweep keep looking, and it is why the GTC orphan case
#: can still be caught.
#:
#: ACKNOWLEDGED is deliberately in NEITHER this set nor `TERMINAL_STATES`.
#: It is not a reconciliation obligation -- the order's existence is
#: established and its id is known -- and it is not terminal, because its
#: disposition is still open. That disposition is R2-B3a's, not F17's, and
#: that boundary is the reason for the gap.
RECONCILIATION_STATES: frozenset = frozenset({
    JournalState.PREPARED,
    JournalState.AMBIGUOUS,
    JournalState.UNRESOLVED,
    JournalState.LOOKUP_REPORTED_ABSENT,
})

#: What evidence a later F17 step must hold to write each transition.
#: Documentation, deliberately not enforcement: this module cannot see
#: broker responses, and a table that pretended to verify them would be
#: claiming a guarantee it has no way to keep.
TRANSITION_EVIDENCE: "Mapping[tuple, str]" = {
    (JournalState.PREPARED, JournalState.ACKNOWLEDGED):
        "broker returned an order object whose client_order_id matched "
        "(F17-5 submission boundary)",
    (JournalState.PREPARED, JournalState.REJECTED):
        "definitive HTTP rejection in F15's PERMANENT_HTTP_STATUSES, so the "
        "request was never applied (F17-5)",
    (JournalState.PREPARED, JournalState.AMBIGUOUS):
        "an ambiguous outcome was OBSERVED by the submitting process -- "
        "5xx, 409, timeout, reset, unknown exception (F17-5)",
    (JournalState.PREPARED, JournalState.LOOKUP_REPORTED_ABSENT):
        "restart reconciliation: a lookup for this exact client_order_id "
        "returned HTTP 404 with Alpaca code 40410000 at that observation, "
        "and no resubmission was made (F17-5/F17-7)",
    (JournalState.PREPARED, JournalState.UNRESOLVED):
        "restart reconciliation attempted and inconclusive (F17-5/F17-7)",
    (JournalState.AMBIGUOUS, JournalState.ACKNOWLEDGED):
        "lookup by client_order_id returned a matching order (F17-5)",
    (JournalState.AMBIGUOUS, JournalState.LOOKUP_REPORTED_ABSENT):
        "a lookup for this exact client_order_id returned HTTP 404 with "
        "Alpaca code 40410000 at that observation, and no resubmission was "
        "made (F17-5)",
    (JournalState.AMBIGUOUS, JournalState.UNRESOLVED):
        "reconciliation attempted and inconclusive -- malformed 404, 5xx or "
        "timeout on the LOOKUP (F17-5)",
    (JournalState.UNRESOLVED, JournalState.ACKNOWLEDGED):
        "a later lookup returned a matching order (F17-5/F17-7)",
    (JournalState.UNRESOLVED, JournalState.LOOKUP_REPORTED_ABSENT):
        "a later lookup returned 404 with Alpaca code 40410000 at that "
        "observation (F17-5/F17-7)",
    (JournalState.LOOKUP_REPORTED_ABSENT, JournalState.ACKNOWLEDGED):
        "STRICTLY STRONGER later evidence: a positive lookup returned the "
        "broker order matching this exact client_order_id, correcting an "
        "earlier absence observation (F17-5/F17-7)",
    (JournalState.ACKNOWLEDGED, JournalState.CLOSED):
        "the broker order reached a broker-terminal status; disposition is "
        "R2-B3a's (F17-7)",
}


def legal_transitions(state: JournalState) -> frozenset:
    """
    Return the states *state* may transition to.

    Raises:
        JournalRecordError: *state* is not a `JournalState`.
    """
    if not isinstance(state, JournalState):
        raise JournalRecordError(
            f"state must be a JournalState member, got {state!r} of type "
            f"{type(state).__name__}."
        )
    return LEGAL_TRANSITIONS[state]


def is_terminal(state: JournalState) -> bool:
    """
    Whether *state* admits no further transitions.

    Terminal means REJECTED or CLOSED. ACKNOWLEDGED is
    NOT terminal: the order exists but its disposition is still open, and
    that disposition is R2-B3a's.
    """
    if not isinstance(state, JournalState):
        raise JournalRecordError(
            f"state must be a JournalState member, got {state!r} of type "
            f"{type(state).__name__}."
        )
    return state in TERMINAL_STATES


def requires_reconciliation(state: JournalState) -> bool:
    """
    Whether *state* owes a reconciliation against the broker.

    True for PREPARED, AMBIGUOUS and UNRESOLVED. False for ACKNOWLEDGED --
    see `RECONCILIATION_STATES` for why that gap is deliberate.
    """
    if not isinstance(state, JournalState):
        raise JournalRecordError(
            f"state must be a JournalState member, got {state!r} of type "
            f"{type(state).__name__}."
        )
    return state in RECONCILIATION_STATES


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------

class Observation(NamedTuple):
    """
    Bounded, structured diagnostic evidence for one transition.

    DIAGNOSTIC ONLY, AND NEVER AN AUTHORITY. Nothing may derive broker state
    from these fields; `TransitionRecord.state` is the only statement about
    what happened, and `broker_order_id` the only statement about identity.
    `transitions_are_identical` and `transitions_conflict` therefore IGNORE
    this field entirely -- otherwise a reworded diagnostic note would look
    like a state conflict, and two genuinely conflicting transitions with
    matching notes would look identical.

    NO RAW RESPONSE BODIES. Every text field is capped at
    `MAX_OBSERVATION_TEXT` and over-long text is refused, so a broker body
    or an HTML error page cannot be parked here. `http_status` and
    `broker_code` are the structured facts worth keeping -- notably Alpaca
    code 40410000, the absence signal established by the F17 paper probe.
    """

    #: HTTP status observed, when there was one.
    http_status: Optional[int] = None
    #: Alpaca's numeric error code, e.g. 40410000 for "order not found".
    broker_code: Optional[int] = None
    #: Exception CLASS NAME only, never its message.
    exception_type: Optional[str] = None
    #: Short human note. Bounded; not parsed by anything.
    note: Optional[str] = None


class PreparedRecord(NamedTuple):
    """
    The first record for one broker-order intent: identity plus the order
    parameters that must never change afterwards.

    Immutable, comparable and hashable, matching the value-object pattern of
    `QuantityRules`, `SpreadPolicy`, `_RetryPlan` and `OrderIntent`.

    NOT DIRECTLY JSON-ENCODABLE. Several fields hold enum MEMBERS and
    `created_at` holds a `datetime`, so `json.dumps` on this object or on
    `_asdict()` of it raises. Use `serialize_prepared`, which emits
    primitives only -- the same discipline `OrderIntent` documents, for the
    same reason.

    Construct via `new_prepared_record`, which derives the
    `client_order_id` itself and validates everything.
    """

    # --- identity (write once; the primary key) ---
    journal_schema: int
    id_schema: str
    client_order_id: str
    trade_id: str
    kind: IntentKind
    ordinal: int
    # --- immutable order parameters ---
    symbol: str
    side: JournalSide
    order_type: JournalOrderType
    time_in_force: JournalTimeInForce
    created_at: _datetime.datetime
    seq: int
    #: Exactly one of `qty` / `notional` is set. Both float, both > 0.
    qty: Optional[float] = None
    notional: Optional[float] = None
    #: Required for a LIMIT order, and forbidden for a MARKET order.
    limit_price: Optional[float] = None


class TransitionRecord(NamedTuple):
    """
    One state transition for an existing intent.

    Carries no order parameters: those live once, in the `PreparedRecord`,
    so two records can never disagree about the quantity of one order.

    NOT DIRECTLY JSON-ENCODABLE -- see `PreparedRecord`. Use
    `serialize_transition`.
    """

    journal_schema: int
    client_order_id: str
    seq: int
    prev_state: JournalState
    state: JournalState
    transition_at: _datetime.datetime
    broker_order_id: Optional[str] = None
    last_observation: Optional[Observation] = None


class JournalHeader(NamedTuple):
    """
    Environment binding for a journal -- TYPE ONLY at F17-3a.

    F17-3b writes this and verifies it on open, refusing a journal whose
    identity does not match the current broker environment. Nothing here
    reads an `AlpacaClient`, an account number, or an environment variable,
    and nothing here hashes anything.

    `mode` ALONE DOES NOT PROVE ACCOUNT IDENTITY. Two different paper
    accounts share `mode="paper"`, so a paper journal replayed against a
    different paper account would pass a mode check. `account_fingerprint`
    is the field that would close that, and it is Optional here because the
    accessor does not exist yet: `AlpacaClient.AccountInfo` carries equity,
    cash, buying power and status but NOT `account_number`. Until that is
    resolved, a `None` fingerprint means "account identity unverified", and
    it must be treated as weaker evidence -- never as a match.
    """

    journal_schema: int
    id_schema: str
    mode: JournalMode
    account_fingerprint: Optional[str] = None


# ---------------------------------------------------------------------------
# Field validation
# ---------------------------------------------------------------------------

def _require_exact_keys(mapping: Mapping[str, Any], allowed: frozenset,
                        record_type: str) -> None:
    """
    Require *mapping*'s keys to be exactly *allowed*.

    Both directions fail closed: an unknown key is refused rather than
    dropped, and a missing key is refused rather than defaulted. See
    `PREPARED_KEYS` for why leniency here would be a silent divergence
    rather than a convenience.

    Raises:
        JournalRecordError: naming the record type and the offending keys.
    """
    keys = set(mapping.keys())
    unexpected = sorted(keys - allowed)
    missing = sorted(allowed - keys)
    if unexpected:
        raise JournalRecordError(
            f"stored {record_type} record carries unexpected key(s) "
            f"{unexpected}. Unknown keys are REFUSED, never silently "
            f"dropped: a stray authoritative-looking field would be visible "
            f"in the file while this module ignored it. Allowed keys: "
            f"{sorted(allowed)}."
        )
    if missing:
        raise JournalRecordError(
            f"stored {record_type} record is missing required key(s) "
            f"{missing}. Missing keys are REFUSED, never defaulted."
        )


def _require_member(value: object, enum_cls: type, field: str):
    """Require an actual member of *enum_cls*, never its raw value."""
    if not isinstance(value, enum_cls):
        raise JournalRecordError(
            f"{field} must be a {enum_cls.__name__} member, got {value!r} of "
            f"type {type(value).__name__}. Raw strings are not accepted: a "
            f"typo would record a valid-looking but wrong fact."
        )
    return value


def _require_schema(value: object, field: str, expected: int) -> int:
    """
    Require the journal schema this build understands.

    An UNKNOWN OR NEWER schema fails closed. An older binary reading a newer
    journal must not guess at fields it does not know, and there is no
    migration machinery to consult.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise JournalRecordError(
            f"{field} must be an int, got {value!r} of type "
            f"{type(value).__name__}."
        )
    if value != expected:
        raise JournalRecordError(
            f"{field} is {value}, but this build understands only "
            f"{expected}. A newer or unknown journal schema fails closed: "
            f"reading fields whose meaning may have changed would be a "
            f"guess, and no migration is defined."
        )
    return value


def _require_id_schema(value: object) -> str:
    """
    Require the identity schema this build encodes with.

    Separate from the journal schema on purpose. A record written under a
    different `CLIENT_ORDER_ID_SCHEMA` cannot be identity-checked by this
    build, because `encode_client_order_id` would produce a different
    string -- so it fails closed rather than reporting a mismatch that is
    really a schema difference.
    """
    if not isinstance(value, str):
        raise JournalRecordError(
            f"id_schema must be a str, got {value!r} of type "
            f"{type(value).__name__}."
        )
    if value != CLIENT_ORDER_ID_SCHEMA:
        raise JournalRecordError(
            f"id_schema is {value!r}, but this build encodes identities as "
            f"{CLIENT_ORDER_ID_SCHEMA!r}. A record from a different identity "
            f"schema cannot be identity-checked here and fails closed; it is "
            f"NOT a client_order_id mismatch."
        )
    return value


def _require_positive_int(value: object, field: str) -> int:
    """
    Require a positive int.

    `bool` is rejected first and explicitly: `isinstance(True, int)` is True
    in Python, so an unguarded check would accept True as 1 -- the same trap
    `quantity_policy` and `order_intent` guard against.
    """
    if isinstance(value, bool):
        raise JournalRecordError(
            f"{field} must be a positive int, got the boolean {value!r}. A "
            f"bool would silently become 1 (True) or 0 (False)."
        )
    if not isinstance(value, int):
        raise JournalRecordError(
            f"{field} must be a positive int, got {value!r} of type "
            f"{type(value).__name__}. Floats and numeric strings are not "
            f"parsed."
        )
    if value < 1:
        raise JournalRecordError(
            f"{field} must be >= 1, got {value!r}."
        )
    return value


def _require_positive_number(value: object, field: str) -> float:
    """
    Require a finite, strictly positive number, returned as float.

    FLOAT IS THE REPOSITORY'S NUMERIC AUTHORITY and is deliberately not
    replaced here. `OrderRecord.qty`, `OrderRecord.limit_price` and every
    `OrderRequest` field are floats; `Decimal` appears nowhere in `core/`.
    Introducing a second numeric authority for the journal alone would mean
    a value could round-trip through the journal and no longer equal the
    value the order was submitted with, which is worse than the drift it
    would be trying to prevent.

    JSON round-trips a finite Python float EXACTLY -- `float.__repr__` is
    shortest-round-trip -- verified across venue minimums (1.2679e-05),
    real position quantities (19.410251848) and prices, so no precision is
    lost by storing these as JSON numbers.

    NaN and infinity are refused. Both are non-standard JSON: `json.dumps`
    emits bare `NaN`/`Infinity` by default, which a strict parser rejects,
    and `allow_nan=False` raises. Beyond the format problem, every
    comparison against NaN is False, so a NaN quantity would slip through
    downstream bounds checks while looking like a number.
    """
    if isinstance(value, bool):
        raise JournalRecordError(
            f"{field} must be a positive number, got the boolean {value!r}."
        )
    if not isinstance(value, (int, float)):
        raise JournalRecordError(
            f"{field} must be a positive number, got {value!r} of type "
            f"{type(value).__name__}. Strings are not parsed: a quantity "
            f"that depended on string coercion could differ between the "
            f"journal and the order that was submitted."
        )
    number = float(value)
    if math.isnan(number):
        raise JournalRecordError(
            f"{field} must be a finite positive number, got NaN. Every "
            f"comparison against NaN is False, so it would pass downstream "
            f"bounds checks while looking like a number -- and it is not "
            f"valid JSON."
        )
    if math.isinf(number):
        raise JournalRecordError(
            f"{field} must be finite, got {value!r}. Infinity is not valid "
            f"JSON either."
        )
    if number <= 0.0:
        raise JournalRecordError(
            f"{field} must be > 0, got {value!r}."
        )
    return number


def _require_nonempty_str(value: object, field: str, *,
                          max_length: Optional[int] = None) -> str:
    """Require a non-empty string, optionally bounded."""
    if isinstance(value, bool) or not isinstance(value, str):
        raise JournalRecordError(
            f"{field} must be a non-empty str, got {value!r} of type "
            f"{type(value).__name__}."
        )
    if not value:
        raise JournalRecordError(f"{field} must be a non-empty str.")
    if max_length is not None and len(value) > max_length:
        raise JournalRecordError(
            f"{field} is {len(value)} characters, over the {max_length} "
            f"limit. It is REFUSED rather than truncated: truncating is a "
            f"silent coercion, and the caller should decide what to "
            f"summarise. Raw broker response bodies do not belong here."
        )
    return value


def _require_utc(value: object, field: str) -> _datetime.datetime:
    """
    Require a timezone-aware datetime at UTC offset zero.

    VALIDATED, NEVER NORMALISED. A naive datetime is refused rather than
    assumed to be UTC -- the repository's own `datetime.utcnow()` calls
    produce naive values whose zone is only conventionally UTC, and
    inheriting that convention into a durable record would make the record's
    meaning depend on the writer's habits. A non-zero-offset aware datetime
    is refused rather than converted, because converting is exactly the
    silent normalisation this contract forbids.

    Note that this module never READS a clock. Timestamps are always
    caller-supplied, which is what keeps the module deterministic and
    testable.
    """
    if not isinstance(value, _datetime.datetime):
        raise JournalRecordError(
            f"{field} must be a datetime, got {value!r} of type "
            f"{type(value).__name__}. Strings are not parsed here; use the "
            f"deserializer for stored records."
        )
    offset = value.utcoffset()
    if offset is None:
        raise JournalRecordError(
            f"{field} must be timezone-aware, got the naive datetime "
            f"{value!r}. A naive value is refused rather than assumed to be "
            f"UTC: the assumption would be invisible in the stored record."
        )
    if offset != _datetime.timedelta(0):
        raise JournalRecordError(
            f"{field} must be at UTC offset zero, got {value!r} with offset "
            f"{offset}. It is refused rather than converted -- silent "
            f"normalisation is what this contract forbids."
        )
    return value


def _parse_utc(value: object, field: str) -> _datetime.datetime:
    """Parse a stored ISO-8601 timestamp back to an aware UTC datetime."""
    if not isinstance(value, str):
        raise JournalRecordError(
            f"{field} must be an ISO-8601 str in a stored record, got "
            f"{value!r} of type {type(value).__name__}."
        )
    try:
        parsed = _datetime.datetime.fromisoformat(value)
    except ValueError as exc:
        raise JournalRecordError(
            f"{field} is not a parseable ISO-8601 timestamp: {value!r} "
            f"({exc})."
        ) from exc
    return _require_utc(parsed, field)


def _require_optional_str(value: object, field: str, *,
                          max_length: Optional[int] = None) -> Optional[str]:
    if value is None:
        return None
    return _require_nonempty_str(value, field, max_length=max_length)


def _require_optional_int(value: object, field: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise JournalRecordError(
            f"{field} must be an int or None, got the boolean {value!r}."
        )
    if not isinstance(value, int):
        raise JournalRecordError(
            f"{field} must be an int or None, got {value!r} of type "
            f"{type(value).__name__}."
        )
    return value


def _validate_observation(value: object) -> Optional[Observation]:
    """Validate a diagnostic observation, or None."""
    if value is None:
        return None
    if not isinstance(value, Observation):
        raise JournalRecordError(
            f"last_observation must be an Observation or None, got {value!r} "
            f"of type {type(value).__name__}."
        )
    return Observation(
        http_status=_require_optional_int(value.http_status, "http_status"),
        broker_code=_require_optional_int(value.broker_code, "broker_code"),
        exception_type=_require_optional_str(
            value.exception_type, "exception_type",
            max_length=MAX_OBSERVATION_TEXT),
        note=_require_optional_str(
            value.note, "note", max_length=MAX_OBSERVATION_TEXT),
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

def new_prepared_record(
    intent: OrderIntent,
    *,
    symbol: str,
    side: JournalSide,
    order_type: JournalOrderType,
    time_in_force: JournalTimeInForce,
    created_at: _datetime.datetime,
    seq: int,
    qty: Optional[float] = None,
    notional: Optional[float] = None,
    limit_price: Optional[float] = None,
) -> PreparedRecord:
    """
    Build a validated `PreparedRecord` for *intent*.

    THE F17-2 VALIDATION GATE. There is deliberately NO `client_order_id`
    parameter: the id is derived here by calling
    `encode_client_order_id(intent)`, which re-validates the intent from
    scratch. `OrderIntent` is a NamedTuple and can be constructed directly,
    bypassing `new_intent`, so this is the only thing standing between a
    malformed intent and a record -- and because the encoder is the sole
    source of the key, a caller cannot supply an id computed some other way.

    Args:
        intent: The broker-order intent this record names.
        symbol: Venue symbol, e.g. "SPY" or "BTC/USD". Recorded verbatim; it
            is never embedded in the identity string (see `order_intent`).
        side: `JournalSide.BUY` or `.SELL`.
        order_type: What was sent to the venue -- MARKET or LIMIT.
        time_in_force: DAY or GTC.
        created_at: Caller-supplied aware UTC datetime.
        seq: Journal-wide sequence number for this record.
        qty: Quantity, XOR `notional`.
        notional: Dollar notional, XOR `qty`.
        limit_price: Required for LIMIT, forbidden for MARKET.

    Returns:
        PreparedRecord: the validated record.

    Raises:
        JournalRecordError: any field is missing, malformed or inconsistent.
        order_intent.OrderIntentError: the intent itself is invalid.
    """
    client_order_id = encode_client_order_id(intent)

    validated_side = _require_member(side, JournalSide, "side")
    validated_type = _require_member(
        order_type, JournalOrderType, "order_type")
    validated_tif = _require_member(
        time_in_force, JournalTimeInForce, "time_in_force")

    # Exactly one sizing authority. Both would let a reader disagree with
    # itself about how large the order was.
    if (qty is None) == (notional is None):
        raise JournalRecordError(
            "exactly one of qty / notional must be given, got "
            f"qty={qty!r} notional={notional!r}. Both would create two "
            "authorities for the order's size; neither leaves the record "
            "unable to describe the order at all. `execute_rebalance` sends "
            "notional; every other path sends qty."
        )
    validated_qty = (
        None if qty is None else _require_positive_number(qty, "qty"))
    validated_notional = (
        None if notional is None
        else _require_positive_number(notional, "notional"))

    # A limit order without a price, or a market order with one, is a
    # record that does not describe a submittable order.
    if validated_type is JournalOrderType.LIMIT:
        if limit_price is None:
            raise JournalRecordError(
                "limit_price is required for a LIMIT order. alpaca-py "
                "validates nothing about limit_price, so a record without "
                "one could not be checked against what was sent."
            )
        validated_limit = _require_positive_number(limit_price, "limit_price")
    else:
        if limit_price is not None:
            raise JournalRecordError(
                f"limit_price must be None for a {validated_type.name} "
                f"order, got {limit_price!r}."
            )
        validated_limit = None

    return PreparedRecord(
        journal_schema=JOURNAL_SCHEMA,
        id_schema=CLIENT_ORDER_ID_SCHEMA,
        client_order_id=client_order_id,
        trade_id=intent.trade_id,
        kind=intent.kind,
        ordinal=intent.ordinal,
        symbol=_require_nonempty_str(symbol, "symbol"),
        side=validated_side,
        order_type=validated_type,
        time_in_force=validated_tif,
        created_at=_require_utc(created_at, "created_at"),
        seq=_require_positive_int(seq, "seq"),
        qty=validated_qty,
        notional=validated_notional,
        limit_price=validated_limit,
    )


def new_transition_record(
    *,
    client_order_id: str,
    seq: int,
    prev_state: JournalState,
    state: JournalState,
    transition_at: _datetime.datetime,
    broker_order_id: Optional[str] = None,
    last_observation: Optional[Observation] = None,
) -> TransitionRecord:
    """
    Build a validated `TransitionRecord`.

    The transition must be an edge in `LEGAL_TRANSITIONS`. An unlisted edge
    -- including any transition out of a terminal state, and any self-edge
    -- fails loudly rather than being recorded as a fact.

    ACKNOWLEDGED REQUIRES A BROKER ORDER ID. That is the whole content of
    the state: an order exists and this is its id. Recording ACKNOWLEDGED
    without one would assert existence while discarding the only handle on
    the thing said to exist.

    Args:
        client_order_id: Identity of the intent being transitioned. Not
            re-derived here -- the `PreparedRecord` owns identity, and
            `verify_prepared_identity` checks it.
        seq: Journal-wide sequence number for this record.
        prev_state: The state this transition claims to leave.
        state: The state being entered.
        transition_at: Caller-supplied aware UTC datetime.
        broker_order_id: Required for ACKNOWLEDGED; optional otherwise.
        last_observation: Diagnostic only; never an authority.

    Raises:
        JournalRecordError: any field is malformed, or the edge is illegal.
    """
    validated_prev = _require_member(prev_state, JournalState, "prev_state")
    validated_state = _require_member(state, JournalState, "state")

    allowed = LEGAL_TRANSITIONS[validated_prev]
    if validated_state not in allowed:
        if not allowed:
            raise JournalRecordError(
                f"{validated_prev.name} is terminal and has no outgoing "
                f"transitions, so {validated_prev.name} -> "
                f"{validated_state.name} is illegal. A terminal state is "
                f"never revisited: recording one would mean an outcome "
                f"already established was silently replaced."
            )
        raise JournalRecordError(
            f"illegal transition {validated_prev.name} -> "
            f"{validated_state.name}. Legal from {validated_prev.name}: "
            f"{sorted(s.name for s in allowed)}. Unlisted edges are refused "
            f"rather than recorded -- no silent state repair."
        )

    if validated_state is JournalState.ACKNOWLEDGED and not broker_order_id:
        raise JournalRecordError(
            "broker_order_id is required for an ACKNOWLEDGED transition: "
            "the state asserts that a broker order exists, and recording it "
            "without the id would discard the only handle on that order."
        )

    return TransitionRecord(
        journal_schema=JOURNAL_SCHEMA,
        client_order_id=_require_nonempty_str(
            client_order_id, "client_order_id"),
        seq=_require_positive_int(seq, "seq"),
        prev_state=validated_prev,
        state=validated_state,
        transition_at=_require_utc(transition_at, "transition_at"),
        broker_order_id=_require_optional_str(
            broker_order_id, "broker_order_id"),
        last_observation=_validate_observation(last_observation),
    )


# ---------------------------------------------------------------------------
# Identity cross-check
# ---------------------------------------------------------------------------

def verify_prepared_identity(record: PreparedRecord) -> str:
    """
    Reconstruct *record*'s identity and cross-check the stored id.

    `trade_id` + `kind` + `ordinal` are rebuilt into a validated
    `OrderIntent` and re-encoded; the result must equal the STORED
    `client_order_id` byte for byte.

    THE REDUNDANCY IS THE POINT. The stored id is derivable from the other
    three fields, and storing it anyway is the only mechanism that detects a
    SILENT divergence between what a broker was told and what this build
    would now compute -- which is exactly what an accidental `IntentKind`
    value edit produces.

    ON MISMATCH, NOTHING IS PREFERRED. The stored id is not repaired, the
    recomputed id is not substituted, and neither is treated as more
    authoritative. Both are named and the record is refused: only a human
    can know which side is wrong, and guessing would either mis-address a
    broker order or silently rewrite history.

    Returns:
        str: the verified `client_order_id`.

    Raises:
        JournalRecordError: the record is malformed, its `id_schema` is not
            this build's, or the stored and reconstructed ids differ.
    """
    if not isinstance(record, PreparedRecord):
        raise JournalRecordError(
            f"record must be a PreparedRecord, got {record!r} of type "
            f"{type(record).__name__}."
        )

    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_id_schema(record.id_schema)
    stored = _require_nonempty_str(record.client_order_id, "client_order_id")

    reconstructed_intent = new_intent(
        record.trade_id,
        _require_member(record.kind, IntentKind, "kind"),
        record.ordinal,
    )
    recomputed = encode_client_order_id(reconstructed_intent)

    if recomputed != stored:
        raise JournalRecordError(
            f"INTEGRITY FAILURE: stored client_order_id {stored!r} does not "
            f"match the id reconstructed from its own fields, {recomputed!r} "
            f"(trade_id={record.trade_id!r}, kind={record.kind.value!r}, "
            f"ordinal={record.ordinal!r}). Neither value is preferred and "
            f"neither is repaired: the record is refused so a human can "
            f"determine which side is wrong."
        )
    return stored


# ---------------------------------------------------------------------------
# Serialization -- primitives only
# ---------------------------------------------------------------------------

def serialize_prepared(record: PreparedRecord) -> dict:
    """
    Render *record* as JSON-compatible primitives.

    Enums become their VALUES -- never `.name`, never `str(member)` -- which
    is the discipline `order_intent` requires: a member rename must not
    change a stored record, and only the value survives one. Timestamps
    become ISO-8601 strings with an explicit offset. Every remaining value
    is a str, int, float or None, so `json.dumps` needs no custom encoder
    and `allow_nan=False` holds.

    Raises:
        JournalRecordError: the record is malformed or fails its identity
            cross-check.
    """
    verify_prepared_identity(record)
    return {
        "journal_schema": record.journal_schema,
        "id_schema": record.id_schema,
        "record_type": "prepared",
        "client_order_id": record.client_order_id,
        "trade_id": record.trade_id,
        "kind": record.kind.value,
        "ordinal": record.ordinal,
        "symbol": record.symbol,
        "side": record.side.value,
        "order_type": record.order_type.value,
        "time_in_force": record.time_in_force.value,
        "created_at": record.created_at.isoformat(),
        "seq": record.seq,
        "qty": record.qty,
        "notional": record.notional,
        "limit_price": record.limit_price,
    }


def deserialize_prepared(mapping: Mapping[str, Any]) -> PreparedRecord:
    """
    Rebuild a `PreparedRecord` from stored primitives.

    Every field is re-validated and the identity is cross-checked, so a
    stored record that has drifted from what this build would produce is
    refused rather than loaded.

    Raises:
        JournalRecordError: any field is missing, malformed, of an unknown
            schema, or the identity cross-check fails.
    """
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored record must be a mapping, got {mapping!r} of type "
            f"{type(mapping).__name__}."
        )

    _require_exact_keys(mapping, PREPARED_KEYS, "prepared")
    _require_schema(mapping.get("journal_schema"), "journal_schema",
                    JOURNAL_SCHEMA)
    _require_id_schema(mapping.get("id_schema"))

    record_type = mapping.get("record_type")
    if record_type != "prepared":
        raise JournalRecordError(
            f"record_type must be 'prepared', got {record_type!r}."
        )

    kind_value = mapping.get("kind")
    try:
        kind = IntentKind(kind_value)
    except ValueError as exc:
        raise JournalRecordError(
            f"kind {kind_value!r} is not a known IntentKind value "
            f"({sorted(k.value for k in IntentKind)}). An unknown value "
            f"fails closed: it may come from a newer build whose identity "
            f"meaning is not defined here."
        ) from exc

    def _member(enum_cls: type, key: str):
        raw = mapping.get(key)
        try:
            return enum_cls(raw)
        except ValueError as exc:
            raise JournalRecordError(
                f"{key} {raw!r} is not a known {enum_cls.__name__} value "
                f"({sorted(m.value for m in enum_cls)}). Unknown values fail "
                f"closed rather than being guessed at."
            ) from exc

    qty = mapping.get("qty")
    notional = mapping.get("notional")
    limit_price = mapping.get("limit_price")

    record = PreparedRecord(
        journal_schema=JOURNAL_SCHEMA,
        id_schema=CLIENT_ORDER_ID_SCHEMA,
        client_order_id=_require_nonempty_str(
            mapping.get("client_order_id"), "client_order_id"),
        trade_id=_require_nonempty_str(mapping.get("trade_id"), "trade_id"),
        kind=kind,
        ordinal=_require_positive_int(mapping.get("ordinal"), "ordinal"),
        symbol=_require_nonempty_str(mapping.get("symbol"), "symbol"),
        side=_member(JournalSide, "side"),
        order_type=_member(JournalOrderType, "order_type"),
        time_in_force=_member(JournalTimeInForce, "time_in_force"),
        created_at=_parse_utc(mapping.get("created_at"), "created_at"),
        seq=_require_positive_int(mapping.get("seq"), "seq"),
        qty=None if qty is None else _require_positive_number(qty, "qty"),
        notional=(None if notional is None
                  else _require_positive_number(notional, "notional")),
        limit_price=(None if limit_price is None
                     else _require_positive_number(limit_price,
                                                   "limit_price")),
    )

    if (record.qty is None) == (record.notional is None):
        raise JournalRecordError(
            f"stored record must carry exactly one of qty / notional, got "
            f"qty={record.qty!r} notional={record.notional!r}."
        )
    if record.order_type is JournalOrderType.LIMIT:
        if record.limit_price is None:
            raise JournalRecordError(
                "stored LIMIT record has no limit_price."
            )
    elif record.limit_price is not None:
        raise JournalRecordError(
            f"stored {record.order_type.name} record carries a limit_price "
            f"({record.limit_price!r})."
        )

    verify_prepared_identity(record)
    return record


def serialize_transition(record: TransitionRecord) -> dict:
    """
    Render *record* as JSON-compatible primitives.

    Enums become their values; the timestamp becomes ISO-8601. The
    observation is emitted as a nested object of primitives, or None.
    """
    if not isinstance(record, TransitionRecord):
        raise JournalRecordError(
            f"record must be a TransitionRecord, got {record!r} of type "
            f"{type(record).__name__}."
        )
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_member(record.prev_state, JournalState, "prev_state")
    _require_member(record.state, JournalState, "state")

    observation = record.last_observation
    return {
        "journal_schema": record.journal_schema,
        "record_type": "transition",
        "client_order_id": record.client_order_id,
        "seq": record.seq,
        "prev_state": record.prev_state.value,
        "state": record.state.value,
        "transition_at": record.transition_at.isoformat(),
        "broker_order_id": record.broker_order_id,
        "last_observation": (
            None if observation is None else {
                "http_status": observation.http_status,
                "broker_code": observation.broker_code,
                "exception_type": observation.exception_type,
                "note": observation.note,
            }
        ),
    }


def deserialize_transition(mapping: Mapping[str, Any]) -> TransitionRecord:
    """
    Rebuild a `TransitionRecord` from stored primitives.

    The stored edge is re-checked against `LEGAL_TRANSITIONS`, so a journal
    containing an impossible transition is refused rather than loaded.

    Raises:
        JournalRecordError: any field is missing, malformed, of an unknown
            schema, or the stored edge is illegal.
    """
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored record must be a mapping, got {mapping!r} of type "
            f"{type(mapping).__name__}."
        )
    _require_exact_keys(mapping, TRANSITION_KEYS, "transition")
    _require_schema(mapping.get("journal_schema"), "journal_schema",
                    JOURNAL_SCHEMA)

    record_type = mapping.get("record_type")
    if record_type != "transition":
        raise JournalRecordError(
            f"record_type must be 'transition', got {record_type!r}."
        )

    def _state(key: str) -> JournalState:
        raw = mapping.get(key)
        try:
            return JournalState(raw)
        except ValueError as exc:
            raise JournalRecordError(
                f"{key} {raw!r} is not a known JournalState value "
                f"({sorted(s.value for s in JournalState)}). Unknown states "
                f"fail closed."
            ) from exc

    raw_observation = mapping.get("last_observation")
    if raw_observation is None:
        observation = None
    elif isinstance(raw_observation, Mapping):
        _require_exact_keys(raw_observation, OBSERVATION_KEYS, "observation")
        observation = Observation(
            http_status=raw_observation.get("http_status"),
            broker_code=raw_observation.get("broker_code"),
            exception_type=raw_observation.get("exception_type"),
            note=raw_observation.get("note"),
        )
    else:
        raise JournalRecordError(
            f"last_observation must be a mapping or None, got "
            f"{raw_observation!r} of type {type(raw_observation).__name__}."
        )

    return new_transition_record(
        client_order_id=mapping.get("client_order_id"),
        seq=mapping.get("seq"),
        prev_state=_state("prev_state"),
        state=_state("state"),
        transition_at=_parse_utc(mapping.get("transition_at"),
                                 "transition_at"),
        broker_order_id=mapping.get("broker_order_id"),
        last_observation=observation,
    )


# ---------------------------------------------------------------------------
# Duplicate / conflict semantics -- for F17-3c replay
# ---------------------------------------------------------------------------

def transitions_are_identical(a: TransitionRecord,
                              b: TransitionRecord) -> bool:
    """
    Whether two transitions make exactly the same authoritative claim.

    AUTHORITATIVE FIELDS ONLY: `client_order_id`, `seq`, `prev_state`,
    `state` and `broker_order_id`.

    `last_observation` and `transition_at` are EXCLUDED, deliberately. The
    observation is diagnostic, so a reworded note must not make two
    identical claims look like a conflict; and the timestamp is advisory
    because clocks move, so a re-append with a later timestamp is still the
    same claim. Including either would let harmless wording decide state
    authority -- exactly the trap the design review flagged.

    A replay may treat an identical repeat as locally idempotent.
    """
    for record, name in ((a, "a"), (b, "b")):
        if not isinstance(record, TransitionRecord):
            raise JournalRecordError(
                f"{name} must be a TransitionRecord, got {record!r} of type "
                f"{type(record).__name__}."
            )
    return (
        a.client_order_id == b.client_order_id
        and a.seq == b.seq
        and a.prev_state is b.prev_state
        and a.state is b.state
        and a.broker_order_id == b.broker_order_id
    )


def transitions_conflict(a: TransitionRecord,
                         b: TransitionRecord) -> bool:
    """
    Whether two transitions for the same intent make incompatible claims.

    Two transitions conflict when they share a `client_order_id` and either
    occupy the same `seq` with differing authoritative content, or disagree
    about a known `broker_order_id`. A broker order id, once known, is
    immutable: two different ids for one identity mean the journal has two
    answers to "which order is this", and a replay must refuse rather than
    pick.

    Transitions for DIFFERENT intents never conflict, and an identical
    repeat is not a conflict.
    """
    for record, name in ((a, "a"), (b, "b")):
        if not isinstance(record, TransitionRecord):
            raise JournalRecordError(
                f"{name} must be a TransitionRecord, got {record!r} of type "
                f"{type(record).__name__}."
            )
    if a.client_order_id != b.client_order_id:
        return False
    if transitions_are_identical(a, b):
        return False
    if (a.broker_order_id is not None and b.broker_order_id is not None
            and a.broker_order_id != b.broker_order_id):
        return True
    return a.seq == b.seq


def prepared_records_conflict(a: PreparedRecord,
                              b: PreparedRecord) -> bool:
    """
    Whether two PREPARED records for one identity disagree.

    Two records sharing a `client_order_id` must agree on every immutable
    field. Disagreement means the identity was reused for a different order
    -- the shape a reused rebalance batch `trade_id` would take -- and a
    replay must refuse rather than choose.

    An EXACTLY IDENTICAL repeat returns False and is indistinguishable from
    a duplicate write here. Detecting that is F17-3c's job, using `seq`.
    """
    for record, name in ((a, "a"), (b, "b")):
        if not isinstance(record, PreparedRecord):
            raise JournalRecordError(
                f"{name} must be a PreparedRecord, got {record!r} of type "
                f"{type(record).__name__}."
            )
    if a.client_order_id != b.client_order_id:
        return False
    return (
        a.trade_id != b.trade_id
        or a.kind is not b.kind
        or a.ordinal != b.ordinal
        or a.symbol != b.symbol
        or a.side is not b.side
        or a.order_type is not b.order_type
        or a.time_in_force is not b.time_in_force
        or a.qty != b.qty
        or a.notional != b.notional
        or a.limit_price != b.limit_price
    )


# ===========================================================================
# CANCEL DURABLE RECORD PRIMITIVE (audit F17)
# ===========================================================================
#
# WHY A SEPARATE FAMILY RATHER THAN A WIDER `PreparedRecord`. A cancellation
# is not a submission, and the submit record's MANDATORY fields are the
# proof: `side`, `order_type`, `time_in_force` and exactly one positive
# `qty`/`notional` have NO truthful value for an operation that submits
# nothing. Representing a cancel here would mean writing `side=buy`,
# `qty=1`, `order_type=market` -- fabricated values in the one artifact an
# operator reads after a crash, and the one a reconciler folds. Widening the
# submit record to make those optional would instead weaken the validation
# that protects real submissions. Both are worse than a second family, so
# there is a second family.
#
# WHAT A CANCEL IS KEYED ON, AND WHY IT DIFFERS. A submission is keyed on a
# `client_order_id` this process MINTS and SENDS, which is what makes an
# exact by-client-id lookup possible afterwards. `DELETE /orders/{id}`
# carries no client-supplied identifier at all, so nothing this process
# generates ever reaches the venue. The authoritative handle is therefore
# the VENUE's own `target_broker_order_id`, and `cancel_id` is a purely
# LOCAL correlation key -- journal, logs and (later) permits. That asymmetry
# is the single most important thing to understand about these records:
# `cancel_id` carries NO claim that the broker ever saw it.
#
# UNWIRED, AND DELIBERATELY NOT APPENDABLE. This slice adds the datatypes
# and their pure serializers only. `MutationJournalWriter` exposes
# `append_prepared` and `append_transition` and keeps `_append_payload`
# private, so no production path can persist a cancel record. That ordering
# is intentional: an appendable-but-unreplayable durable record is a restart
# hazard, because a process could write bytes that a later startup cannot
# fold. Replay support is the next slice; writer support comes after it.


class CancelJournalState(Enum):
    """
    The state of one CANCELLATION mutation, as recorded locally.

    A SEPARATE ENUM FROM `JournalState`, and not for tidiness.
    `JournalState.ACKNOWLEDGED` documents its evidence as *"the broker
    returned an order object whose client_order_id matched"*. A cancel
    returns no order object and has no client_order_id, so reusing that
    member would either make its documented evidence rule false or force it
    to be widened -- and widening it would weaken the contract that protects
    submissions. A narrow second enum costs one type and keeps both honest.

    THESE STATES DESCRIBE THE MUTATION, NEVER THE TARGET ORDER. This is the
    distinction the whole cancel design turns on. `ACKNOWLEDGED` means the
    venue definitively accepted the cancellation REQUEST. It does NOT mean
    the target order is cancelled, dead, or unable to fill -- an order can
    sit in `pending_cancel` and still fill. Establishing what happened to
    the target is a READ against that order, and it belongs to a later
    reconciliation slice, not to this record.

    DELIBERATELY ABSENT, both of them:

      * `LOOKUP_REPORTED_ABSENT` -- its reviewed evidence contract is a 404
        carrying Alpaca code 40410000 on an exact CLIENT-ORDER-ID lookup.
        The equivalent contract for `GET /orders/{id}` has NOT been probed
        in PAPER, so making by-id absence a durable cancel state would put
        an unverified claim in the journal. It is excluded until that probe
        passes.
      * `CLOSED` -- currently means "an acknowledged broker order reached a
        broker-terminal status", i.e. a fact about the intent's OWN order.
        A cancel has no order of its own, and overloading the token to mean
        "the order this cancel targeted is now dead" would make one name
        carry two different relationships.
    """

    #: This process durably committed to at most ONE cancellation attempt
    #: against the target. Whether the broker was contacted is UNKNOWN from
    #: this record alone, exactly as for a submission.
    PREPARED = "prepared"

    #: The venue definitively accepted the cancellation REQUEST. Says
    #: nothing about the target order's resulting status.
    ACKNOWLEDGED = "acknowledged"

    #: The venue definitively refused the cancellation request, so it was
    #: never applied. Not evidence that the target is gone, and not evidence
    #: that it is alive.
    REJECTED = "rejected"

    #: An ambiguous outcome was OBSERVED -- 5xx, a timeout, a reset. The
    #: cancellation may or may not have been applied.
    AMBIGUOUS = "ambiguous"

    #: Reconciliation was attempted and established nothing.
    UNRESOLVED = "unresolved"

    #: RECONCILIATION OBTAINED POSITIVE EVIDENCE THAT THE TARGET CAN NO
    #: LONGER CREATE UNKNOWN EXPOSURE. An exact read of the target order
    #: returned a status this repository already trusts as final -- filled,
    #: or one of the dead-terminal statuses -- so the obligation this
    #: cancellation opened is discharged.
    #:
    #: IT SAYS NOTHING ABOUT THE DELETE, and that is the whole point of
    #: having it. The attempt may have been AMBIGUOUS and stays AMBIGUOUS
    #: in the `prev_state` of the transition that reaches here: this
    #: process still does not know whether its own request was applied.
    #: What it now knows is that the answer no longer matters for safety,
    #: because the order cannot fill again either way. Reading this member
    #: as "the cancellation succeeded" would be exactly the conflation the
    #: two-reading design exists to prevent.
    #:
    #: REACHED FROM `ACKNOWLEDGED` AND `REJECTED` TOO, for the same reason.
    #: Those two settle the cancellation REQUEST, not the target: an
    #: accepted DELETE can leave the order in `pending_cancel`, where it
    #: can still fill, and a refused one leaves it exactly as live as it
    #: was. Both still owe the target read, and a terminal answer
    #: discharges them exactly as it discharges an ambiguous attempt.
    TARGET_RESOLVED = "target_resolved"


#: The legal cancel transition graph, STILL INCOMPLETE, and now carrying
#: the resolution edges the reconciliation slice earns.
#:
#: WHAT CHANGED AND WHAT DID NOT. Every state replay holds open --
#: `PREPARED`, `ACKNOWLEDGED`, `REJECTED`, `AMBIGUOUS`, `UNRESOLVED` -- may
#: reach `TARGET_RESOLVED`, because there is an evidence rule that
#: justifies leaving them: an exact read of the target returning a status
#: this repository already trusts as final. THE SCHEMA SUPPORTS THAT
#: RECONCILER; IT IS NOT ONE.
#:
#: `ACKNOWLEDGED` AND `REJECTED` LEAVE BY THE SAME TWO EDGES. They settle
#: the MUTATION, never the target, so a crash between an answered DELETE
#: and its confirming read would otherwise leave an obligation nothing is
#: watching. The same exact target read either discharges them
#: (`TARGET_RESOLVED`) or records that it established nothing
#: (`UNRESOLVED`). An older build that meets one of these edges refuses it
#: as an illegal transition, which is the intended fail-closed downgrade.
#:
#: FOR THE SAME REASON THIS MODULE EXPORTS NO CANCEL "TERMINAL" SET. The
#: submit side derives terminality from "has no outgoing edges", which would
#: be actively wrong here and would read `AMBIGUOUS` as finished.
#:
#: `TARGET_RESOLVED` HAS NO OUTGOING EDGES EITHER, and for the opposite
#: reason -- it is the one member for which emptiness IS finality. Positive
#: evidence that an order can no longer fill is not something a later read
#: can withdraw.
CANCEL_LEGAL_TRANSITIONS: "Mapping[CancelJournalState, frozenset]" = {
    CancelJournalState.PREPARED: frozenset({
        CancelJournalState.ACKNOWLEDGED,
        CancelJournalState.REJECTED,
        CancelJournalState.AMBIGUOUS,
        CancelJournalState.UNRESOLVED,
        CancelJournalState.TARGET_RESOLVED,
    }),
    CancelJournalState.ACKNOWLEDGED: frozenset({
        CancelJournalState.UNRESOLVED,
        CancelJournalState.TARGET_RESOLVED,
    }),
    CancelJournalState.REJECTED: frozenset({
        CancelJournalState.UNRESOLVED,
        CancelJournalState.TARGET_RESOLVED,
    }),
    CancelJournalState.AMBIGUOUS: frozenset({
        CancelJournalState.UNRESOLVED,
        CancelJournalState.TARGET_RESOLVED,
    }),
    CancelJournalState.UNRESOLVED: frozenset({
        CancelJournalState.TARGET_RESOLVED,
    }),
    CancelJournalState.TARGET_RESOLVED: frozenset(),
}


CANCEL_PREPARED_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "cancel_id", "target_broker_order_id",
    "account_fingerprint", "mode", "created_at", "seq",
})

CANCEL_TRANSITION_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "cancel_id", "target_broker_order_id",
    "seq", "prev_state", "state", "transition_at", "last_observation",
})


def cancel_legal_transitions(state: "CancelJournalState") -> frozenset:
    """States reachable from *state* for a cancellation mutation."""
    _require_member(state, CancelJournalState, "state")
    return CANCEL_LEGAL_TRANSITIONS[state]


def _require_canonical_uuid(value: object, field: str) -> str:
    """
    Require canonical lower-case uuid TEXT, or raise.

    EXACT TYPE, NOT `isinstance`. A `str` subclass may override `__eq__`,
    `__hash__` or `__str__`, so the value compared during reconciliation
    need not be the value that was recorded -- and these two identifiers ARE
    the record's identity. `bool` is rejected before anything else because
    it is an `int` subclass. Nothing is ever coerced with `str()`.

    CANONICAL, NOT MERELY PARSEABLE. `uuid.UUID` accepts upper case, braces
    and a `urn:uuid:` prefix, all of which denote the same value but are
    different TEXT -- and the stored text is what the storage layer digests
    and what a reader compares. Storing a non-canonical spelling would let
    one target order acquire two record identities, so the stored form must
    already be the canonical one rather than being silently rewritten here.
    """
    if isinstance(value, bool) or type(value) is not str:
        raise JournalRecordError(
            f"{field} must be an exact str carrying a uuid, got "
            f"{type(value).__name__}. Coercing an arbitrary object would "
            f"let anything with a __str__ name a broker order."
        )
    try:
        parsed = _uuid.UUID(value)
    except Exception:
        raise JournalRecordError(
            f"{field} {value!r} is not a valid uuid. A malformed or "
            f"truncated identifier would name a different order, or none."
        ) from None
    if str(parsed) != value:
        raise JournalRecordError(
            f"{field} {value!r} is not the CANONICAL spelling of that uuid "
            f"({str(parsed)!r}). Two spellings of one order must not become "
            f"two record identities."
        )
    return value


def _require_account_fingerprint(value: object) -> str:
    """
    Require the journal's account fingerprint form.

    THE FINGERPRINT, NOT THE ACCOUNT ID. `MutationJournal` binds a file to
    an account by storing `account_fingerprint` -- a value DERIVED from the
    mode and the account identity by `mutation_journal.account_fingerprint`
    -- rather than the identifier itself, and that choice is deliberate. A
    cancel record repeats the SAME derived value, so per-record provenance
    costs no new identity material and can be compared directly against the
    header a future reader already has. This module neither derives it nor
    knows how it is derived; it validates the shape and stores the text.
    """
    if isinstance(value, bool) or type(value) is not str:
        raise JournalRecordError(
            f"account_fingerprint must be an exact str, got "
            f"{type(value).__name__}."
        )
    if not value or value != value.strip():
        raise JournalRecordError(
            f"account_fingerprint {value!r} must be non-empty and carry no "
            f"surrounding whitespace."
        )
    if len(value) != _FINGERPRINT_HEX_LENGTH or any(
            c not in "0123456789abcdef" for c in value):
        raise JournalRecordError(
            f"account_fingerprint {value!r} is not {_FINGERPRINT_HEX_LENGTH} "
            f"lower-case hex characters. It must be the value "
            f"`account_fingerprint()` produces, never a raw account id."
        )
    return value


#: Mirrors `mutation_journal.FINGERPRINT_HEX_LENGTH`. Duplicated as a literal
#: rather than imported because `mutation_journal` imports THIS module, and
#: importing back would create a cycle. A test pins the two together.
_FINGERPRINT_HEX_LENGTH: int = 32


def _require_paper_mode(value: object) -> "JournalMode":
    """
    Require `JournalMode.PAPER`.

    F17 protects PAPER only, and a durable record that could CLAIM LIVE
    would be a record asserting something this build must never do. LIVE is
    refused at the record layer as well as above it, so no future caller can
    produce one by accident.
    """
    _require_member(value, JournalMode, "mode")
    if value is not JournalMode.PAPER:
        raise JournalRecordError(
            f"mode must be {JournalMode.PAPER!r} for a cancellation record, "
            f"got {value!r}. F17 protects PAPER only."
        )
    return value


class CancelPreparedRecord(NamedTuple):
    """
    One durable commitment to attempt ONE cancellation.

    EXACTLY WHAT THIS RECORD ASSERTS, and nothing beyond it: this process
    durably committed to making AT MOST ONE cancellation attempt against
    broker order `target_broker_order_id`, under the account identified by
    `account_fingerprint`, in PAPER mode. Whether the broker was contacted
    is NOT knowable from this record -- that is the same crash-window
    honesty `JournalState.PREPARED` carries for a submission.

    IT DOES NOT ASSERT: that the broker was reached; that the cancellation
    was accepted; that the target order is cancelled, dead or even exists;
    that the target is still open; or that any retry is authorised.

    WHAT IS ABSENT IS PART OF THE CONTRACT. There is no `side`, `qty`,
    `notional`, `order_type`, `time_in_force`, `limit_price` or
    `client_order_id`, because a cancellation has none of them and a record
    that invented them would be lying in the one artifact a reconciler
    trusts. There is also no `trade_id` and no `symbol`: neither is cancel
    identity, a shutdown-time cancel may have no trade at all, and a future
    reconciler that wants the symbol can read the target order for it.
    """

    journal_schema: int
    #: LOCAL correlation identity, canonical uuid text. NEVER sent to the
    #: broker -- `DELETE /orders/{id}` has nowhere to carry it -- so it has
    #: strictly weaker evidentiary value than a submission's
    #: `client_order_id` and must never be used to ask the venue anything.
    cancel_id: str
    #: The venue's own id for the order being cancelled: the authoritative
    #: target, and the only handle a later reconciliation can read.
    target_broker_order_id: str
    account_fingerprint: str
    mode: "JournalMode"
    created_at: _datetime.datetime
    seq: int


class CancelTransitionRecord(NamedTuple):
    """
    One durable outcome for a cancellation mutation.

    CARRIES THE TARGET ID, DELIBERATELY. The submit transition carries only
    `client_order_id` because its `broker_order_id` is an OUTPUT -- the id
    of the order the submission created. A cancellation creates nothing; its
    target existed beforehand. Repeating `target_broker_order_id` here means
    a corruption that re-points an outcome at a different order is detectable
    from the record itself rather than only by cross-referencing the earlier
    PREPARED, which is exactly the class of damage a journal exists to catch.

    THERE IS NO `broker_order_id` FIELD, and that absence is the honest
    naming: a cancel produces no broker order, so a field of that name could
    only be read as one.
    """

    journal_schema: int
    cancel_id: str
    target_broker_order_id: str
    seq: int
    prev_state: CancelJournalState
    state: CancelJournalState
    transition_at: _datetime.datetime
    #: Bounded diagnostics only, reusing the submit side's `Observation`.
    #: Evidence for an operator, never part of identity.
    last_observation: Optional[Observation] = None


def _enum_from_value(raw: object, enum_cls: type, field: str):
    """
    Rebuild an enum member from its STORED VALUE, or raise.

    Mirrors the submit deserializers' local `_state` closure rather than
    replacing it: those live inside reviewed, pushed code and are not
    touched by this slice. An unknown value fails closed -- a record written
    by a newer build must not be silently reinterpreted by an older one.
    """
    try:
        return enum_cls(raw)
    except ValueError as exc:
        raise JournalRecordError(
            f"{field} {raw!r} is not a known {enum_cls.__name__} value "
            f"({sorted(m.value for m in enum_cls)}). Unknown values fail "
            f"closed."
        ) from exc


def _observation_from_raw(raw: object) -> Optional[Observation]:
    """
    Rebuild a bounded diagnostic `Observation`, or None.

    Reuses the submit side's `Observation` and its exact-key rule, so one
    diagnostic shape covers both record families and broker text cannot be
    parked in a cancel record any more freely than in a submission's.
    """
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise JournalRecordError(
            f"last_observation must be a mapping or None, got {raw!r} of "
            f"type {type(raw).__name__}."
        )
    _require_exact_keys(raw, OBSERVATION_KEYS, "observation")
    return _validate_observation(Observation(
        http_status=raw.get("http_status"),
        broker_code=raw.get("broker_code"),
        exception_type=raw.get("exception_type"),
        note=raw.get("note"),
    ))


def _validate_cancel_prepared(record: "CancelPreparedRecord") -> None:
    """Validate every field of a cancel PREPARED record, or raise."""
    if not isinstance(record, CancelPreparedRecord):
        raise JournalRecordError(
            f"record must be a CancelPreparedRecord, got {record!r} of type "
            f"{type(record).__name__}."
        )
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_canonical_uuid(record.cancel_id, "cancel_id")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_utc(record.created_at, "created_at")
    _require_positive_int(record.seq, "seq")
    if record.cancel_id == record.target_broker_order_id:
        raise JournalRecordError(
            "cancel_id and target_broker_order_id are the same value. The "
            "local correlation id and the venue's order id are different "
            "namespaces, and collapsing them would let a corrupted record "
            "read as self-consistent."
        )


def _validate_cancel_transition(record: "CancelTransitionRecord") -> None:
    """Validate every field of a cancel transition record, or raise."""
    if not isinstance(record, CancelTransitionRecord):
        raise JournalRecordError(
            f"record must be a CancelTransitionRecord, got {record!r} of "
            f"type {type(record).__name__}."
        )
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_canonical_uuid(record.cancel_id, "cancel_id")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _require_positive_int(record.seq, "seq")
    _require_member(record.prev_state, CancelJournalState, "prev_state")
    _require_member(record.state, CancelJournalState, "state")
    _require_utc(record.transition_at, "transition_at")
    _validate_observation(record.last_observation)
    if record.state not in CANCEL_LEGAL_TRANSITIONS[record.prev_state]:
        raise JournalRecordError(
            f"{record.prev_state.value} -> {record.state.value} is not a "
            f"legal cancellation transition. An edge absent from "
            f"CANCEL_LEGAL_TRANSITIONS fails loudly rather than being "
            f"assumed: the graph carries only the edges some evidence rule "
            f"has earned, and nothing has earned this one."
        )


def serialize_cancel_prepared(record: "CancelPreparedRecord") -> dict:
    """
    Render a cancel PREPARED record as JSON-compatible primitives.

    Enums become their VALUES and the timestamp becomes ISO-8601, matching
    the submit serializers exactly, so one canonicalisation rule covers
    every record type in the file. The storage layer digests this WHOLE
    mapping, which is why every field here -- `cancel_id`,
    `target_broker_order_id`, provenance, `seq`, `record_type` -- is covered
    against tampering without this module making any per-field decision, and
    without this module choosing or naming an integrity algorithm.
    """
    _validate_cancel_prepared(record)
    return {
        "journal_schema": record.journal_schema,
        "record_type": "cancel_prepared",
        "cancel_id": record.cancel_id,
        "target_broker_order_id": record.target_broker_order_id,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "created_at": record.created_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_cancel_prepared(
        mapping: Mapping[str, Any]) -> "CancelPreparedRecord":
    """
    Rebuild a `CancelPreparedRecord` from stored primitives.

    EXACT KEYS, BOTH WAYS. A missing key and an unknown key are equally
    fatal: the first would mean defaulting part of an identity, the second
    that the writer knew something this reader does not. Neither may be
    tolerated silently in a record that authorises a broker mutation.
    """
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored cancel_prepared record must be a mapping, got "
            f"{type(mapping).__name__}."
        )
    record_type = mapping.get("record_type")
    if record_type != "cancel_prepared":
        raise JournalRecordError(
            f"record_type must be 'cancel_prepared', got {record_type!r}. A "
            f"submission record must never parse as a cancellation."
        )
    _require_exact_keys(mapping, CANCEL_PREPARED_KEYS, "cancel_prepared")
    record = CancelPreparedRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        cancel_id=_require_canonical_uuid(mapping["cancel_id"], "cancel_id"),
        target_broker_order_id=_require_canonical_uuid(
            mapping["target_broker_order_id"], "target_broker_order_id"),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        created_at=_parse_utc(mapping["created_at"], "created_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_cancel_prepared(record)
    return record


def serialize_cancel_transition(record: "CancelTransitionRecord") -> dict:
    """Render a cancel transition record as JSON-compatible primitives."""
    _validate_cancel_transition(record)
    observation = record.last_observation
    return {
        "journal_schema": record.journal_schema,
        "record_type": "cancel_transition",
        "cancel_id": record.cancel_id,
        "target_broker_order_id": record.target_broker_order_id,
        "seq": record.seq,
        "prev_state": record.prev_state.value,
        "state": record.state.value,
        "transition_at": record.transition_at.isoformat(),
        "last_observation": (
            None if observation is None else {
                "http_status": observation.http_status,
                "broker_code": observation.broker_code,
                "exception_type": observation.exception_type,
                "note": observation.note,
            }
        ),
    }


def deserialize_cancel_transition(
        mapping: Mapping[str, Any]) -> "CancelTransitionRecord":
    """Rebuild a `CancelTransitionRecord` from stored primitives."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored cancel_transition record must be a mapping, got "
            f"{type(mapping).__name__}."
        )
    record_type = mapping.get("record_type")
    if record_type != "cancel_transition":
        raise JournalRecordError(
            f"record_type must be 'cancel_transition', got {record_type!r}."
        )
    _require_exact_keys(mapping, CANCEL_TRANSITION_KEYS, "cancel_transition")
    record = CancelTransitionRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        cancel_id=_require_canonical_uuid(mapping["cancel_id"], "cancel_id"),
        target_broker_order_id=_require_canonical_uuid(
            mapping["target_broker_order_id"], "target_broker_order_id"),
        seq=_require_positive_int(mapping["seq"], "seq"),
        prev_state=_enum_from_value(
            mapping["prev_state"], CancelJournalState, "prev_state"),
        state=_enum_from_value(
            mapping["state"], CancelJournalState, "state"),
        transition_at=_parse_utc(mapping["transition_at"], "transition_at"),
        last_observation=_observation_from_raw(
            mapping["last_observation"]),
    )
    _validate_cancel_transition(record)
    return record


# ===========================================================================
# RISK-BASELINE DURABLE RECORD (circuit-breaker L0)
# ===========================================================================
#
# WHAT THIS IS. The circuit breaker measures drawdown against three
# reference equities -- the start of the NYSE session, the start of the
# trading week and the high-water mark. Until now those lived only in
# `PositionTracker` memory, were never refreshed after startup, and (except
# the weekly one, via the advisory snapshot) were forgotten on restart, so
# the breaker could not see an intra-session loss at all. These records make
# the three baselines durable risk state, bound to the journal's account and
# mode like every other record in the file.
#
# WHAT THIS IS NOT. A baseline is NOT mutation debt. It describes no broker
# request, owes no reconciliation and never contributes to
# `RECONCILIATION_REQUIRED`: a journal holding only baselines replays exactly
# as safe as one holding none. It is also not a breaker HALT -- durable halt
# records are a later slice and deliberately absent here.
#
# ONE FAMILY, THREE KINDS, AND EACH KIND MOVES ONE WAY ONLY. A session
# baseline may only be replaced by one for a strictly LATER session, a week
# baseline by one for a strictly later week, and the peak only by a strictly
# HIGHER equity. The rule is a pure function below, shared verbatim by the
# writer (which refuses to append a successor replay would reject) and by
# replay (which refuses to read one), so the two can never disagree about
# what a well-formed history looks like.
#
# THE FIRST RECORD OF EACH KIND IS LABELLED `initial`, AND THAT LABEL IS THE
# COVERAGE DISCLOSURE. A baseline is the first ACCEPTED exact account reading
# of its period, which is not necessarily the period's open: the first-ever
# initialisation can happen mid-session, and losses before that reading are
# not covered. Nothing here backfills or invents historical equity.


class RiskBaselineKind(Enum):
    """Which reference equity a baseline record establishes."""

    #: First accepted exact account-equity reading of an NYSE session.
    SESSION_START = "session_start"
    #: First accepted exact reading of the first observed session of an
    #: NYSE trading week.
    WEEK_START = "week_start"
    #: A new high-water mark: strictly above every earlier peak record.
    PEAK = "peak"


class RiskBaselineOrigin(Enum):
    """Why a baseline record was written. Diagnostic AND validated."""

    #: The first record of its kind in this journal. Coverage starts HERE;
    #: losses before this reading are not measured.
    INITIAL = "initial"
    #: A session or week baseline for a strictly later period.
    ROLLOVER = "rollover"
    #: A peak record strictly above the previous peak.
    ADVANCE = "advance"


_RISK_ORIGINS_FOR_KIND = {
    RiskBaselineKind.SESSION_START: frozenset({RiskBaselineOrigin.INITIAL,
                                               RiskBaselineOrigin.ROLLOVER}),
    RiskBaselineKind.WEEK_START: frozenset({RiskBaselineOrigin.INITIAL,
                                            RiskBaselineOrigin.ROLLOVER}),
    RiskBaselineKind.PEAK: frozenset({RiskBaselineOrigin.INITIAL,
                                      RiskBaselineOrigin.ADVANCE}),
}


RISK_BASELINE_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "kind", "origin", "session", "week",
    "equity", "account_fingerprint", "mode", "observed_at", "seq",
})


class RiskBaselineRecord(NamedTuple):
    """
    One durable reference equity for the circuit breaker.

    `session` and `week` are the NYSE session in which the reading was
    accepted and that session's ISO week. For a PEAK they are context only;
    for SESSION_START and WEEK_START they are the identity of the period the
    baseline governs. `week` is always derived from `session`, never stated
    independently, and a record whose two disagree is refused.
    """

    journal_schema: int
    kind: RiskBaselineKind
    origin: RiskBaselineOrigin
    session: _datetime.date
    week: str
    equity: float
    account_fingerprint: str
    mode: "JournalMode"
    observed_at: _datetime.datetime
    seq: int


class RiskBaselineState(NamedTuple):
    """The latest durable baseline of each kind, or None if none exists."""

    session_start: Optional[RiskBaselineRecord] = None
    week_start: Optional[RiskBaselineRecord] = None
    peak: Optional[RiskBaselineRecord] = None


EMPTY_RISK_BASELINES = RiskBaselineState()

_BASELINE_FIELD = {
    RiskBaselineKind.SESSION_START: "session_start",
    RiskBaselineKind.WEEK_START: "week_start",
    RiskBaselineKind.PEAK: "peak",
}


def iso_week_key(session: _datetime.date) -> str:
    """
    The trading-week identity of *session*: its ISO year and week.

    ZERO-PADDED SO STRING ORDER IS CHRONOLOGICAL ORDER, which is what lets
    the successor rule compare weeks as text. NYSE weeks run Monday to
    Friday, so an ISO week (Monday start) never splits one.
    """
    if not isinstance(session, _datetime.date) or isinstance(
            session, _datetime.datetime):
        raise JournalRecordError(
            f"session must be a datetime.date, got {session!r}.")
    year, week, _ = session.isocalendar()
    return f"{year:04d}-W{week:02d}"


def _require_equity(value: object) -> float:
    """
    Require a finite, strictly positive account equity, or raise.

    `bool` is refused before anything else because it is an `int` subclass.
    Zero is refused too: a zero baseline makes every drawdown undefined, and
    silently storing one would disarm the breaker it exists to arm.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JournalRecordError(
            f"equity must be a real number, got {value!r} of type "
            f"{type(value).__name__}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise JournalRecordError(
            f"equity must be finite and strictly positive, got {value!r}.")
    return number


def _parse_session(value: object) -> _datetime.date:
    if type(value) is not str:
        raise JournalRecordError(
            f"session must be ISO date text, got {value!r}.")
    try:
        parsed = _datetime.date.fromisoformat(value)
    except ValueError:
        raise JournalRecordError(
            f"session {value!r} is not an ISO date.") from None
    if parsed.isoformat() != value:
        raise JournalRecordError(
            f"session {value!r} is not the canonical ISO spelling.")
    return parsed


def _validate_risk_baseline(record: "RiskBaselineRecord") -> None:
    """Validate every field of a risk-baseline record, or raise."""
    if not isinstance(record, RiskBaselineRecord):
        raise JournalRecordError(
            f"record must be a RiskBaselineRecord, got {type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_member(record.kind, RiskBaselineKind, "kind")
    _require_member(record.origin, RiskBaselineOrigin, "origin")
    if record.origin not in _RISK_ORIGINS_FOR_KIND[record.kind]:
        raise JournalRecordError(
            f"origin {record.origin.value} is not valid for a "
            f"{record.kind.value} baseline.")
    if record.week != iso_week_key(record.session):
        raise JournalRecordError(
            f"week {record.week!r} is not the ISO week of session "
            f"{record.session.isoformat()} ({iso_week_key(record.session)}).")
    _require_equity(record.equity)
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_utc(record.observed_at, "observed_at")
    _require_positive_int(record.seq, "seq")


def risk_baseline_successor_error(state: "RiskBaselineState",
                                  record: "RiskBaselineRecord"
                                  ) -> Optional[str]:
    """
    Why *record* cannot follow *state*, or None if it can. PURE.

    THE ONE-WAY RULES, IN ONE PLACE:

      * the first record of a kind must be INITIAL, and only the first;
      * SESSION_START may follow only for a strictly later session;
      * WEEK_START may follow only for a strictly later week;
      * PEAK may follow only with a strictly higher equity -- which is also
        what refuses a duplicate identical peak.

    A regression in any of these is not "the newer record wins": it means
    the clock, the calendar or the equity feed disagrees with history, and
    the honest answer is to refuse rather than let the breaker's reference
    move backwards.
    """
    current = getattr(state, _BASELINE_FIELD[record.kind])
    if current is None:
        if record.origin is not RiskBaselineOrigin.INITIAL:
            return (f"the first {record.kind.value} baseline must be "
                    f"'initial', got {record.origin.value!r}.")
        return None
    if record.origin is RiskBaselineOrigin.INITIAL:
        return (f"a {record.kind.value} baseline already exists (seq "
                f"{current.seq}); a second 'initial' is refused.")
    if record.kind is RiskBaselineKind.SESSION_START:
        if not record.session > current.session:
            return (f"session baseline for {record.session.isoformat()} "
                    f"does not follow {current.session.isoformat()}.")
    elif record.kind is RiskBaselineKind.WEEK_START:
        if not record.week > current.week:
            return (f"week baseline for {record.week} does not follow "
                    f"{current.week}.")
    else:
        if not record.equity > current.equity:
            return (f"peak {record.equity!r} does not exceed the current "
                    f"peak {current.equity!r}; the high-water mark only "
                    f"moves up.")
    return None


def apply_risk_baseline(state: "RiskBaselineState",
                        record: "RiskBaselineRecord") -> "RiskBaselineState":
    """Return *state* with *record* applied, or raise if it cannot follow."""
    error = risk_baseline_successor_error(state, record)
    if error is not None:
        raise JournalRecordError(error)
    return state._replace(**{_BASELINE_FIELD[record.kind]: record})


def serialize_risk_baseline(record: "RiskBaselineRecord") -> dict:
    """Render a risk-baseline record as JSON-compatible primitives."""
    _validate_risk_baseline(record)
    return {
        "journal_schema": record.journal_schema,
        "record_type": "risk_baseline",
        "kind": record.kind.value,
        "origin": record.origin.value,
        "session": record.session.isoformat(),
        "week": record.week,
        "equity": float(record.equity),
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "observed_at": record.observed_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_risk_baseline(
        mapping: Mapping[str, Any]) -> "RiskBaselineRecord":
    """Rebuild a `RiskBaselineRecord` from stored primitives. Exact keys."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored risk_baseline record must be a mapping, got "
            f"{type(mapping).__name__}.")
    if mapping.get("record_type") != "risk_baseline":
        raise JournalRecordError(
            f"record_type must be 'risk_baseline', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, RISK_BASELINE_KEYS, "risk_baseline")
    record = RiskBaselineRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        kind=_enum_from_value(mapping["kind"], RiskBaselineKind, "kind"),
        origin=_enum_from_value(mapping["origin"], RiskBaselineOrigin,
                                "origin"),
        session=_parse_session(mapping["session"]),
        week=mapping["week"],
        equity=_require_equity(mapping["equity"]),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        observed_at=_parse_utc(mapping["observed_at"], "observed_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_risk_baseline(record)
    return record


# ===========================================================================
# ACCEPTED RISK TRIP -- THE FIRST DURABLE HALT (circuit-breaker L2-B)
# ===========================================================================
#
# WHAT THIS IS. A `risk_trip_accepted` record says: the circuit breaker
# latched a trip into a HALTED status, and that trip was DURABLY ACCEPTED as
# a risk-halt obligation before anything consumed it. While one is
# unresolved the account is durably halted for risk purposes: replay restores
# the breaker to the recorded HALTED status on every restart.
#
# WHAT THIS IS NOT. It is not broker mutation debt and never contributes to
# `RECONCILIATION_REQUIRED`. It does not say a liquidation was attempted,
# that positions are flat, that orders were cancelled, or that anything was
# reconciled. It authorises no broker call. Later slices own those facts.
#
# AT MOST ONE, AND NOTHING RESOLVES IT YET. There is no resolution record in
# this slice, so the only valid durable states are "no accepted trip" and
# "one unresolved accepted trip". A second record -- identical or not -- is
# refused by the same pure rule in the writer and in replay.
#
# THE SOURCE TRIP KEY IDENTIFIES THE IN-MEMORY TRIP, NOT A JOURNAL ROW. It is
# a digest, computed by the storage layer, over `risk_trip_key_material`: the
# trip's immutable facts and the journal's provenance. It deliberately
# excludes `trip_seq` (a per-process counter that restarts at 1) and the
# journal `seq` (a row position). The writer and replay both require the
# stored key to equal the digest of the record's own facts.


class RiskTripStatus(Enum):
    """
    The HALTED statuses a trip can be accepted for.

    Mirrors the HALTED members of `risk_manager.CircuitBreakerStatus` by
    VALUE (a test pins the two together). Defined here rather than imported
    because the record layer must not depend on the breaker. CLEAR and the
    REDUCED statuses are not trips and are not representable.
    """

    HALTED_DAILY = "halted_daily"
    HALTED_WEEKLY = "halted_weekly"
    HALTED_PEAK = "halted_peak"


RISK_TRIP_ACCEPTED_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "source_trip_key", "status",
    "daily_dd", "weekly_dd", "peak_dd", "trip_at", "trip_seq",
    "account_fingerprint", "mode", "accepted_at", "seq",
})

_SOURCE_TRIP_KEY_VERSION: str = "risk-trip-source-key-v1"
_SOURCE_TRIP_KEY_HEX_LENGTH: int = 64


class RiskTripAcceptedRecord(NamedTuple):
    """
    One durably accepted circuit-breaker trip.

    `trip_at` is the trip's own latch time (`TripEvent.at`, epoch seconds)
    and part of its identity. `trip_seq` is DIAGNOSTIC ONLY. `accepted_at`
    is when the acceptance was written.
    """

    journal_schema: int
    source_trip_key: str
    status: RiskTripStatus
    daily_dd: float
    weekly_dd: float
    peak_dd: float
    trip_at: float
    trip_seq: int
    account_fingerprint: str
    mode: "JournalMode"
    accepted_at: _datetime.datetime
    seq: int


def _require_drawdown(value: object, field: str) -> float:
    """
    Require a drawdown in the breaker's domain: a finite fraction in
    (-1, 0]. Gains are clamped to 0 upstream, and equity is positive, so a
    loss can approach but never reach -100%. `bool` is refused first.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise JournalRecordError(
            f"{field} must be a real number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or not (-1.0 < number <= 0.0):
        raise JournalRecordError(
            f"{field} must be a finite drawdown in (-1, 0], got {value!r}.")
    return number


def _require_trip_time(value: object) -> float:
    if isinstance(value, bool) or type(value) is not float:
        raise JournalRecordError(
            f"trip_at must be an exact float of epoch seconds, got "
            f"{value!r}.")
    if not math.isfinite(value) or value <= 0.0:
        raise JournalRecordError(
            f"trip_at must be finite and positive, got {value!r}.")
    return value


def risk_trip_key_material(*, account_fingerprint: str, mode: "JournalMode",
                           status: RiskTripStatus, daily_dd: float,
                           weekly_dd: float, peak_dd: float,
                           trip_at: float) -> dict:
    """
    The exact facts that identify one latched in-memory trip. PURE.

    The account fingerprint, the exact journal mode, the HALTED status, the
    three drawdowns and the latch time, with every float rendered by
    `float.hex()` -- exact and free of decimal rounding. `trip_seq` is
    deliberately NOT an input. The storage layer
    (`mutation_journal.risk_trip_source_key`) digests this; this module
    picks no digest.
    """
    _require_account_fingerprint(account_fingerprint)
    _require_member(mode, JournalMode, "mode")
    _require_member(status, RiskTripStatus, "status")
    return {
        "v": _SOURCE_TRIP_KEY_VERSION,
        "account_fingerprint": account_fingerprint,
        "mode": mode.value,
        "status": status.value,
        "daily_dd": _require_drawdown(daily_dd, "daily_dd").hex(),
        "weekly_dd": _require_drawdown(weekly_dd, "weekly_dd").hex(),
        "peak_dd": _require_drawdown(peak_dd, "peak_dd").hex(),
        "trip_at": _require_trip_time(trip_at).hex(),
    }


def _validate_risk_trip_accepted(record: "RiskTripAcceptedRecord") -> None:
    """Validate every field. The key's SHAPE here; its digest in storage."""
    if not isinstance(record, RiskTripAcceptedRecord):
        raise JournalRecordError(
            f"record must be a RiskTripAcceptedRecord, got "
            f"{type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_member(record.status, RiskTripStatus, "status")
    for field in ("daily_dd", "weekly_dd", "peak_dd"):
        _require_drawdown(getattr(record, field), field)
    _require_trip_time(record.trip_at)
    _require_positive_int(record.trip_seq, "trip_seq")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_utc(record.accepted_at, "accepted_at")
    _require_positive_int(record.seq, "seq")
    key = record.source_trip_key
    if isinstance(key, bool) or type(key) is not str \
            or len(key) != _SOURCE_TRIP_KEY_HEX_LENGTH \
            or any(c not in "0123456789abcdef" for c in key):
        raise JournalRecordError(
            f"source_trip_key must be {_SOURCE_TRIP_KEY_HEX_LENGTH} "
            f"lower-case hex characters, got {key!r}.")


def risk_trip_successor_error(current: Optional["RiskTripAcceptedRecord"],
                              record: "RiskTripAcceptedRecord"
                              ) -> Optional[str]:
    """
    Why *record* cannot follow *current*, or None if it can. PURE.

    Shared verbatim by the writer and by replay. With no resolution record
    in this slice, an unresolved accepted trip admits no successor at all:
    a duplicate of the same trip is a second physical claim, and a
    different trip would be a second concurrent obligation.
    """
    if current is None:
        return None
    if current.source_trip_key == record.source_trip_key:
        return (f"the same source trip is already accepted (seq "
                f"{current.seq}); a duplicate acceptance is refused.")
    return (f"an unresolved accepted risk trip already exists (seq "
            f"{current.seq}); a second, different accepted trip is refused.")


def serialize_risk_trip_accepted(record: "RiskTripAcceptedRecord") -> dict:
    """Render an accepted-trip record as JSON-compatible primitives."""
    _validate_risk_trip_accepted(record)
    return {
        "journal_schema": record.journal_schema,
        "record_type": "risk_trip_accepted",
        "source_trip_key": record.source_trip_key,
        "status": record.status.value,
        "daily_dd": float(record.daily_dd),
        "weekly_dd": float(record.weekly_dd),
        "peak_dd": float(record.peak_dd),
        "trip_at": record.trip_at,
        "trip_seq": record.trip_seq,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "accepted_at": record.accepted_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_risk_trip_accepted(
        mapping: Mapping[str, Any]) -> "RiskTripAcceptedRecord":
    """Rebuild a `RiskTripAcceptedRecord` from stored primitives. Exact keys."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored risk_trip_accepted record must be a mapping, got "
            f"{type(mapping).__name__}.")
    if mapping.get("record_type") != "risk_trip_accepted":
        raise JournalRecordError(
            f"record_type must be 'risk_trip_accepted', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, RISK_TRIP_ACCEPTED_KEYS, "risk_trip_accepted")
    record = RiskTripAcceptedRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        source_trip_key=mapping["source_trip_key"],
        status=_enum_from_value(mapping["status"], RiskTripStatus, "status"),
        daily_dd=_require_drawdown(mapping["daily_dd"], "daily_dd"),
        weekly_dd=_require_drawdown(mapping["weekly_dd"], "weekly_dd"),
        peak_dd=_require_drawdown(mapping["peak_dd"], "peak_dd"),
        trip_at=_require_trip_time(mapping["trip_at"]),
        trip_seq=_require_positive_int(mapping["trip_seq"], "trip_seq"),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        accepted_at=_parse_utc(mapping["accepted_at"], "accepted_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_risk_trip_accepted(record)
    return record


# ---------------------------------------------------------------------------
# Durable liquidation intent (circuit-breaker L2-D1)
# ---------------------------------------------------------------------------
#
# ONE RECORD, AND IT IS MUTATION INTENT. A `liquidation_prepared` row says a
# process durably committed to ONE bulk liquidation attempt for ONE accepted
# trip. Once it is on disk, whether the venue ever saw the request is
# UNKNOWN to every later reader -- including when the writing process
# crashed before any broker call -- so replay treats it as outstanding until
# a later, separately reviewed slice records how it was resolved. That is
# what separates it from `risk_trip_accepted`, which is HALT state and never
# debt.
#
# NOT A STATE MACHINE YET. There is no sent, acknowledged, ambiguous,
# reconciled or re-arm record. This family is the PREPARED step only, and it
# must not be read as the complete liquidation lifecycle.
#
# THE ATTEMPT ID IS CORRELATION, NOT IDEMPOTENCY. It is a digest of the
# attempt's own bound facts, so a reader can check it was not stated
# independently of them. It proves nothing about what the venue did, and
# nothing here makes a resend safe.


class LiquidationOperation(Enum):
    """
    The bulk operation a liquidation attempt commits to. ONE MEMBER.

        `close_all_positions` with open orders cancelled is the only operation
    the legacy helper performs, and the only one a durable intent may name.
    A different operation is a different decision and needs its own review,
    so it is unrepresentable rather than merely unused.
    """

    CLOSE_ALL_POSITIONS = "close_all_positions"


LIQUIDATION_PREPARED_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "attempt_id", "source_trip_key",
    "trip_record_seq", "status", "account_fingerprint", "mode", "operation",
    "cancel_open_orders", "prepared_at", "seq",
})

_LIQUIDATION_ATTEMPT_ID_VERSION: str = "liquidation-attempt-id-v1"
_LIQUIDATION_ATTEMPT_ID_HEX_LENGTH: int = 64


class LiquidationPreparedRecord(NamedTuple):
    """
    One durable commitment to attempt ONE bulk liquidation for ONE trip.

    Bound to the accepted trip by its source key, its durable journal
    sequence and its exact HALT status; to the journal by account
    fingerprint and mode; and to a fixed operation with `cancel_open_orders`
    exactly True -- the broker request's `cancel_orders=True`. The field is
    NOT named after that broker keyword on purpose: journal code must never
    name a broker mutator, and `cancel_orders` is one. `attempt_id` is the
    digest of those facts.
    """

    journal_schema: int
    attempt_id: str
    source_trip_key: str
    trip_record_seq: int
    status: RiskTripStatus
    account_fingerprint: str
    mode: "JournalMode"
    operation: LiquidationOperation
    cancel_open_orders: bool
    prepared_at: _datetime.datetime
    seq: int


def _require_hex_key(value: object, field: str, length: int) -> str:
    if isinstance(value, bool) or type(value) is not str \
            or len(value) != length \
            or any(c not in "0123456789abcdef" for c in value):
        raise JournalRecordError(
            f"{field} must be {length} lower-case hex characters, got "
            f"{value!r}.")
    return value


def _require_cancel_open_orders_true(value: object) -> bool:
    """Exactly `True`. Not truthy, not 1, not omitted."""
    if value is not True:
        raise JournalRecordError(
            f"cancel_open_orders must be exactly True for a liquidation attempt, "
            f"got {value!r}. Liquidating without cancelling open orders "
            f"could leave an order that re-opens exposure.")
    return value


def liquidation_attempt_key_material(*, source_trip_key: str,
                                     trip_record_seq: int,
                                     status: RiskTripStatus,
                                     account_fingerprint: str,
                                     mode: "JournalMode",
                                     operation: LiquidationOperation,
                                     cancel_open_orders: bool) -> dict:
    """
    The exact facts one liquidation attempt id is derived from. PURE.

    `prepared_at` and the row's own `seq` are deliberately NOT inputs: the
    id names the attempt's obligation, not when or where it was written.
    The storage layer (`mutation_journal.liquidation_attempt_id`) digests
    this; this module picks no digest.
    """
    _require_hex_key(source_trip_key, "source_trip_key",
                     _SOURCE_TRIP_KEY_HEX_LENGTH)
    _require_positive_int(trip_record_seq, "trip_record_seq")
    _require_member(status, RiskTripStatus, "status")
    _require_account_fingerprint(account_fingerprint)
    _require_paper_mode(mode)
    _require_member(operation, LiquidationOperation, "operation")
    _require_cancel_open_orders_true(cancel_open_orders)
    return {
        "v": _LIQUIDATION_ATTEMPT_ID_VERSION,
        "source_trip_key": source_trip_key,
        "trip_record_seq": trip_record_seq,
        "status": status.value,
        "account_fingerprint": account_fingerprint,
        "mode": mode.value,
        "operation": operation.value,
        "cancel_open_orders": True,
    }


def _validate_liquidation_prepared(record: "LiquidationPreparedRecord"
                                   ) -> None:
    """Validate every field. The id's SHAPE here; its digest in storage."""
    if type(record) is not LiquidationPreparedRecord:
        raise JournalRecordError(
            f"record must be exactly a LiquidationPreparedRecord, got "
            f"{type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_hex_key(record.attempt_id, "attempt_id",
                     _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH)
    _require_hex_key(record.source_trip_key, "source_trip_key",
                     _SOURCE_TRIP_KEY_HEX_LENGTH)
    _require_positive_int(record.trip_record_seq, "trip_record_seq")
    _require_member(record.status, RiskTripStatus, "status")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_member(record.operation, LiquidationOperation, "operation")
    _require_cancel_open_orders_true(record.cancel_open_orders)
    _require_utc(record.prepared_at, "prepared_at")
    _require_positive_int(record.seq, "seq")
    if record.seq <= record.trip_record_seq:
        raise JournalRecordError(
            f"a liquidation attempt (seq {record.seq}) must follow the "
            f"accepted trip it liquidates for (seq "
            f"{record.trip_record_seq}).")


def liquidation_prepared_error(
        trip: Optional["RiskTripAcceptedRecord"],
        current: Optional["LiquidationPreparedRecord"],
        record: "LiquidationPreparedRecord") -> Optional[str]:
    """
    Why *record* cannot be durably prepared now, or None if it can. PURE.

    Shared verbatim by the writer and by replay, so the two can never
    disagree about what a valid liquidation intent is. *trip* is the
    journal's authoritative accepted trip; *current* is any attempt already
    durable for it.
    """
    if trip is None:
        return ("no durably accepted risk trip exists; a liquidation attempt "
                "has nothing to liquidate for.")
    if record.source_trip_key != trip.source_trip_key:
        return ("the attempt names a different source trip than the "
                "journal's accepted trip.")
    if record.trip_record_seq != trip.seq:
        return (f"the attempt binds trip sequence {record.trip_record_seq}, "
                f"but the accepted trip is at seq {trip.seq}.")
    if record.status is not trip.status:
        return (f"the attempt claims HALT status {record.status.value!r}, "
                f"but the accepted trip is {trip.status.value!r}.")
    if record.account_fingerprint != trip.account_fingerprint:
        return "the attempt belongs to a different account than the trip."
    if record.mode is not trip.mode:
        return "the attempt belongs to a different mode than the trip."
    if current is not None:
        if current.attempt_id == record.attempt_id:
            return (f"a liquidation attempt for this trip is already durable "
                    f"(seq {current.seq}); a duplicate PREPARED is refused, "
                    f"identical or not.")
        return (f"a different liquidation attempt for this trip is already "
                f"durable (seq {current.seq}); a conflicting PREPARED is "
                f"refused.")
    return None


def serialize_liquidation_prepared(record: "LiquidationPreparedRecord"
                                   ) -> dict:
    """Render a liquidation-prepared record as JSON-compatible primitives."""
    _validate_liquidation_prepared(record)
    return {
        "journal_schema": record.journal_schema,
        "record_type": "liquidation_prepared",
        "attempt_id": record.attempt_id,
        "source_trip_key": record.source_trip_key,
        "trip_record_seq": record.trip_record_seq,
        "status": record.status.value,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "operation": record.operation.value,
        "cancel_open_orders": True,
        "prepared_at": record.prepared_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_liquidation_prepared(
        mapping: Mapping[str, Any]) -> "LiquidationPreparedRecord":
    """Rebuild a `LiquidationPreparedRecord` from stored primitives."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored liquidation_prepared record must be a mapping, got "
            f"{type(mapping).__name__}.")
    if mapping.get("record_type") != "liquidation_prepared":
        raise JournalRecordError(
            f"record_type must be 'liquidation_prepared', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, LIQUIDATION_PREPARED_KEYS,
                        "liquidation_prepared")
    record = LiquidationPreparedRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        attempt_id=_require_hex_key(
            mapping["attempt_id"], "attempt_id",
            _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH),
        source_trip_key=_require_hex_key(
            mapping["source_trip_key"], "source_trip_key",
            _SOURCE_TRIP_KEY_HEX_LENGTH),
        trip_record_seq=_require_positive_int(
            mapping["trip_record_seq"], "trip_record_seq"),
        status=_enum_from_value(mapping["status"], RiskTripStatus, "status"),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        operation=_enum_from_value(mapping["operation"], LiquidationOperation,
                                   "operation"),
        cancel_open_orders=_require_cancel_open_orders_true(mapping["cancel_open_orders"]),
        prepared_at=_parse_utc(mapping["prepared_at"], "prepared_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_liquidation_prepared(record)
    return record


# ---------------------------------------------------------------------------
# Liquidation outcome (circuit-breaker L2-D2A)
# ---------------------------------------------------------------------------
#
# ONE OUTCOME PER PREPARED, AND IT NEVER CLEARS DEBT. A `liquidation_outcome`
# row records what the process OBSERVED after its one bulk attempt. Every
# member below leaves the attempt outstanding: replay keeps it in the
# liquidation-debt tuple, the PREPARED reservation is never released, no new
# attempt becomes eligible, and nothing re-arms the breaker. Resolution is a
# later, separately reviewed reconciliation slice.
#
# THE EVIDENCE OBLIGATION IS THE LATER BOUNDARY'S, NOT THIS MODULE'S. This
# layer validates SHAPE and CONSISTENCY. Deciding which member a real broker
# answer earns -- in particular REJECTED -- is broker-error classification,
# which does not exist yet; the rules it must follow are on each member.


class LiquidationOutcomeState(Enum):
    """
    What the process observed after its one bulk liquidation attempt.

    NONE OF THESE IS RESOLUTION, and no member is terminal debt-clearing.
    """

    #: A bulk answer was received and parsed into a bounded, valid set of
    #: per-position observations (possibly EMPTY or PARTIAL). It does NOT
    #: prove any fill, that the account is flat, that orders were cancelled,
    #: or that the risk obligation is complete. An order id proves a close
    #: order was accepted, not executed.
    ACKNOWLEDGED = "acknowledged"
    #: EXPLICIT evidence that the WHOLE operation was refused before it was
    #: applied. Reserved: never inferred from an arbitrary exception, and a
    #: status code alone is not sufficient evidence. The record requires a
    #: 4xx observation as a necessary shape, not as a sufficient proof.
    REJECTED = "rejected"
    #: The request may have had broker effect, and the evidence is not
    #: enough to say what. The conservative default for anything unclear,
    #: including an answer too large to record faithfully.
    AMBIGUOUS = "ambiguous"


class LiquidationPositionResult(Enum):
    """
    One per-position entry's classification. MIRRORS, by VALUE, the bulk
    parser's `CloseOutcome` (a test pins the two together); defined here
    because the record layer must not import the broker client.
    """

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    MALFORMED = "malformed"


class LiquidationMalformation(Enum):
    """
    The parser's FIXED malformation tokens, mirrored by value (a test pins
    this set to the literals in `alpaca_client._parse_close_entry`). An
    unknown token fails closed rather than being stored as free text.
    """

    ENTRY_VALIDATION_FAILED = "entry_validation_failed"
    UNEXPECTED_ENTRY_TYPE = "unexpected_entry_type"
    MISSING_STATUS = "missing_status"
    SUCCESS_STATUS_WITHOUT_ORDER = "success_status_without_order"
    MISSING_ORDER_ID = "missing_order_id"
    MISSING_BODY_ORDER_ID = "missing_body_order_id"
    ORDER_ID_MISMATCH = "order_id_mismatch"
    SYMBOL_MISMATCH = "symbol_mismatch"
    FAILURE_STATUS_WITHOUT_DETAILS = "failure_status_without_details"


#: The most per-position observations one outcome record may carry. Chosen
#: so a worst-case record (every entry at the symbol bound) still frames
#: under the journal's `MAX_RECORD_BYTES` (a test pins that). An answer with
#: MORE entries cannot be recorded faithfully, so the later boundary must
#: record AMBIGUOUS rather than drop or truncate evidence.
MAX_LIQUIDATION_OBSERVATIONS: int = 16

#: The longest symbol text one observation may carry. Refused, not cut.
MAX_LIQUIDATION_SYMBOL_TEXT: int = 32

LIQUIDATION_OBSERVATION_KEYS: frozenset = frozenset({
    "result", "symbol", "http_status", "order_id", "failure_code", "reason",
})

LIQUIDATION_EVIDENCE_KEYS: frozenset = frozenset({
    "http_status", "broker_code", "exception_type",
})

LIQUIDATION_OUTCOME_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "attempt_id", "prepared_seq",
    "source_trip_key", "trip_record_seq", "status", "account_fingerprint",
    "mode", "outcome", "observations", "evidence", "observed_at", "seq",
})


class LiquidationPositionObservation(NamedTuple):
    """
    One bounded per-position fact, in the parser's own terms.

    No broker message text: `failure_code` is the structured code, `reason`
    a fixed token. `order_id` is the close order's canonical uuid and proves
    only that a close order was accepted.
    """

    result: LiquidationPositionResult
    symbol: Optional[str]
    http_status: Optional[int]
    order_id: Optional[str] = None
    failure_code: Optional[int] = None
    reason: Optional[LiquidationMalformation] = None


class LiquidationEvidence(NamedTuple):
    """
    Bounded whole-operation evidence for a REJECTED or AMBIGUOUS outcome.

    NARROWER THAN `Observation`, ON PURPOSE: there is no free-text field at
    all. `exception_type` is a CLASS NAME, refused unless it is a dotted
    Python identifier, so no message, body or credential can be parked in
    it. Diagnostic only -- never an authority about what the broker did.
    """

    http_status: Optional[int] = None
    broker_code: Optional[int] = None
    exception_type: Optional[str] = None


class LiquidationOutcomeRecord(NamedTuple):
    """
    The one recorded outcome for one durable liquidation attempt.

    CARRIED, AND REQUIRED TO EQUAL THE PREPARED: `attempt_id`,
    `prepared_seq` (the PREPARED's journal seq), `source_trip_key`,
    `trip_record_seq`, `status` (exact HALT), `account_fingerprint`, `mode`.
    OBTAINED FROM THE PREPARED, NOT REPEATED: `operation` and
    `cancel_open_orders` -- fixed single values that the `attempt_id` digest
    already binds, so equality of `attempt_id` binds them too.
    """

    journal_schema: int
    attempt_id: str
    prepared_seq: int
    source_trip_key: str
    trip_record_seq: int
    status: RiskTripStatus
    account_fingerprint: str
    mode: "JournalMode"
    outcome: LiquidationOutcomeState
    observations: Tuple[LiquidationPositionObservation, ...]
    evidence: Optional[LiquidationEvidence]
    observed_at: _datetime.datetime
    seq: int


def _require_symbol_text(value: object, *, required: bool) -> Optional[str]:
    if value is None and not required:
        return None
    if type(value) is not str or not value or value != value.strip():
        raise JournalRecordError(
            f"symbol must be a non-empty exact str without surrounding "
            f"whitespace, got {value!r}.")
    if len(value) > MAX_LIQUIDATION_SYMBOL_TEXT:
        raise JournalRecordError(
            f"symbol is {len(value)} characters, over the "
            f"{MAX_LIQUIDATION_SYMBOL_TEXT} limit; refused, not truncated.")
    return value


def _validate_liquidation_observation(
        obs: object) -> LiquidationPositionObservation:
    """Every field and every per-result consistency rule, or raise."""
    if type(obs) is not LiquidationPositionObservation:
        raise JournalRecordError(
            f"observation must be exactly a LiquidationPositionObservation, "
            f"got {type(obs).__name__}.")
    _require_member(obs.result, LiquidationPositionResult, "result")
    status = _require_optional_int(obs.http_status, "http_status")
    failure_code = _require_optional_int(obs.failure_code, "failure_code")
    if obs.reason is not None:
        _require_member(obs.reason, LiquidationMalformation, "reason")
    if obs.result is LiquidationPositionResult.SUCCEEDED:
        _require_symbol_text(obs.symbol, required=True)
        if status is None or not (200 <= status < 300):
            raise JournalRecordError(
                f"a SUCCEEDED observation needs a 2xx http_status, got "
                f"{status!r}.")
        _require_canonical_uuid(obs.order_id, "order_id")
        if failure_code is not None or obs.reason is not None:
            raise JournalRecordError(
                "a SUCCEEDED observation carries no failure_code and no "
                "reason.")
    elif obs.result is LiquidationPositionResult.FAILED:
        _require_symbol_text(obs.symbol, required=False)
        if status is None or 200 <= status < 300:
            raise JournalRecordError(
                f"a FAILED observation needs a non-2xx http_status, got "
                f"{status!r}.")
        if obs.order_id is not None or obs.reason is not None:
            raise JournalRecordError(
                "a FAILED observation carries no order_id and no reason.")
    else:
        _require_symbol_text(obs.symbol, required=False)
        if obs.reason is None:
            raise JournalRecordError(
                "a MALFORMED observation must carry its fixed reason.")
        if obs.order_id is not None or failure_code is not None:
            raise JournalRecordError(
                "a MALFORMED observation carries no order_id and no "
                "failure_code.")
        if obs.reason is LiquidationMalformation.MISSING_STATUS \
                and status is not None:
            raise JournalRecordError(
                "a missing_status observation cannot carry an http_status.")
    return obs


def _validate_liquidation_evidence(value: object
                                   ) -> Optional[LiquidationEvidence]:
    if value is None:
        return None
    if type(value) is not LiquidationEvidence:
        raise JournalRecordError(
            f"evidence must be exactly a LiquidationEvidence or None, got "
            f"{type(value).__name__}.")
    _require_optional_int(value.http_status, "http_status")
    _require_optional_int(value.broker_code, "broker_code")
    name = _require_optional_str(value.exception_type, "exception_type",
                                 max_length=MAX_OBSERVATION_TEXT)
    if name is not None and not all(
            part.isidentifier() for part in name.split(".")):
        raise JournalRecordError(
            f"exception_type must be an exception CLASS NAME (a dotted "
            f"identifier), got {name!r}. Messages are never recorded.")
    return value


def _validate_liquidation_outcome(record: "LiquidationOutcomeRecord") -> None:
    """Validate every field. Shape and consistency only; never evidence."""
    if type(record) is not LiquidationOutcomeRecord:
        raise JournalRecordError(
            f"record must be exactly a LiquidationOutcomeRecord, got "
            f"{type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_hex_key(record.attempt_id, "attempt_id",
                     _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH)
    _require_positive_int(record.prepared_seq, "prepared_seq")
    _require_hex_key(record.source_trip_key, "source_trip_key",
                     _SOURCE_TRIP_KEY_HEX_LENGTH)
    _require_positive_int(record.trip_record_seq, "trip_record_seq")
    _require_member(record.status, RiskTripStatus, "status")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_member(record.outcome, LiquidationOutcomeState, "outcome")
    _require_utc(record.observed_at, "observed_at")
    _require_positive_int(record.seq, "seq")
    if not (record.trip_record_seq < record.prepared_seq < record.seq):
        raise JournalRecordError(
            f"an outcome (seq {record.seq}) must follow its PREPARED (seq "
            f"{record.prepared_seq}), which must follow its trip (seq "
            f"{record.trip_record_seq}).")
    obs = record.observations
    if type(obs) is not tuple:
        raise JournalRecordError(
            f"observations must be a tuple, got {type(obs).__name__}.")
    if len(obs) > MAX_LIQUIDATION_OBSERVATIONS:
        raise JournalRecordError(
            f"{len(obs)} observations exceed the "
            f"{MAX_LIQUIDATION_OBSERVATIONS} limit; evidence is never "
            f"dropped or truncated -- an answer this large must be recorded "
            f"as AMBIGUOUS.")
    for item in obs:
        _validate_liquidation_observation(item)
    evidence = _validate_liquidation_evidence(record.evidence)
    if record.outcome is LiquidationOutcomeState.ACKNOWLEDGED:
        if evidence is not None:
            raise JournalRecordError(
                "an ACKNOWLEDGED outcome carries its per-position "
                "observations, not an evidence observation.")
    else:
        if obs:
            raise JournalRecordError(
                f"a {record.outcome.value.upper()} outcome carries no "
                f"per-position observations.")
        if record.outcome is LiquidationOutcomeState.REJECTED:
            status = None if evidence is None else evidence.http_status
            if status is None or not (400 <= status < 500):
                raise JournalRecordError(
                    "a REJECTED outcome must carry explicit evidence with a "
                    "4xx http_status. That shape is necessary, not "
                    "sufficient: REJECTED is reserved for a whole-operation "
                    "refusal before application.")


def liquidation_outcome_error(
        attempt: Optional["LiquidationPreparedRecord"],
        current: Optional["LiquidationOutcomeRecord"],
        record: "LiquidationOutcomeRecord") -> Optional[str]:
    """
    Why *record* cannot be the attempt's outcome now, or None. PURE.

    Shared verbatim by the writer and by replay. PREPARED -> exactly one
    outcome; a second one, identical or conflicting, is refused.
    """
    if attempt is None:
        return "no durable liquidation PREPARED exists for this outcome."
    if record.attempt_id != attempt.attempt_id:
        return "the outcome names a different attempt than the PREPARED."
    if record.prepared_seq != attempt.seq:
        return (f"the outcome binds PREPARED seq {record.prepared_seq}, but "
                f"the PREPARED is at seq {attempt.seq}.")
    if record.source_trip_key != attempt.source_trip_key:
        return "the outcome names a different source trip than the PREPARED."
    if record.trip_record_seq != attempt.trip_record_seq:
        return "the outcome binds a different trip sequence than the PREPARED."
    if record.status is not attempt.status:
        return (f"the outcome claims HALT status {record.status.value!r}, but "
                f"the PREPARED is {attempt.status.value!r}.")
    if record.account_fingerprint != attempt.account_fingerprint:
        return "the outcome belongs to a different account than the PREPARED."
    if record.mode is not attempt.mode:
        return "the outcome belongs to a different mode than the PREPARED."
    if current is not None:
        if current.outcome is record.outcome:
            return (f"an outcome for this attempt is already durable (seq "
                    f"{current.seq}); a duplicate is refused, identical or "
                    f"not.")
        return (f"a different outcome ({current.outcome.value!r}) for this "
                f"attempt is already durable (seq {current.seq}); a "
                f"conflicting outcome is refused.")
    return None


def _serialize_liquidation_observation(
        obs: LiquidationPositionObservation) -> dict:
    return {
        "result": obs.result.value,
        "symbol": obs.symbol,
        "http_status": obs.http_status,
        "order_id": obs.order_id,
        "failure_code": obs.failure_code,
        "reason": None if obs.reason is None else obs.reason.value,
    }


def serialize_liquidation_outcome(record: "LiquidationOutcomeRecord"
                                  ) -> dict:
    """Render a liquidation-outcome record as JSON-compatible primitives."""
    _validate_liquidation_outcome(record)
    evidence = record.evidence
    return {
        "journal_schema": record.journal_schema,
        "record_type": "liquidation_outcome",
        "attempt_id": record.attempt_id,
        "prepared_seq": record.prepared_seq,
        "source_trip_key": record.source_trip_key,
        "trip_record_seq": record.trip_record_seq,
        "status": record.status.value,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "outcome": record.outcome.value,
        "observations": [_serialize_liquidation_observation(o)
                         for o in record.observations],
        "evidence": None if evidence is None else {
            "http_status": evidence.http_status,
            "broker_code": evidence.broker_code,
            "exception_type": evidence.exception_type,
        },
        "observed_at": record.observed_at.isoformat(),
        "seq": record.seq,
    }


def _liquidation_observation_from_raw(
        raw: object) -> LiquidationPositionObservation:
    if not isinstance(raw, Mapping):
        raise JournalRecordError(
            f"a stored observation must be a mapping, got "
            f"{type(raw).__name__}.")
    _require_exact_keys(raw, LIQUIDATION_OBSERVATION_KEYS,
                        "liquidation observation")
    reason = raw["reason"]
    return _validate_liquidation_observation(LiquidationPositionObservation(
        result=_enum_from_value(raw["result"], LiquidationPositionResult,
                                "result"),
        symbol=raw["symbol"],
        http_status=raw["http_status"],
        order_id=raw["order_id"],
        failure_code=raw["failure_code"],
        reason=(None if reason is None else _enum_from_value(
            reason, LiquidationMalformation, "reason")),
    ))


def _liquidation_evidence_from_raw(raw: object
                                   ) -> Optional[LiquidationEvidence]:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise JournalRecordError(
            f"stored evidence must be a mapping or None, got "
            f"{type(raw).__name__}.")
    _require_exact_keys(raw, LIQUIDATION_EVIDENCE_KEYS, "liquidation evidence")
    return _validate_liquidation_evidence(LiquidationEvidence(
        http_status=raw["http_status"], broker_code=raw["broker_code"],
        exception_type=raw["exception_type"]))


def deserialize_liquidation_outcome(
        mapping: Mapping[str, Any]) -> "LiquidationOutcomeRecord":
    """Rebuild a `LiquidationOutcomeRecord` from stored primitives."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored liquidation_outcome record must be a mapping, got "
            f"{type(mapping).__name__}.")
    if mapping.get("record_type") != "liquidation_outcome":
        raise JournalRecordError(
            f"record_type must be 'liquidation_outcome', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, LIQUIDATION_OUTCOME_KEYS,
                        "liquidation_outcome")
    raw_obs = mapping["observations"]
    if type(raw_obs) is not list:
        raise JournalRecordError(
            f"stored observations must be a list, got "
            f"{type(raw_obs).__name__}.")
    if len(raw_obs) > MAX_LIQUIDATION_OBSERVATIONS:
        raise JournalRecordError(
            f"{len(raw_obs)} stored observations exceed the "
            f"{MAX_LIQUIDATION_OBSERVATIONS} limit.")
    record = LiquidationOutcomeRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        attempt_id=_require_hex_key(
            mapping["attempt_id"], "attempt_id",
            _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH),
        prepared_seq=_require_positive_int(
            mapping["prepared_seq"], "prepared_seq"),
        source_trip_key=_require_hex_key(
            mapping["source_trip_key"], "source_trip_key",
            _SOURCE_TRIP_KEY_HEX_LENGTH),
        trip_record_seq=_require_positive_int(
            mapping["trip_record_seq"], "trip_record_seq"),
        status=_enum_from_value(mapping["status"], RiskTripStatus, "status"),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        outcome=_enum_from_value(mapping["outcome"], LiquidationOutcomeState,
                                 "outcome"),
        observations=tuple(_liquidation_observation_from_raw(o)
                           for o in raw_obs),
        evidence=_liquidation_evidence_from_raw(mapping["evidence"]),
        observed_at=_parse_utc(mapping["observed_at"], "observed_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_liquidation_outcome(record)
    return record


# ---------------------------------------------------------------------------
# Liquidation recovery observation (circuit-breaker L2-R1)
# ---------------------------------------------------------------------------
#
# EVIDENCE, NEVER RESOLUTION. A `liquidation_recovery_observation` row records
# what ONE read-only lookup of ONE close order established, some time after
# the attempt's outcome. Every member below is NON-RESOLVING: replay keeps the
# attempt in the liquidation-debt tuple, the PREPARED reservation is never
# released, no authority is restored, HALT is untouched and no new attempt
# becomes eligible -- whatever the observed status, and however many orders
# were observed.
#
# A TERMINAL CLOSE ORDER IS A FACT ABOUT THAT ORDER ONLY. It does not
# establish that the account is flat, that open orders were cancelled, that
# no broker effect is pending, or that the bulk operation's own uncertainty
# is resolved. So there is deliberately no terminality, flatness, inventory,
# resolution or operator-override field here, and none is derived.
#
# ATTRIBUTION IS THE JOURNAL'S, NEVER THE CALLER'S. The only order a record
# may name is one the authoritative ACKNOWLEDGED outcome already holds as a
# SUCCEEDED entry, exactly once. A PREPARED alone, an outcome with no such
# entry, a REJECTED or AMBIGUOUS outcome, or an id the outcome does not hold
# yields no observation at all: those attempts stay blocking without invented
# per-order evidence.
#
# NO IDENTITY BEYOND THE SEQUENCE. Two reads of one order are two pieces of
# evidence, appended at two sequences. Nothing deduplicates them, nothing
# infers that a status only moves forward, and nothing here is a broker
# idempotency key.


class LiquidationLookupDisposition(Enum):
    """
    What one exact close-order lookup established. MIRRORS, by VALUE, the
    client's `OrderLookupOutcome` (a test pins the two together); defined
    here because the record layer must not import the broker client.

    NONE OF THESE IS RESOLUTION. FOUND does not mean the order is dead,
    ABSENT is not terminality, and neither INCONCLUSIVE nor
    PERMANENT_FAILURE says anything about whether the order exists.
    """

    FOUND = "found"
    ABSENT = "absent"
    INCONCLUSIVE = "inconclusive"
    PERMANENT_FAILURE = "permanent_failure"


class LiquidationOrderStatus(Enum):
    """
    The observed status of a FOUND close order, in a CLOSED vocabulary.

    The named members are exactly this build's recognised order statuses
    -- `order_executor._FILLED_STATUSES`, `_TERMINAL_DEAD_STATUSES` and
    `cancel_reconciler._KNOWN_LIVE_STATUSES`, pinned by a test -- so the
    record cannot quietly know more or fewer statuses than the code that
    will one day read it. Anything else -- missing, empty, non-string or a
    value this build has never seen -- is UNRECOGNIZED, never free text and
    never a guess.

    A STATUS IS NOT A CONCLUSION. Even `filled` or `canceled` here describes
    that one order at that one read; this record never says so, and replay
    never treats it as clearing anything.
    """

    NEW = "new"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    PENDING_CANCEL = "pending_cancel"
    PENDING_REPLACE = "pending_replace"
    REPLACED = "replaced"
    SUSPENDED = "suspended"
    STOPPED = "stopped"
    DONE_FOR_DAY = "done_for_day"
    FILLED = "filled"
    CANCELED = "canceled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"
    #: Missing, empty, non-string or unknown. Establishes nothing.
    UNRECOGNIZED = "unrecognized"


#: The venue's structured "order not found" code. The NECESSARY shape of an
#: ABSENT observation, mirrored from `alpaca_client.ORDER_NOT_FOUND_BROKER_CODE`
#: (a test pins the two) because the record layer must not import the client.
#: Necessary, not sufficient: ABSENT is still not terminality.
_ORDER_NOT_FOUND_BROKER_CODE: int = 40410000

LIQUIDATION_RECOVERY_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "attempt_id", "prepared_seq",
    "outcome_seq", "source_trip_key", "trip_record_seq", "status",
    "account_fingerprint", "mode", "order_id", "disposition", "order_symbol",
    "order_status", "evidence", "observed_at", "seq",
})


class LiquidationRecoveryObservationRecord(NamedTuple):
    """
    One read-only lookup of one attributed close order. NON-RESOLVING.

    CARRIED, AND REQUIRED TO EQUAL THE PREPARED: `attempt_id`,
    `prepared_seq`, `source_trip_key`, `trip_record_seq`, `status` (exact
    HALT), `account_fingerprint`, `mode`. REQUIRED TO EQUAL THE OUTCOME:
    `outcome_seq`. `order_id` must be one SUCCEEDED entry of that outcome.

    FOUND carries `order_symbol` (which must equal the outcome entry's) and
    `order_status`; every other disposition carries neither. `evidence` is
    the lookup's bounded diagnostics -- never on FOUND, required on ABSENT
    with HTTP 404 and the not-found code. `observed_at` is when the lookup
    answered, no earlier than the outcome it follows.
    """

    journal_schema: int
    attempt_id: str
    prepared_seq: int
    outcome_seq: int
    source_trip_key: str
    trip_record_seq: int
    status: RiskTripStatus
    account_fingerprint: str
    mode: "JournalMode"
    order_id: str
    disposition: LiquidationLookupDisposition
    order_symbol: Optional[str]
    order_status: Optional[LiquidationOrderStatus]
    evidence: Optional[LiquidationEvidence]
    observed_at: _datetime.datetime
    seq: int


def _validate_liquidation_recovery(
        record: "LiquidationRecoveryObservationRecord") -> None:
    """Validate every field. Shape and consistency only; never meaning."""
    if type(record) is not LiquidationRecoveryObservationRecord:
        raise JournalRecordError(
            f"record must be exactly a LiquidationRecoveryObservationRecord, "
            f"got {type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_hex_key(record.attempt_id, "attempt_id",
                     _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH)
    _require_positive_int(record.prepared_seq, "prepared_seq")
    _require_positive_int(record.outcome_seq, "outcome_seq")
    _require_hex_key(record.source_trip_key, "source_trip_key",
                     _SOURCE_TRIP_KEY_HEX_LENGTH)
    _require_positive_int(record.trip_record_seq, "trip_record_seq")
    _require_member(record.status, RiskTripStatus, "status")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_canonical_uuid(record.order_id, "order_id")
    _require_member(record.disposition, LiquidationLookupDisposition,
                    "disposition")
    _require_utc(record.observed_at, "observed_at")
    _require_positive_int(record.seq, "seq")
    if not (record.trip_record_seq < record.prepared_seq
            < record.outcome_seq < record.seq):
        raise JournalRecordError(
            f"a recovery observation (seq {record.seq}) must follow its "
            f"outcome (seq {record.outcome_seq}), which must follow its "
            f"PREPARED (seq {record.prepared_seq}) and trip (seq "
            f"{record.trip_record_seq}).")
    evidence = _validate_liquidation_evidence(record.evidence)
    if record.disposition is LiquidationLookupDisposition.FOUND:
        _require_symbol_text(record.order_symbol, required=True)
        _require_member(record.order_status, LiquidationOrderStatus,
                        "order_status")
        if evidence is not None:
            raise JournalRecordError(
                "a FOUND observation carries the order's identity and "
                "status, not lookup-failure evidence.")
        return
    if record.order_symbol is not None or record.order_status is not None:
        raise JournalRecordError(
            f"a {record.disposition.value.upper()} observation returned no "
            f"order, so it carries no order_symbol and no order_status.")
    if record.disposition is LiquidationLookupDisposition.ABSENT:
        if evidence is None or evidence.http_status != 404 \
                or evidence.broker_code != _ORDER_NOT_FOUND_BROKER_CODE:
            raise JournalRecordError(
                f"an ABSENT observation must carry evidence with HTTP 404 "
                f"and broker code {_ORDER_NOT_FOUND_BROKER_CODE}. That shape "
                f"is necessary, not sufficient -- and ABSENT is still not "
                f"terminality.")


def liquidation_recovery_error(
        attempt: Optional["LiquidationPreparedRecord"],
        outcome: Optional["LiquidationOutcomeRecord"],
        record: "LiquidationRecoveryObservationRecord") -> Optional[str]:
    """
    Why *record* cannot be appended now, or None if it can. PURE.

    Shared verbatim by the writer and by replay. Unlike the outcome rule,
    there is NO "already recorded" refusal: a later read of the same order
    is new evidence, and nothing here assumes a status only moves forward.
    """
    if attempt is None:
        return "no durable liquidation PREPARED exists for this observation."
    if outcome is None:
        return ("the attempt has no durable outcome, so no close order is "
                "attributable to it; a PREPARED-only attempt stays blocking "
                "without per-order observations.")
    if record.attempt_id != attempt.attempt_id:
        return "the observation names a different attempt than the PREPARED."
    if record.prepared_seq != attempt.seq:
        return (f"the observation binds PREPARED seq {record.prepared_seq}, "
                f"but the PREPARED is at seq {attempt.seq}.")
    if record.source_trip_key != attempt.source_trip_key:
        return ("the observation names a different source trip than the "
                "PREPARED.")
    if record.trip_record_seq != attempt.trip_record_seq:
        return ("the observation binds a different trip sequence than the "
                "PREPARED.")
    if record.status is not attempt.status:
        return (f"the observation claims HALT status "
                f"{record.status.value!r}, but the PREPARED is "
                f"{attempt.status.value!r}.")
    if record.account_fingerprint != attempt.account_fingerprint:
        return ("the observation belongs to a different account than the "
                "PREPARED.")
    if record.mode is not attempt.mode:
        return ("the observation belongs to a different mode than the "
                "PREPARED.")
    if record.outcome_seq != outcome.seq:
        return (f"the observation binds outcome seq {record.outcome_seq}, but "
                f"the outcome is at seq {outcome.seq}.")
    if outcome.outcome is not LiquidationOutcomeState.ACKNOWLEDGED:
        return (f"the outcome is {outcome.outcome.value!r}, which attributes "
                f"no close order; the attempt stays blocking without "
                f"per-order observations.")
    entries = [o for o in outcome.observations
               if o.result is LiquidationPositionResult.SUCCEEDED
               and o.order_id == record.order_id]
    if not entries:
        return ("the order id is not a SUCCEEDED close order in the "
                "attempt's outcome; a caller cannot attribute an order to "
                "the attempt.")
    if len(entries) > 1:
        return ("the order id appears in more than one SUCCEEDED outcome "
                "entry, so which position it closes is ambiguous; no "
                "observation is attributed.")
    if record.disposition is LiquidationLookupDisposition.FOUND \
            and record.order_symbol != entries[0].symbol:
        return ("the FOUND order's symbol does not match the outcome entry "
                "that attributes this order id; the identity is refused.")
    if record.observed_at < outcome.observed_at:
        return ("the observation is timestamped before the outcome it "
                "follows.")
    return None


def apply_liquidation_recovery(
        latest: Tuple["LiquidationRecoveryObservationRecord", ...],
        record: "LiquidationRecoveryObservationRecord"
        ) -> Tuple["LiquidationRecoveryObservationRecord", ...]:
    """
    The LATEST observation per attributed order, after *record*. PURE.

    LATEST BY SEQUENCE, NOT BY STATUS. Nothing here compares statuses or
    keeps the "best" one; a later read simply replaces an earlier one in
    this summary. Earlier reads stay on disk as history -- this is a bounded
    view (at most one per SUCCEEDED outcome entry, so at most
    `MAX_LIQUIDATION_OBSERVATIONS`), not a copy of it. Sorted by order id so
    the writer and replay build byte-identical tuples.
    """
    kept = tuple(o for o in latest if o.order_id != record.order_id)
    return tuple(sorted(kept + (record,), key=lambda o: o.order_id))


def serialize_liquidation_recovery(
        record: "LiquidationRecoveryObservationRecord") -> dict:
    """Render a recovery observation as JSON-compatible primitives."""
    _validate_liquidation_recovery(record)
    evidence = record.evidence
    return {
        "journal_schema": record.journal_schema,
        "record_type": "liquidation_recovery_observation",
        "attempt_id": record.attempt_id,
        "prepared_seq": record.prepared_seq,
        "outcome_seq": record.outcome_seq,
        "source_trip_key": record.source_trip_key,
        "trip_record_seq": record.trip_record_seq,
        "status": record.status.value,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "order_id": record.order_id,
        "disposition": record.disposition.value,
        "order_symbol": record.order_symbol,
        "order_status": (None if record.order_status is None
                         else record.order_status.value),
        "evidence": None if evidence is None else {
            "http_status": evidence.http_status,
            "broker_code": evidence.broker_code,
            "exception_type": evidence.exception_type,
        },
        "observed_at": record.observed_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_liquidation_recovery(
        mapping: Mapping[str, Any]) -> "LiquidationRecoveryObservationRecord":
    """Rebuild a `LiquidationRecoveryObservationRecord` from primitives."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored liquidation_recovery_observation record must be a "
            f"mapping, got {type(mapping).__name__}.")
    if mapping.get("record_type") != "liquidation_recovery_observation":
        raise JournalRecordError(
            f"record_type must be 'liquidation_recovery_observation', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, LIQUIDATION_RECOVERY_KEYS,
                        "liquidation_recovery_observation")
    order_status = mapping["order_status"]
    record = LiquidationRecoveryObservationRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        attempt_id=_require_hex_key(
            mapping["attempt_id"], "attempt_id",
            _LIQUIDATION_ATTEMPT_ID_HEX_LENGTH),
        prepared_seq=_require_positive_int(
            mapping["prepared_seq"], "prepared_seq"),
        outcome_seq=_require_positive_int(
            mapping["outcome_seq"], "outcome_seq"),
        source_trip_key=_require_hex_key(
            mapping["source_trip_key"], "source_trip_key",
            _SOURCE_TRIP_KEY_HEX_LENGTH),
        trip_record_seq=_require_positive_int(
            mapping["trip_record_seq"], "trip_record_seq"),
        status=_enum_from_value(mapping["status"], RiskTripStatus, "status"),
        account_fingerprint=_require_account_fingerprint(
            mapping["account_fingerprint"]),
        mode=_require_paper_mode(
            _enum_from_value(mapping["mode"], JournalMode, "mode")),
        order_id=_require_canonical_uuid(mapping["order_id"], "order_id"),
        disposition=_enum_from_value(
            mapping["disposition"], LiquidationLookupDisposition,
            "disposition"),
        order_symbol=mapping["order_symbol"],
        order_status=(None if order_status is None else _enum_from_value(
            order_status, LiquidationOrderStatus, "order_status")),
        evidence=_liquidation_evidence_from_raw(mapping["evidence"]),
        observed_at=_parse_utc(mapping["observed_at"], "observed_at"),
        seq=_require_positive_int(mapping["seq"], "seq"),
    )
    _validate_liquidation_recovery(record)
    return record


# ---------------------------------------------------------------------------
# Submission recovery observation (F17 Slice D) -- DURABLE EVIDENCE, UNWIRED
# ---------------------------------------------------------------------------
#
# ONE READ-ONLY LOOKUP OF ONE SUBMISSION OBLIGATION, RECORDED. A separate
# record family, NOT a submission transition: it never moves an intent's
# state, never enters a debt tuple, never clears anything, and no production
# caller writes it yet. Every kind -- even TERMINAL_FILLED -- leaves the
# obligation exactly as blocking as it was.
#
# THREE STRUCTURES, KEPT SEPARATE ON PURPOSE (design B1):
#
#   * the LATEST observation per intent -- a diagnostic summary, replaced by
#     each later read, never consulted for ownership;
#   * the OBSERVATION OWNER INDEX `broker_order_id -> client_order_id` --
#     every id ever attributed by a consistent observation, for the life of
#     the journal. Entries are never removed or replaced, so a later ID-less
#     read cannot erase a reservation. Bounded by the number of unique ids
#     recorded, not by a constant;
#   * each intent's ESTABLISHED broker id -- from its transitions or from its
#     one observation reservation. `broker_ownership_error` keeps the two
#     from ever disagreeing.
#
# LEGACY COMPATIBILITY, STATED EXACTLY (design B2, option iii). Journals can
# already hold one broker id on two intents through transitions alone, and
# today's writer and replay accept that. This family does NOT make broker
# ids repository-wide unique: transition-versus-transition duplicates keep
# their current behaviour. What it refuses is any conflict in which at least
# one side is an OBSERVATION. A journal with no observation records behaves
# exactly as before.
#
# PREPARED BINDING (design B3). `prepared_digest` is a versioned,
# domain-separated SHA-256 over the canonical bytes of the PREPARED payload
# exactly as framed (sequence included). It is CONTENT BINDING ONLY: not
# authentication -- anyone able to fabricate records can compute it -- and
# not journal-instance identity -- two journals with identical PREPARED
# content produce identical digests. The digest itself is computed by the
# storage layer, which owns the canonical encoder; this module compares it.
#
# SIZE (final design §5). Every field below has an exact type and a finite
# domain, so a permitted record frames to at most
# `MAX_SUBMISSION_OBSERVATION_FRAME_BYTES`, far under the journal's
# `MAX_RECORD_BYTES`. Out-of-domain input is REFUSED -- never truncated,
# clamped, wrapped, nulled or relabelled -- and type and range are checked
# before anything encodes a value.


class SubmissionObservationKind(Enum):
    """
    What one exact lookup established. MIRRORS, by VALUE, the observer's
    `ObservationKind` (a test pins the two); defined here because the record
    layer must not import the observer. EVERY MEMBER LEAVES THE OBLIGATION
    BLOCKING.
    """

    TERMINAL_FILLED = "terminal_filled"
    TERMINAL_DEAD = "terminal_dead"
    WORKING = "working"
    UNKNOWN_STATUS = "unknown_status"
    INCONSISTENT_FIELDS = "inconsistent_fields"
    ABSENT = "absent"
    LOOKUP_INCONCLUSIVE = "lookup_inconclusive"
    LOOKUP_PERMANENT_FAILURE = "lookup_permanent_failure"


class SubmissionOrderStatus(Enum):
    """
    The observed status of a FOUND, consistent order, in a CLOSED vocabulary
    equal to `order_executor._FILLED_STATUSES`, `_TERMINAL_DEAD_STATUSES`,
    `cancel_reconciler._KNOWN_LIVE_STATUSES` and UNRECOGNIZED (a test pins
    it). A dedicated enum rather than the liquidation one, so the two
    families can never be widened through each other. A status is not a
    conclusion.
    """

    NEW = "new"
    ACCEPTED = "accepted"
    PARTIALLY_FILLED = "partially_filled"
    PENDING_CANCEL = "pending_cancel"
    PENDING_REPLACE = "pending_replace"
    REPLACED = "replaced"
    SUSPENDED = "suspended"
    STOPPED = "stopped"
    DONE_FOR_DAY = "done_for_day"
    FILLED = "filled"
    CANCELED = "canceled"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"
    #: The status the observer could not recognise. Establishes nothing.
    UNRECOGNIZED = "unrecognized"


class OwnershipSource(Enum):
    """Which kind of record is claiming a broker order id."""

    OBSERVATION = "observation"
    TRANSITION = "transition"


#: The observer's closed vocabulary of compared-field names (a test pins it).
SUBMISSION_MISMATCH_FIELDS: frozenset = frozenset({
    "client_order_id", "filled_avg_price", "filled_qty", "id",
    "limit_price", "order", "qty", "side", "stop_price", "symbol",
    "time_in_force", "type",
})

SUBMISSION_OBSERVATION_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "client_order_id", "prepared_seq",
    "prepared_digest", "observed_state", "account_fingerprint", "mode",
    "kind", "broker_order_id", "candidate_broker_order_id", "order_status",
    "filled_quantity", "mismatched_fields", "evidence", "observed_at", "seq",
})

SUBMISSION_EVIDENCE_KEYS: frozenset = frozenset({
    "http_status", "broker_code", "exception_type",
})

#: HTTP status domain: exactly what CPython's `http.client` admits, so no
#: status a real response can carry is refused.
SUBMISSION_HTTP_STATUS_MIN: int = 100
SUBMISSION_HTTP_STATUS_MAX: int = 999
#: Broker-code domain: signed 64-bit. Wide enough to store any plausible
#: venue code VERBATIM; an unrepresentable one is refused, never nulled.
SUBMISSION_BROKER_CODE_MIN: int = -(2 ** 63)
SUBMISSION_BROKER_CODE_MAX: int = 2 ** 63 - 1
#: Ceiling on this family's sequence fields. A journal this long is
#: physically unreachable; the bound exists only to make the frame provable,
#: and applies to this record type alone.
MAX_SUBMISSION_OBSERVATION_SEQ: int = 2 ** 63 - 1
#: The conservative complete-frame bound (final design §5.1): payload 1067 +
#: envelope 58 + newline 1. A test re-derives it from the field domains and
#: frames the maximal record of every kind against it.
MAX_SUBMISSION_OBSERVATION_FRAME_BYTES: int = 1126
#: Domain of `observed_at` text: canonical `isoformat()` of an aware UTC
#: datetime, at most `9999-12-31T23:59:59.999999+00:00`.
MAX_SUBMISSION_OBSERVED_AT_TEXT: int = 32

#: Mirrors `mutation_journal.FIRST_RECORD_SEQ`, duplicated for the same
#: import-cycle reason as `_FINGERPRINT_HEX_LENGTH`; a test pins the two.
_SUBMISSION_FIRST_RECORD_SEQ: int = 2

# WHOLE-STRING, ASCII-ONLY CHARACTER DOMAINS, checked character by character
# (no `re`: this module's imports are pinned). A `re.match(...$)` would
# accept a trailing newline and `str.isidentifier()` accepts non-ASCII
# letters; neither shortcut is used. Every permitted character needs no JSON
# escape, so encoded length is length + 2.
_ASCII_LOWER = frozenset("abcdefghijklmnopqrstuvwxyz")
_ASCII_UPPER = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ASCII_DIGITS = frozenset("0123456789")
#: client_order_id: `[a-z0-9-]{1,128}`.
_SUBMISSION_CLIENT_ORDER_ID_DOMAIN = (
    _ASCII_LOWER | _ASCII_DIGITS | frozenset("-"), None, 1, 128)
#: prepared_digest: `[0-9a-f]{64}`.
_SUBMISSION_DIGEST_DOMAIN = (
    _ASCII_DIGITS | frozenset("abcdef"), None, 64, 64)
#: exception class name: `[A-Za-z_][A-Za-z0-9_.]{0,63}`.
_SUBMISSION_EXCEPTION_NAME_DOMAIN = (
    _ASCII_LOWER | _ASCII_UPPER | _ASCII_DIGITS | frozenset("_."),
    _ASCII_LOWER | _ASCII_UPPER | frozenset("_"), 1, 64)

_SUBMISSION_FOUND_KINDS: frozenset = frozenset({
    SubmissionObservationKind.TERMINAL_FILLED,
    SubmissionObservationKind.TERMINAL_DEAD,
    SubmissionObservationKind.WORKING,
    SubmissionObservationKind.UNKNOWN_STATUS,
})

_SUBMISSION_STATUSES_FOR_KIND: "Mapping[SubmissionObservationKind, frozenset]" = {
    SubmissionObservationKind.TERMINAL_FILLED: frozenset({
        SubmissionOrderStatus.FILLED}),
    SubmissionObservationKind.TERMINAL_DEAD: frozenset({
        SubmissionOrderStatus.CANCELED, SubmissionOrderStatus.CANCELLED,
        SubmissionOrderStatus.EXPIRED, SubmissionOrderStatus.REJECTED}),
    SubmissionObservationKind.WORKING: frozenset({
        SubmissionOrderStatus.NEW, SubmissionOrderStatus.ACCEPTED,
        SubmissionOrderStatus.PARTIALLY_FILLED,
        SubmissionOrderStatus.PENDING_CANCEL,
        SubmissionOrderStatus.PENDING_REPLACE,
        SubmissionOrderStatus.REPLACED, SubmissionOrderStatus.SUSPENDED,
        SubmissionOrderStatus.STOPPED, SubmissionOrderStatus.DONE_FOR_DAY}),
    SubmissionObservationKind.UNKNOWN_STATUS: frozenset({
        SubmissionOrderStatus.UNRECOGNIZED}),
}

_SUBMISSION_PERMANENT_FAILURE_HTTP: frozenset = frozenset({
    400, 401, 403, 422})


class SubmissionLookupEvidence(NamedTuple):
    """
    Bounded lookup diagnostics. ALWAYS PRESENT on the record; each field is
    None when the lookup supplied nothing. Exception CLASS NAME only, never
    its message.
    """

    http_status: Optional[int] = None
    broker_code: Optional[int] = None
    exception_type: Optional[str] = None


class SubmissionRecoveryObservationRecord(NamedTuple):
    """
    One read-only lookup of one submission obligation. NON-RESOLVING.

    BOUND to the intent's PREPARED by `prepared_seq` AND `prepared_digest`,
    and to its state at this point in the file by `observed_state`, which
    must be a reconciliation state. `observed_at` is the caller's clock --
    diagnostic only; the journal sequence is the sole trusted order.
    """

    journal_schema: int
    client_order_id: str
    prepared_seq: int
    prepared_digest: str
    observed_state: JournalState
    account_fingerprint: str
    mode: "JournalMode"
    kind: SubmissionObservationKind
    broker_order_id: Optional[str]
    candidate_broker_order_id: Optional[str]
    order_status: Optional[SubmissionOrderStatus]
    filled_quantity: Optional[float]
    mismatched_fields: Tuple[str, ...]
    evidence: SubmissionLookupEvidence
    observed_at: _datetime.datetime
    seq: int


class SubmissionObservationState(NamedTuple):
    """
    What this family has established so far. IMMUTABLE; rebuilt per append.

    `latest` is the diagnostic summary (one per intent, sorted by
    client_order_id). `owners` and `reservations` are the two directions of
    the permanent observation ownership index: GROW-ONLY, never consulted
    for debt, and never derived from `latest`.

    `candidates` (F17 S1 Stage 1, IDX-a) is the CHECK-ONLY candidate
    history: every non-null `candidate_broker_order_id` an INCONSISTENT
    observation ever recorded, mapped to the client_order_ids that named
    it. GROW-ONLY and never ownership: no observation or transition
    accept/refuse rule reads it. Only the S1 determination checks and
    derived suitability do.
    """

    latest: Tuple[SubmissionRecoveryObservationRecord, ...] = ()
    owners: Mapping[str, str] = MappingProxyType({})
    reservations: Mapping[str, str] = MappingProxyType({})
    candidates: Mapping[str, frozenset] = MappingProxyType({})


EMPTY_SUBMISSION_OBSERVATIONS = SubmissionObservationState()


def _require_exact_int(value: object, field: str, low: int, high: int) -> int:
    """
    An EXACT `int` within [low, high]. `bool`, int subclasses, floats such as
    `404.0` and numeric strings are refused by TYPE before any comparison,
    so none of them can satisfy an equality check like the ABSENT shape.
    """
    if type(value) is not int:
        raise JournalRecordError(
            f"{field} must be an exact int, got {type(value).__name__}. "
            f"Booleans, floats and strings are refused, never coerced.")
    if value < low or value > high:
        raise JournalRecordError(
            f"{field} is outside its domain [{low}, {high}]. It is refused "
            f"rather than clamped, wrapped or nulled.")
    return value


def _require_ascii_text(value: object, field: str, domain) -> str:
    """
    An EXACT `str` whose EVERY character is in *domain*'s ASCII alphabet
    (and whose first is in its leading alphabet, if any), within its length
    bounds. Whole-string by construction: there is no anchor to get wrong.
    """
    alphabet, leading, min_length, max_length = domain
    if type(value) is not str:
        raise JournalRecordError(
            f"{field} must be an exact str, got {type(value).__name__}.")
    if not (min_length <= len(value) <= max_length) \
            or any(c not in alphabet for c in value) \
            or (leading is not None and value[0] not in leading):
        raise JournalRecordError(
            f"{field} is outside its ASCII domain (length {min_length}.."
            f"{max_length}, restricted characters). It is refused rather "
            f"than escaped, trimmed or truncated.")
    return value


def _require_filled_quantity(value: object) -> float:
    """An exact, finite, non-negative float; negative zero is refused."""
    if type(value) is not float:
        raise JournalRecordError(
            f"filled_quantity must be an exact float, got "
            f"{type(value).__name__}. An int is refused rather than "
            f"normalised: it would change type across a round trip.")
    if not math.isfinite(value):
        raise JournalRecordError("filled_quantity must be finite.")
    if value < 0.0 or math.copysign(1.0, value) < 0.0:
        raise JournalRecordError(
            f"filled_quantity must be >= 0 with a positive sign, got "
            f"{value!r}. Negative zero is refused, not normalised.")
    return value


def _require_observed_at(value: object) -> _datetime.datetime:
    """An exact aware-UTC datetime whose canonical text fits its domain."""
    if type(value) is not _datetime.datetime:
        raise JournalRecordError(
            f"observed_at must be an exact datetime, got "
            f"{type(value).__name__}.")
    _require_utc(value, "observed_at")
    text = value.isoformat()
    if len(text) > MAX_SUBMISSION_OBSERVED_AT_TEXT or not text.isascii():
        raise JournalRecordError(
            f"observed_at text {text!r} is outside its domain.")
    return value


def _validate_submission_evidence(value: object) -> SubmissionLookupEvidence:
    if type(value) is not SubmissionLookupEvidence:
        raise JournalRecordError(
            f"evidence must be exactly a SubmissionLookupEvidence, got "
            f"{type(value).__name__}.")
    if value.http_status is not None:
        _require_exact_int(value.http_status, "evidence.http_status",
                           SUBMISSION_HTTP_STATUS_MIN,
                           SUBMISSION_HTTP_STATUS_MAX)
    if value.broker_code is not None:
        _require_exact_int(value.broker_code, "evidence.broker_code",
                           SUBMISSION_BROKER_CODE_MIN,
                           SUBMISSION_BROKER_CODE_MAX)
    if value.exception_type is not None:
        _require_ascii_text(value.exception_type, "evidence.exception_type",
                            _SUBMISSION_EXCEPTION_NAME_DOMAIN)
    return value


def _validate_mismatched_fields(value: object) -> Tuple[str, ...]:
    if type(value) is not tuple:
        raise JournalRecordError(
            f"mismatched_fields must be a tuple, got {type(value).__name__}.")
    for name in value:
        if type(name) is not str or name not in SUBMISSION_MISMATCH_FIELDS:
            raise JournalRecordError(
                f"mismatched_fields holds {name!r}, which is not in the "
                f"closed vocabulary {sorted(SUBMISSION_MISMATCH_FIELDS)}.")
    if any(a >= b for a, b in zip(value, value[1:])):
        raise JournalRecordError(
            "mismatched_fields must be strictly ascending (sorted, unique).")
    return value


def _validate_submission_observation(
        record: "SubmissionRecoveryObservationRecord") -> None:
    """
    Validate every field and the kind matrix. SHAPE ONLY: nothing here knows
    the journal, the PREPARED or the intent's current state.
    """
    if type(record) is not SubmissionRecoveryObservationRecord:
        raise JournalRecordError(
            f"record must be exactly a SubmissionRecoveryObservationRecord, "
            f"got {type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_ascii_text(record.client_order_id, "client_order_id",
                        _SUBMISSION_CLIENT_ORDER_ID_DOMAIN)
    _require_exact_int(record.prepared_seq, "prepared_seq",
                       _SUBMISSION_FIRST_RECORD_SEQ,
                       MAX_SUBMISSION_OBSERVATION_SEQ)
    _require_ascii_text(record.prepared_digest, "prepared_digest",
                        _SUBMISSION_DIGEST_DOMAIN)
    _require_member(record.observed_state, JournalState, "observed_state")
    if record.observed_state not in RECONCILIATION_STATES:
        raise JournalRecordError(
            f"observed_state {record.observed_state.value!r} is not a "
            f"blocking reconciliation state; only an outstanding submission "
            f"obligation is observed.")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_member(record.kind, SubmissionObservationKind, "kind")
    _require_exact_int(record.seq, "seq", _SUBMISSION_FIRST_RECORD_SEQ + 1,
                       MAX_SUBMISSION_OBSERVATION_SEQ)
    if not record.prepared_seq < record.seq:
        raise JournalRecordError(
            f"an observation (seq {record.seq}) must follow its PREPARED "
            f"(seq {record.prepared_seq}).")
    _require_observed_at(record.observed_at)
    evidence = _validate_submission_evidence(record.evidence)
    mismatched = _validate_mismatched_fields(record.mismatched_fields)
    for field in ("broker_order_id", "candidate_broker_order_id"):
        value = getattr(record, field)
        if value is not None:
            _require_canonical_uuid(value, field)
    if record.order_status is not None:
        _require_member(record.order_status, SubmissionOrderStatus,
                        "order_status")
    if record.filled_quantity is not None:
        _require_filled_quantity(record.filled_quantity)

    kind = record.kind
    no_evidence = evidence == SubmissionLookupEvidence()
    if kind in _SUBMISSION_FOUND_KINDS:
        if record.broker_order_id is None:
            raise JournalRecordError(
                f"a {kind.value} observation must carry the attributed "
                f"broker_order_id.")
        if record.candidate_broker_order_id is not None:
            raise JournalRecordError(
                f"a {kind.value} observation carries no candidate id; its "
                f"id is attributed.")
        if record.order_status not in _SUBMISSION_STATUSES_FOR_KIND[kind]:
            raise JournalRecordError(
                f"a {kind.value} observation cannot carry order_status "
                f"{getattr(record.order_status, 'value', None)!r}.")
        if record.filled_quantity is None:
            raise JournalRecordError(
                f"a {kind.value} observation must carry filled_quantity.")
        if mismatched or not no_evidence:
            raise JournalRecordError(
                f"a {kind.value} observation carries no mismatched fields "
                f"and no lookup-failure evidence.")
        return
    if record.broker_order_id is not None or record.order_status is not None \
            or record.filled_quantity is not None:
        raise JournalRecordError(
            f"a {kind.value} observation attributes no order, so it carries "
            f"no broker_order_id, order_status or filled_quantity.")
    if kind is SubmissionObservationKind.INCONSISTENT_FIELDS:
        if not mismatched:
            raise JournalRecordError(
                "an inconsistent_fields observation must name at least one "
                "mismatched field.")
        if not no_evidence:
            raise JournalRecordError(
                "an inconsistent_fields observation carries no lookup-failure "
                "evidence.")
        return
    if record.candidate_broker_order_id is not None or mismatched:
        raise JournalRecordError(
            f"a {kind.value} observation returned no order, so it carries no "
            f"candidate id and no mismatched fields.")
    not_found = (evidence.http_status == 404
                 and evidence.broker_code == _ORDER_NOT_FOUND_BROKER_CODE)
    if kind is SubmissionObservationKind.ABSENT:
        if not not_found:
            raise JournalRecordError(
                f"an ABSENT observation requires exactly HTTP 404 and broker "
                f"code {_ORDER_NOT_FOUND_BROKER_CODE}. Necessary, not "
                f"sufficient: ABSENT stays blocking.")
    elif kind is SubmissionObservationKind.LOOKUP_INCONCLUSIVE:
        if not_found:
            raise JournalRecordError(
                "an inconclusive observation cannot carry the exact ABSENT "
                "evidence shape.")
    elif evidence.http_status not in _SUBMISSION_PERMANENT_FAILURE_HTTP:
        raise JournalRecordError(
            f"a permanent-failure observation requires an HTTP status in "
            f"{sorted(_SUBMISSION_PERMANENT_FAILURE_HTTP)}.")


def submission_observation_error(
        *, prepared: Optional[PreparedRecord],
        prepared_digest: Optional[str],
        current_state: Optional[JournalState],
        record: "SubmissionRecoveryObservationRecord") -> Optional[str]:
    """
    Why *record* cannot be appended against this intent now, or None. PURE.

    Shared verbatim by the writer (against its own held state) and replay
    (against the state folded so far). Ownership is a separate rule --
    `broker_ownership_error` -- because transitions share it.
    """
    if prepared is None or prepared_digest is None or current_state is None:
        return (f"no durable PREPARED exists for "
                f"{record.client_order_id!r} in this journal.")
    if record.prepared_seq != prepared.seq:
        return (f"the observation binds PREPARED seq {record.prepared_seq}, "
                f"but the PREPARED is at seq {prepared.seq}.")
    if record.prepared_digest != prepared_digest:
        return ("the observation's prepared_digest does not equal the "
                "digest of this journal's PREPARED content; it describes "
                "a different PREPARED.")
    if current_state not in RECONCILIATION_STATES:
        return (f"the intent is {current_state.value!r}, which is not a "
                f"blocking reconciliation state.")
    if record.observed_state is not current_state:
        return (f"the observation claims state "
                f"{record.observed_state.value!r}, but the intent is "
                f"{current_state.value!r}.")
    if record.observed_at < prepared.created_at:
        return "the observation is timestamped before its PREPARED."
    if record.kind in _SUBMISSION_FOUND_KINDS:
        if prepared.qty is None:
            return ("a notional-sized PREPARED cannot be compared with an "
                    "order's quantity, so it is ineligible for a consistent "
                    "FOUND observation.")
        if record.filled_quantity > prepared.qty:
            return "filled_quantity exceeds the PREPARED quantity."
        if record.kind is SubmissionObservationKind.TERMINAL_FILLED \
                and record.filled_quantity != prepared.qty:
            return ("a terminal_filled observation must report "
                    "filled_quantity equal to the PREPARED quantity.")
    return None


def broker_ownership_error(
        *, intent_id: str, broker_order_id: Optional[str],
        source: OwnershipSource,
        transition_broker_order_id: Optional[str],
        transition_holders: "Mapping[str, Any]",
        observation_owners: "Mapping[str, str]",
        observation_reservations: "Mapping[str, str]") -> Optional[str]:
    """
    THE SHARED OWNERSHIP RULE (design §2.4), or None if *broker_order_id* may
    be claimed by the intent *intent_id* (its client_order_id) now. PURE; used verbatim by the writer
    and by replay, for observations and for transitions.

      R1  the intent already established a DIFFERENT id (by a transition or
          by its observation reservation);
      R2  OBSERVATION: the id is held by any OTHER intent, through a
          transition (every legacy holder counts) or a reservation;
      R3  TRANSITION: the id is reserved by another intent's observation.

    Transition-versus-transition cross-intent duplicates are NOT refused:
    that is legacy behaviour this slice deliberately preserves.
    """
    if broker_order_id is None:
        return None
    for established in (transition_broker_order_id,
                        observation_reservations.get(intent_id)):
        if established is not None and established != broker_order_id:
            return (f"{intent_id!r} already established a different "
                    f"broker order id; an intent has one broker id for "
                    f"life.")
    owner = observation_owners.get(broker_order_id)
    if owner is not None and owner != intent_id:
        return ("that broker order id is reserved by another intent's "
                "observation.")
    if source is OwnershipSource.OBSERVATION:
        others = set(transition_holders.get(broker_order_id, ())) \
            - {intent_id}
        if others:
            return (f"that broker order id is held by {len(others)} other "
                    f"intent(s) through transitions; observation evidence "
                    f"never attaches to an ambiguously owned id.")
    return None


def apply_submission_observation(
        state: SubmissionObservationState,
        record: "SubmissionRecoveryObservationRecord"
        ) -> SubmissionObservationState:
    """
    The family state after *record*. PURE; builds a new value.

    The summary keeps the LATEST record per intent, by sequence. A
    consistent FOUND kind adds its id to the grow-only ownership index; no
    other kind -- and never an inconsistent candidate -- touches it. A
    conflicting reservation raises: the caller must have applied
    `broker_ownership_error` first, so reaching it is a defect.
    """
    coid = record.client_order_id
    kept = tuple(o for o in state.latest if o.client_order_id != coid)
    latest = tuple(sorted(kept + (record,), key=lambda o: o.client_order_id))
    owners, reservations = state.owners, state.reservations
    if record.kind in _SUBMISSION_FOUND_KINDS:
        bid = record.broker_order_id
        if owners.get(bid, coid) != coid \
                or reservations.get(coid, bid) != bid:
            raise JournalRecordError(
                "observation ownership conflict reached the apply step; the "
                "ownership rule was not applied first.")
        owners = MappingProxyType({**owners, bid: coid})
        reservations = MappingProxyType({**reservations, coid: bid})
    # IDX-a: candidate HISTORY, check-only and grow-only. An exact repeat is
    # idempotent; nothing is ever removed. Never consulted by any existing
    # accept/refuse rule.
    candidates = state.candidates
    candidate = record.candidate_broker_order_id
    if candidate is not None:
        named = candidates.get(candidate, frozenset())
        if coid not in named:
            candidates = MappingProxyType(
                {**candidates, candidate: named | {coid}})
    return SubmissionObservationState(latest=latest, owners=owners,
                                      reservations=reservations,
                                      candidates=candidates)


def serialize_submission_observation(
        record: "SubmissionRecoveryObservationRecord") -> dict:
    """Render an observation as JSON-compatible primitives (all 17 keys)."""
    _validate_submission_observation(record)
    evidence = record.evidence
    return {
        "journal_schema": record.journal_schema,
        "record_type": "submission_recovery_observation",
        "client_order_id": record.client_order_id,
        "prepared_seq": record.prepared_seq,
        "prepared_digest": record.prepared_digest,
        "observed_state": record.observed_state.value,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "kind": record.kind.value,
        "broker_order_id": record.broker_order_id,
        "candidate_broker_order_id": record.candidate_broker_order_id,
        "order_status": (None if record.order_status is None
                         else record.order_status.value),
        "filled_quantity": record.filled_quantity,
        "mismatched_fields": list(record.mismatched_fields),
        "evidence": {
            "http_status": evidence.http_status,
            "broker_code": evidence.broker_code,
            "exception_type": evidence.exception_type,
        },
        "observed_at": record.observed_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_submission_observation(
        mapping: Mapping[str, Any]) -> "SubmissionRecoveryObservationRecord":
    """Rebuild an observation from stored primitives; every field re-checked."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored submission_recovery_observation record must be a "
            f"mapping, got {type(mapping).__name__}.")
    if mapping.get("record_type") != "submission_recovery_observation":
        raise JournalRecordError(
            f"record_type must be 'submission_recovery_observation', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, SUBMISSION_OBSERVATION_KEYS,
                        "submission_recovery_observation")
    raw_evidence = mapping["evidence"]
    if type(raw_evidence) is not dict:
        raise JournalRecordError("stored evidence must be a JSON object.")
    _require_exact_keys(raw_evidence, SUBMISSION_EVIDENCE_KEYS,
                        "submission observation evidence")
    raw_fields = mapping["mismatched_fields"]
    if type(raw_fields) is not list:
        raise JournalRecordError("stored mismatched_fields must be a list.")
    raw_at = mapping["observed_at"]
    if type(raw_at) is not str or len(raw_at) > \
            MAX_SUBMISSION_OBSERVED_AT_TEXT:
        raise JournalRecordError(
            "stored observed_at must be ISO-8601 text within its domain.")
    observed_at = _parse_utc(raw_at, "observed_at")
    if observed_at.isoformat() != raw_at:
        raise JournalRecordError(
            f"stored observed_at {raw_at!r} is not the canonical spelling "
            f"{observed_at.isoformat()!r}.")
    order_status = mapping["order_status"]
    record = SubmissionRecoveryObservationRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        client_order_id=mapping["client_order_id"],
        prepared_seq=mapping["prepared_seq"],
        prepared_digest=mapping["prepared_digest"],
        observed_state=_enum_from_value(
            mapping["observed_state"], JournalState, "observed_state"),
        account_fingerprint=mapping["account_fingerprint"],
        mode=_enum_from_value(mapping["mode"], JournalMode, "mode"),
        kind=_enum_from_value(mapping["kind"], SubmissionObservationKind,
                              "kind"),
        broker_order_id=mapping["broker_order_id"],
        candidate_broker_order_id=mapping["candidate_broker_order_id"],
        order_status=(None if order_status is None else _enum_from_value(
            order_status, SubmissionOrderStatus, "order_status")),
        filled_quantity=mapping["filled_quantity"],
        mismatched_fields=tuple(raw_fields),
        evidence=SubmissionLookupEvidence(
            http_status=raw_evidence["http_status"],
            broker_code=raw_evidence["broker_code"],
            exception_type=raw_evidence["exception_type"]),
        observed_at=observed_at,
        seq=mapping["seq"],
    )
    _validate_submission_observation(record)
    return record


# ---------------------------------------------------------------------------
# Submission determination (F17 S1 Stage 1) -- CHECK-ONLY EVIDENCE, UNWIRED
# ---------------------------------------------------------------------------
#
# ONE FRESH, EXACT, SAME-SESSION BROKER READ REPORTED A CONSISTENT, SIMPLE,
# UNREPLACED, LEG-LESS ORDER IN A DEAD-TERMINAL STATUS WITH A *REPORTED*
# CUMULATIVE FILL OF EXACTLY ZERO -- recorded. That is the whole content.
#
# NON-DISCHARGING AND CHECK-ONLY (contract Revision 3, D-SEM / D1). A
# determination never changes an intent's state, a debt tuple, a gate, HALT
# or authority input, and never enters the transition holders or the
# observation owners/reservations. Its broker UUID is recorded ONLY as
# `candidate_broker_order_id`: evidence a check may compare against, never
# attribution and never a reservation. Existing writers and folds do not
# consult this family, so nothing here prohibits a later record; later
# records can only make a determination STALE (`determination_suitability`),
# which is derived and never written.
#
# NO RELEASE EXISTS (D-ST A). There is no record, state, constant or path
# that discharges anything. A determination is not proof of finality,
# corrected fills, identity reuse over time, or position reconciliation.
#
# SIZE (contract §5). Every field has a finite ASCII domain needing no JSON
# escape. With at most `MAX_S1_REFERENCING_CANCEL_IDS` = 16 referencing
# cancel ids the complete framed line is at most
# `MAX_SUBMISSION_DETERMINATION_FRAME_BYTES` = 1587 bytes (963 + 39 * N for
# N >= 1). A test re-derives it. Over-limit input is REFUSED, never
# truncated.


class SubmissionDeterminationReason(Enum):
    """Why a determination was not recorded. CLOSED vocabulary (§4.4)."""

    LOOKUP_ABSENT = "lookup_absent"
    LOOKUP_INCONCLUSIVE = "lookup_inconclusive"
    LOOKUP_PERMANENT_FAILURE = "lookup_permanent_failure"
    IDENTITY_UNATTRIBUTED = "identity_unattributed"
    FIELD_MISMATCH = "field_mismatch"
    NOTIONAL_INTENT = "notional_intent"
    STATUS_NOT_DEAD = "status_not_dead"
    FILL_NOT_REPORTED = "fill_not_reported"
    FILL_NOT_ZERO = "fill_not_zero"
    ORDER_CLASS_NOT_SIMPLE = "order_class_not_simple"
    REPLACEMENT_PRESENT = "replacement_present"
    LEGS_PRESENT = "legs_present"
    STATE_NOT_ELIGIBLE = "state_not_eligible"
    PREPARED_BINDING_MISMATCH = "prepared_binding_mismatch"
    JOURNAL_CONTEXT_MISMATCH = "journal_context_mismatch"
    RECORD_INVALID = "record_invalid"
    INTENT_ID_CHANGED = "intent_id_changed"
    OWNED_BY_OTHER_INTENT = "owned_by_other_intent"
    CREATED_BY_OTHER_OPERATION = "created_by_other_operation"
    IDENTITY_AMBIGUOUS_AT_VENUE = "identity_ambiguous_at_venue"
    IDENTITY_UNSTABLE_AT_VENUE = "identity_unstable_at_venue"
    CANCEL_REFERENCES_EXCEED_LIMIT = "cancel_references_exceed_limit"
    EVIDENCE_UNREPRESENTABLE = "evidence_unrepresentable"


#: The pre-append checks the contract classifies INSUFFICIENT (P6, P7, P8,
#: P8b, the P9 limit): more evidence could change the answer. Every other
#: reason is a REFUSAL. Both write nothing.
S1_INSUFFICIENT_REASONS: frozenset = frozenset({
    SubmissionDeterminationReason.IDENTITY_AMBIGUOUS_AT_VENUE,
    SubmissionDeterminationReason.IDENTITY_UNSTABLE_AT_VENUE,
    SubmissionDeterminationReason.CANCEL_REFERENCES_EXCEED_LIMIT,
})


class DeterminationSuitability(Enum):
    """Derived, never written. CURRENT is not clearance."""

    CURRENT = "current"
    STALE = "stale"
    #: No determination exists for the intent.
    NONE = "none"


class DeterminationStaleReason(Enum):
    """Why a determination no longer describes the journal (§4.6)."""

    STATE_CHANGED = "state_changed"
    LATER_EVIDENCE = "later_evidence"
    INTENT_ID_CHANGED = "intent_id_changed"
    OWNED_BY_OTHER_INTENT = "owned_by_other_intent"
    IDENTITY_AMBIGUOUS_AT_VENUE = "identity_ambiguous_at_venue"
    IDENTITY_UNSTABLE_AT_VENUE = "identity_unstable_at_venue"
    CREATED_BY_OTHER_OPERATION = "created_by_other_operation"
    REFERENCES_CHANGED = "references_changed"


#: The dead-terminal statuses, from the record layer's own closed vocabulary.
#: A test pins the values equal to `order_executor._TERMINAL_DEAD_STATUSES`.
S1_DEAD_STATUSES: frozenset = frozenset({
    SubmissionOrderStatus.CANCELED, SubmissionOrderStatus.CANCELLED,
    SubmissionOrderStatus.EXPIRED, SubmissionOrderStatus.REJECTED})
#: D3 (ii): exactly "simple".
S1_ORDER_CLASSES: frozenset = frozenset({"simple"})
S1_DETERMINATION_POLICY_ID: str = "S1-v1"
#: D-LIM (owner-accepted 2026-11-01): at most 16 referencing cancel ids.
MAX_S1_REFERENCING_CANCEL_IDS: int = 16
#: The complete framed-line bound at that limit (§5.2; a test re-derives it).
MAX_SUBMISSION_DETERMINATION_FRAME_BYTES: int = 1587

SUBMISSION_DETERMINATION_KEYS: frozenset = frozenset({
    "journal_schema", "record_type", "client_order_id", "prepared_seq",
    "prepared_digest", "determined_state", "account_fingerprint", "mode",
    "candidate_broker_order_id", "order_status", "filled_quantity",
    "filled_qty_reported", "fields_consistent", "order_class",
    "replaces_present", "replaced_by_present", "legs_present",
    "referencing_cancel_ids", "cancel_reference_unexplained",
    "liquidation_sweep_present", "policy_id", "observed_at", "seq",
})

_S1_ORDER_CLASS_DOMAIN = (_ASCII_LOWER, None, 1, 16)


class SubmissionDeterminationRecord(NamedTuple):
    """
    One check-only determination. NON-DISCHARGING. See the section comment.

    `candidate_broker_order_id` is CHECK-ONLY. `observed_at` is the caller's
    clock -- diagnostic only; the journal sequence is the sole trusted order.
    """

    journal_schema: int
    client_order_id: str
    prepared_seq: int
    prepared_digest: str
    determined_state: JournalState
    account_fingerprint: str
    mode: "JournalMode"
    candidate_broker_order_id: str
    order_status: SubmissionOrderStatus
    filled_quantity: float
    filled_qty_reported: bool
    fields_consistent: bool
    order_class: str
    replaces_present: bool
    replaced_by_present: bool
    legs_present: bool
    referencing_cancel_ids: Tuple[str, ...]
    cancel_reference_unexplained: bool
    liquidation_sweep_present: bool
    policy_id: str
    observed_at: _datetime.datetime
    seq: int


class SubmissionDeterminationState(NamedTuple):
    """
    What this family has recorded. IMMUTABLE; rebuilt per append.

    `latest`: the latest determination per intent (diagnostic, sorted by
    client_order_id). `candidates`: candidate UUID -> client_order_ids that
    recorded it. `by_intent`: client_order_id -> candidate UUIDs it recorded.
    Both indexes are GROW-ONLY, CHECK-ONLY, and never ownership.
    """

    latest: Tuple[SubmissionDeterminationRecord, ...] = ()
    candidates: Mapping[str, frozenset] = MappingProxyType({})
    by_intent: Mapping[str, frozenset] = MappingProxyType({})


EMPTY_SUBMISSION_DETERMINATIONS = SubmissionDeterminationState()


def _require_exact_bool(value: object, field: str,
                        expected: Optional[bool] = None) -> bool:
    if type(value) is not bool:
        raise JournalRecordError(
            f"{field} must be an exact bool, got {type(value).__name__}.")
    if expected is not None and value is not expected:
        raise JournalRecordError(
            f"{field} must be {expected!r} in a determination.")
    return value


def _validate_submission_determination(
        record: "SubmissionDeterminationRecord") -> None:
    """
    Validate every field against its domain and the S1 constants. SHAPE
    ONLY: nothing here knows the journal, the PREPARED or the intent.
    """
    if type(record) is not SubmissionDeterminationRecord:
        raise JournalRecordError(
            f"record must be exactly a SubmissionDeterminationRecord, got "
            f"{type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _require_ascii_text(record.client_order_id, "client_order_id",
                        _SUBMISSION_CLIENT_ORDER_ID_DOMAIN)
    _require_exact_int(record.prepared_seq, "prepared_seq",
                       _SUBMISSION_FIRST_RECORD_SEQ,
                       MAX_SUBMISSION_OBSERVATION_SEQ)
    _require_ascii_text(record.prepared_digest, "prepared_digest",
                        _SUBMISSION_DIGEST_DOMAIN)
    _require_member(record.determined_state, JournalState, "determined_state")
    if record.determined_state not in RECONCILIATION_STATES:
        raise JournalRecordError(
            f"determined_state {record.determined_state.value!r} is not a "
            f"blocking reconciliation state.")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_canonical_uuid(record.candidate_broker_order_id,
                            "candidate_broker_order_id")
    _require_member(record.order_status, SubmissionOrderStatus,
                    "order_status")
    if record.order_status not in S1_DEAD_STATUSES:
        raise JournalRecordError(
            f"order_status {record.order_status.value!r} is not a "
            f"dead-terminal status.")
    _require_filled_quantity(record.filled_quantity)
    if record.filled_quantity != 0.0:
        raise JournalRecordError(
            "filled_quantity must be exactly 0.0 in a determination.")
    _require_exact_bool(record.filled_qty_reported, "filled_qty_reported",
                        True)
    _require_exact_bool(record.fields_consistent, "fields_consistent", True)
    _require_ascii_text(record.order_class, "order_class",
                        _S1_ORDER_CLASS_DOMAIN)
    if record.order_class not in S1_ORDER_CLASSES:
        raise JournalRecordError(
            f"order_class {record.order_class!r} is not in "
            f"{sorted(S1_ORDER_CLASSES)}.")
    _require_exact_bool(record.replaces_present, "replaces_present", False)
    _require_exact_bool(record.replaced_by_present, "replaced_by_present",
                        False)
    _require_exact_bool(record.legs_present, "legs_present", False)
    ids = record.referencing_cancel_ids
    if type(ids) is not tuple:
        raise JournalRecordError(
            f"referencing_cancel_ids must be a tuple, got "
            f"{type(ids).__name__}.")
    if len(ids) > MAX_S1_REFERENCING_CANCEL_IDS:
        raise JournalRecordError(
            f"referencing_cancel_ids holds {len(ids)} ids, over the "
            f"{MAX_S1_REFERENCING_CANCEL_IDS} limit. Refused, never "
            f"truncated.")
    for cancel_id in ids:
        _require_canonical_uuid(cancel_id, "referencing_cancel_ids[]")
    if any(a >= b for a, b in zip(ids, ids[1:])):
        raise JournalRecordError(
            "referencing_cancel_ids must be strictly ascending.")
    _require_exact_bool(record.cancel_reference_unexplained,
                        "cancel_reference_unexplained")
    if record.cancel_reference_unexplained and not ids:
        raise JournalRecordError(
            "cancel_reference_unexplained requires a referencing cancel id.")
    _require_exact_bool(record.liquidation_sweep_present,
                        "liquidation_sweep_present")
    if type(record.policy_id) is not str \
            or record.policy_id != S1_DETERMINATION_POLICY_ID:
        raise JournalRecordError(
            f"policy_id must be {S1_DETERMINATION_POLICY_ID!r}.")
    _require_observed_at(record.observed_at)
    _require_exact_int(record.seq, "seq", _SUBMISSION_FIRST_RECORD_SEQ + 1,
                       MAX_SUBMISSION_OBSERVATION_SEQ)
    if not record.prepared_seq < record.seq:
        raise JournalRecordError(
            f"a determination (seq {record.seq}) must follow its PREPARED "
            f"(seq {record.prepared_seq}).")


def liquidation_created_order_ids(
        outcome: Optional["LiquidationOutcomeRecord"],
        recoveries: "Tuple[LiquidationRecoveryObservationRecord, ...]"
        ) -> frozenset:
    """
    Every broker order id a liquidation CREATED (SUCCEEDED outcome entries)
    or re-read (recovery observations). PURE; shared by writer, replay and
    the determination pass.
    """
    created = set()
    if outcome is not None:
        for entry in outcome.observations:
            if entry.result is LiquidationPositionResult.SUCCEEDED \
                    and entry.order_id is not None:
                created.add(entry.order_id)
    for recovery in recoveries:
        created.add(recovery.order_id)
    return frozenset(created)


def liquidation_sweep_present(
        attempt: Optional["LiquidationPreparedRecord"]) -> bool:
    """True iff a liquidation PREPARED with `cancel_open_orders` exists."""
    return attempt is not None and attempt.cancel_open_orders is True


def referencing_cancel_ids(cancel_targets: "Mapping[str, str]",
                           broker_order_id: str) -> Tuple[str, ...]:
    """The sorted cancel ids whose target is *broker_order_id*. PURE."""
    return tuple(sorted(cancel_id for cancel_id, target
                        in cancel_targets.items()
                        if target == broker_order_id))


def submission_determination_error(
        *, record: "SubmissionDeterminationRecord",
        journal_fingerprint: str, journal_mode: "JournalMode",
        prepared: Optional[PreparedRecord],
        prepared_digest: Optional[str],
        current_state: Optional[JournalState],
        transition_broker_order_id: Optional[str],
        transition_holders: "Mapping[str, Any]",
        observations: SubmissionObservationState,
        determinations: SubmissionDeterminationState,
        cancel_targets: "Mapping[str, str]",
        liquidation_created: frozenset,
        liquidation_sweep: bool,
        ) -> "Optional[Tuple[SubmissionDeterminationReason, str]]":
    """
    Why *record* cannot be appended now (P2-P10, contract §4.3), or None.

    PURE and SHARED VERBATIM by the writer (its own held state) and replay
    (the state folded so far). P1 -- the record's own shape -- is
    `_validate_submission_determination`, run by the serializer first.
    """
    R = SubmissionDeterminationReason
    cid, x = record.client_order_id, record.candidate_broker_order_id
    # P2 journal context.
    if record.mode is not journal_mode \
            or record.account_fingerprint != journal_fingerprint:
        return R.JOURNAL_CONTEXT_MISMATCH, (
            "the determination's account or mode is not this journal's.")
    # P3 PREPARED binding and state.
    if prepared is None or prepared_digest is None or current_state is None:
        return R.PREPARED_BINDING_MISMATCH, (
            f"no durable PREPARED exists for {cid!r} in this journal.")
    if record.prepared_seq != prepared.seq \
            or record.prepared_digest != prepared_digest:
        return R.PREPARED_BINDING_MISMATCH, (
            "the determination does not bind this journal's PREPARED.")
    if prepared.qty is None:
        return R.NOTIONAL_INTENT, (
            "a notional-sized PREPARED cannot be compared with an order.")
    if current_state not in RECONCILIATION_STATES \
            or record.determined_state is not current_state:
        return R.STATE_NOT_ELIGIBLE, (
            f"the intent is {current_state.value!r}; the determination "
            f"claims {record.determined_state.value!r}.")
    if record.observed_at < prepared.created_at:
        return R.RECORD_INVALID, (
            "the determination is timestamped before its PREPARED.")
    # P4 the EXISTING ownership rule, OBSERVATION semantics, unchanged.
    error = broker_ownership_error(
        intent_id=cid, broker_order_id=x, source=OwnershipSource.OBSERVATION,
        transition_broker_order_id=transition_broker_order_id,
        transition_holders=transition_holders,
        observation_owners=observations.owners,
        observation_reservations=observations.reservations)
    if error is not None:
        reserved = observations.reservations.get(cid)
        changed = ((transition_broker_order_id is not None
                    and transition_broker_order_id != x)
                   or (reserved is not None and reserved != x))
        return (R.INTENT_ID_CHANGED if changed
                else R.OWNED_BY_OTHER_INTENT), error
    # P5 created by another operation.
    if x in liquidation_created:
        return R.CREATED_BY_OTHER_OPERATION, (
            "that broker order id was created by a liquidation.")
    # P6/P7 determination candidate history.
    if determinations.candidates.get(x, frozenset()) - {cid}:
        return R.IDENTITY_AMBIGUOUS_AT_VENUE, (
            "another intent's determination recorded the same candidate.")
    if determinations.by_intent.get(cid, frozenset()) - {x}:
        return R.IDENTITY_UNSTABLE_AT_VENUE, (
            "an earlier determination for this intent recorded a different "
            "candidate.")
    # P8/P8b observation candidate history (IDX-a).
    if observations.candidates.get(x, frozenset()) - {cid}:
        return R.IDENTITY_AMBIGUOUS_AT_VENUE, (
            "another intent's inconsistent observation named the same "
            "candidate.")
    for other, named in observations.candidates.items():
        if other != x and cid in named:
            return R.IDENTITY_UNSTABLE_AT_VENUE, (
                "an earlier inconsistent observation for this intent named "
                "a different candidate.")
    # P9 cancellation references.
    refs = referencing_cancel_ids(cancel_targets, x)
    if len(refs) > MAX_S1_REFERENCING_CANCEL_IDS:
        return R.CANCEL_REFERENCES_EXCEED_LIMIT, (
            f"{len(refs)} cancellation records reference the candidate, over "
            f"the {MAX_S1_REFERENCING_CANCEL_IDS} limit.")
    unexplained = bool(refs) and not transition_holders.get(x)
    if record.referencing_cancel_ids != refs \
            or record.cancel_reference_unexplained is not unexplained:
        return R.RECORD_INVALID, (
            "the recorded cancellation-reference snapshot does not equal "
            "this journal's.")
    # P10 liquidation sweep disclosure.
    if record.liquidation_sweep_present is not liquidation_sweep:
        return R.RECORD_INVALID, (
            "the recorded liquidation-sweep disclosure does not equal this "
            "journal's.")
    return None


def apply_submission_determination(
        state: SubmissionDeterminationState,
        record: "SubmissionDeterminationRecord"
        ) -> SubmissionDeterminationState:
    """
    The family state after *record*. PURE; builds a new value. An exact
    repeat (same intent, same candidate) changes only `latest`. A collision
    reaching here means the checks were skipped: a defect, raised.
    """
    cid, x = record.client_order_id, record.candidate_broker_order_id
    holders = state.candidates.get(x, frozenset())
    named = state.by_intent.get(cid, frozenset())
    if holders - {cid} or named - {x}:
        raise JournalRecordError(
            "determination candidate conflict reached the apply step; the "
            "determination checks were not applied first.")
    kept = tuple(d for d in state.latest if d.client_order_id != cid)
    latest = tuple(sorted(kept + (record,), key=lambda d: d.client_order_id))
    candidates, by_intent = state.candidates, state.by_intent
    if cid not in holders:
        candidates = MappingProxyType({**candidates, x: holders | {cid}})
    if x not in named:
        by_intent = MappingProxyType({**by_intent, cid: named | {x}})
    return SubmissionDeterminationState(latest=latest, candidates=candidates,
                                        by_intent=by_intent)


def determination_suitability(
        record: "SubmissionDeterminationRecord", *,
        current_state: Optional[JournalState],
        transition_broker_order_id: Optional[str],
        transition_holders: "Mapping[str, Any]",
        observations: SubmissionObservationState,
        determinations: SubmissionDeterminationState,
        cancel_targets: "Mapping[str, str]",
        liquidation_created: frozenset,
        liquidation_sweep: bool,
        ) -> "Tuple[DeterminationSuitability, Tuple[str, ...]]":
    """
    Derived suitability of *record* over the FULL prefix (§4.6). PURE. Never
    written, never invalidates history, and CURRENT grants nothing.
    """
    S = DeterminationStaleReason
    cid, x = record.client_order_id, record.candidate_broker_order_id
    reasons = set()
    if current_state is not record.determined_state:
        reasons.add(S.STATE_CHANGED)
    later = [o for o in observations.latest if o.client_order_id == cid
             and o.seq > record.seq]
    later += [d for d in determinations.latest if d.client_order_id == cid
              and d.seq > record.seq]
    if later:
        reasons.add(S.LATER_EVIDENCE)
    reserved = observations.reservations.get(cid)
    if (transition_broker_order_id is not None
            and transition_broker_order_id != x) \
            or (reserved is not None and reserved != x):
        reasons.add(S.INTENT_ID_CHANGED)
    if set(transition_holders.get(x, ())) - {cid} \
            or observations.owners.get(x, cid) != cid:
        reasons.add(S.OWNED_BY_OTHER_INTENT)
    if determinations.candidates.get(x, frozenset()) - {cid} \
            or observations.candidates.get(x, frozenset()) - {cid}:
        reasons.add(S.IDENTITY_AMBIGUOUS_AT_VENUE)
    if determinations.by_intent.get(cid, frozenset()) - {x} \
            or any(other != x and cid in named
                   for other, named in observations.candidates.items()):
        reasons.add(S.IDENTITY_UNSTABLE_AT_VENUE)
    if x in liquidation_created:
        reasons.add(S.CREATED_BY_OTHER_OPERATION)
    if referencing_cancel_ids(cancel_targets, x) \
            != record.referencing_cancel_ids \
            or liquidation_sweep is not record.liquidation_sweep_present:
        reasons.add(S.REFERENCES_CHANGED)
    if not reasons:
        return DeterminationSuitability.CURRENT, ()
    return DeterminationSuitability.STALE, tuple(
        sorted(r.value for r in reasons))


def serialize_submission_determination(
        record: "SubmissionDeterminationRecord") -> dict:
    """Render a determination as JSON-compatible primitives (all 23 keys)."""
    _validate_submission_determination(record)
    return {
        "journal_schema": record.journal_schema,
        "record_type": "submission_determination",
        "client_order_id": record.client_order_id,
        "prepared_seq": record.prepared_seq,
        "prepared_digest": record.prepared_digest,
        "determined_state": record.determined_state.value,
        "account_fingerprint": record.account_fingerprint,
        "mode": record.mode.value,
        "candidate_broker_order_id": record.candidate_broker_order_id,
        "order_status": record.order_status.value,
        "filled_quantity": record.filled_quantity,
        "filled_qty_reported": record.filled_qty_reported,
        "fields_consistent": record.fields_consistent,
        "order_class": record.order_class,
        "replaces_present": record.replaces_present,
        "replaced_by_present": record.replaced_by_present,
        "legs_present": record.legs_present,
        "referencing_cancel_ids": list(record.referencing_cancel_ids),
        "cancel_reference_unexplained": record.cancel_reference_unexplained,
        "liquidation_sweep_present": record.liquidation_sweep_present,
        "policy_id": record.policy_id,
        "observed_at": record.observed_at.isoformat(),
        "seq": record.seq,
    }


def deserialize_submission_determination(
        mapping: Mapping[str, Any]) -> "SubmissionDeterminationRecord":
    """Rebuild a determination from stored primitives; every field checked."""
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored submission_determination record must be a mapping, got "
            f"{type(mapping).__name__}.")
    if mapping.get("record_type") != "submission_determination":
        raise JournalRecordError(
            f"record_type must be 'submission_determination', got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, SUBMISSION_DETERMINATION_KEYS,
                        "submission_determination")
    raw_ids = mapping["referencing_cancel_ids"]
    if type(raw_ids) is not list:
        raise JournalRecordError(
            "stored referencing_cancel_ids must be a list.")
    raw_at = mapping["observed_at"]
    if type(raw_at) is not str or len(raw_at) > \
            MAX_SUBMISSION_OBSERVED_AT_TEXT:
        raise JournalRecordError(
            "stored observed_at must be ISO-8601 text within its domain.")
    observed_at = _parse_utc(raw_at, "observed_at")
    if observed_at.isoformat() != raw_at:
        raise JournalRecordError(
            f"stored observed_at {raw_at!r} is not the canonical spelling.")
    record = SubmissionDeterminationRecord(
        journal_schema=_require_schema(
            mapping["journal_schema"], "journal_schema", JOURNAL_SCHEMA),
        client_order_id=mapping["client_order_id"],
        prepared_seq=mapping["prepared_seq"],
        prepared_digest=mapping["prepared_digest"],
        determined_state=_enum_from_value(
            mapping["determined_state"], JournalState, "determined_state"),
        account_fingerprint=mapping["account_fingerprint"],
        mode=_enum_from_value(mapping["mode"], JournalMode, "mode"),
        candidate_broker_order_id=mapping["candidate_broker_order_id"],
        order_status=_enum_from_value(
            mapping["order_status"], SubmissionOrderStatus, "order_status"),
        filled_quantity=mapping["filled_quantity"],
        filled_qty_reported=mapping["filled_qty_reported"],
        fields_consistent=mapping["fields_consistent"],
        order_class=mapping["order_class"],
        replaces_present=mapping["replaces_present"],
        replaced_by_present=mapping["replaced_by_present"],
        legs_present=mapping["legs_present"],
        referencing_cancel_ids=tuple(raw_ids),
        cancel_reference_unexplained=mapping["cancel_reference_unexplained"],
        liquidation_sweep_present=mapping["liquidation_sweep_present"],
        policy_id=mapping["policy_id"],
        observed_at=observed_at,
        seq=mapping["seq"],
    )
    _validate_submission_determination(record)
    return record


# ===========================================================================
# FULL D8: PROCESS EPOCH AND SHUTDOWN-CANCELLATION RECORDS (REV4)
# ===========================================================================
#
# EIGHT RECORD TYPES, EACH WITH ONE DEFINITION. Every record carries the base
# fields `journal_schema`, `seq` and `process_epoch`; `record_type` exists only
# on the wire. The writer calls only the serializers and replay only the
# parsers, so the two directions share one exact key set per record.
#
# THE OWNERSHIP AND SEQUENCE RULES ARE PURE FUNCTIONS HERE, shared verbatim by
# the writer (which refuses before any byte) and by replay (which refuses to
# read), so the two can never disagree about a D8 record. Nothing here reads a
# clock, a file or a broker.
#
# EVERY `d8_cancel_prepared_v1` IS RESTART-BLOCKING FOREVER, whatever outcome
# follows it. ACKNOWLEDGED and REJECTED describe the DELETE request, never the
# target order. There is no discharge state and no edge out of an outcome.


PROCESS_EPOCH_OPENED_RECORD_TYPE: str = "process_epoch_opened_v1"
D8_PASS_OPENED_RECORD_TYPE: str = "d8_pass_opened_v1"
D8_PASS_NOT_RUN_RECORD_TYPE: str = "d8_pass_not_run_v1"
D8_TARGET_ADMITTED_RECORD_TYPE: str = "d8_target_admitted_v1"
D8_TARGET_SKIP_RECORD_TYPE: str = "d8_target_skip_v1"
D8_CANCEL_PREPARED_RECORD_TYPE: str = "d8_cancel_prepared_v1"
D8_CANCEL_TRANSITION_RECORD_TYPE: str = "d8_cancel_transition_v1"
D8_PASS_CLOSED_RECORD_TYPE: str = "d8_pass_closed_v1"

D8_RECORD_TYPES: Tuple[str, ...] = (
    PROCESS_EPOCH_OPENED_RECORD_TYPE,
    D8_PASS_OPENED_RECORD_TYPE,
    D8_PASS_NOT_RUN_RECORD_TYPE,
    D8_TARGET_ADMITTED_RECORD_TYPE,
    D8_TARGET_SKIP_RECORD_TYPE,
    D8_CANCEL_PREPARED_RECORD_TYPE,
    D8_CANCEL_TRANSITION_RECORD_TYPE,
    D8_PASS_CLOSED_RECORD_TYPE,
)

#: Hard ceiling on one pass's frozen target set (OD-B2c: more refuses the
#: whole pass; nothing is capped or partially selected).
D8_MAX_TARGETS: int = 64

_D8_BASE_KEYS = frozenset({"journal_schema", "record_type", "seq",
                           "process_epoch"})
PROCESS_EPOCH_OPENED_KEYS: frozenset = frozenset(
    _D8_BASE_KEYS | {"account_fingerprint", "mode", "opened_at"})
D8_PASS_OPENED_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "account_fingerprint", "mode", "epoch_seq",
    "target_set", "target_set_digest", "excluded_count", "budget_seconds",
    "opened_at"})
D8_PASS_NOT_RUN_KEYS: frozenset = frozenset(
    _D8_BASE_KEYS | {"operation_id", "reason", "recorded_at"})
D8_TARGET_ADMITTED_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "attempt_id", "target_broker_order_id",
    "target_set_digest", "admitted_at"})
D8_TARGET_SKIP_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "target_broker_order_id", "disposition", "observed_at",
    "last_observation"})
D8_CANCEL_PREPARED_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "attempt_id", "account_fingerprint", "mode",
    "target_set_digest", "target_broker_order_id", "client_order_id",
    "owning_prepared_seq", "owning_ack_seq", "created_at"})
D8_CANCEL_TRANSITION_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "attempt_id", "target_broker_order_id", "prev_state",
    "state", "transition_at", "last_observation"})
D8_PASS_CLOSED_KEYS: frozenset = frozenset(_D8_BASE_KEYS | {
    "operation_id", "result", "reason", "closed_at"})


class D8NotRunReason(Enum):
    """Why a shutdown pass ran no selection (C-5 R-17/R-18/R-19). WIRE."""

    DRAIN_INCOMPLETE = "drain_incomplete"
    AUTHORITY_REVOKED_BEFORE_PASS = "authority_revoked_before_pass"
    NO_ELIGIBLE_TARGETS = "no_eligible_targets"
    CONFLICTING_LIQUIDATION_DEBT = "conflicting_liquidation_debt"
    BUDGET_EXPIRED_BEFORE_SELECTION = "budget_expired_before_selection"
    LEASE_UNAVAILABLE_BEFORE_SELECTION = "lease_unavailable_before_selection"
    TARGET_SET_OVER_LIMIT = "target_set_over_limit"
    LIQUIDATION_ACTIVE = "liquidation_active"


class D8SkipDisposition(Enum):
    """Per-target skip (C-5 R-21/R-22). ABSENT is never terminality. WIRE."""

    TERMINAL = "terminal"
    ABSENT = "absent"
    INCONCLUSIVE = "inconclusive"
    PERMANENT_FAILURE = "permanent_failure"
    LOOKUP_ERROR = "lookup_error"
    LOOKUP_CONTRADICTION = "lookup_contradiction"
    PREPARED_REFUSED_BEFORE_WRITE = "prepared_refused_before_write"
    NOT_ADMITTED_AUTHORITY_REVOKED = "not_admitted_authority_revoked"
    NOT_ADMITTED_BUDGET_EXPIRED = "not_admitted_budget_expired"
    NOT_ADMITTED_LEASE_UNAVAILABLE = "not_admitted_lease_unavailable"
    NOT_ADMITTED_PASS_TERMINATED = "not_admitted_pass_terminated"


class D8CancelState(Enum):
    """
    The state of ONE D8 cancellation attempt (C-5 R-24). EVERY member blocks
    restart forever once a PREPARED exists. ACKNOWLEDGED and REJECTED describe
    the DELETE request, never the target order. WIRE.
    """

    PREPARED = "prepared"
    ACKNOWLEDGED = "acknowledged"
    REJECTED = "rejected"
    AMBIGUOUS = "ambiguous"
    NOT_SENT = "not_sent"


class D8CloseResult(Enum):
    """`d8_pass_closed_v1.result` (R-25). Never a broker-safety claim."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


class D8CloseReason(Enum):
    """`d8_pass_closed_v1.reason` (R-26). WIRE."""

    ALL_TARGETS_DISPOSITIONED = "all_targets_dispositioned"
    BUDGET_EXPIRED = "budget_expired"
    AUTHORITY_REVOKED = "authority_revoked"
    AMBIGUOUS_REVOKED = "ambiguous_revoked"
    ADMISSION_REFUSED = "admission_refused"
    ATTEMPT_ERROR = "attempt_error"
    LEASE_UNAVAILABLE = "lease_unavailable"


#: The only D8 outcome edges. No discharge, no edge out of an outcome.
D8_LEGAL_TRANSITIONS: "Mapping[D8CancelState, frozenset]" = MappingProxyType({
    D8CancelState.PREPARED: frozenset({
        D8CancelState.ACKNOWLEDGED, D8CancelState.REJECTED,
        D8CancelState.AMBIGUOUS, D8CancelState.NOT_SENT}),
    D8CancelState.ACKNOWLEDGED: frozenset(),
    D8CancelState.REJECTED: frozenset(),
    D8CancelState.AMBIGUOUS: frozenset(),
    D8CancelState.NOT_SENT: frozenset(),
})

#: Skip dispositions that REQUIRE a durable ADMITTED for (operation, target).
D8_ADMITTED_SKIPS: frozenset = frozenset({
    D8SkipDisposition.TERMINAL, D8SkipDisposition.ABSENT,
    D8SkipDisposition.INCONCLUSIVE, D8SkipDisposition.PERMANENT_FAILURE,
    D8SkipDisposition.LOOKUP_ERROR, D8SkipDisposition.LOOKUP_CONTRADICTION,
    D8SkipDisposition.PREPARED_REFUSED_BEFORE_WRITE})
#: Skip dispositions that REQUIRE that NO D8 record exists for the target.
D8_NOT_ADMITTED_SKIPS: frozenset = frozenset({
    D8SkipDisposition.NOT_ADMITTED_AUTHORITY_REVOKED,
    D8SkipDisposition.NOT_ADMITTED_BUDGET_EXPIRED,
    D8SkipDisposition.NOT_ADMITTED_LEASE_UNAVAILABLE,
    D8SkipDisposition.NOT_ADMITTED_PASS_TERMINATED})
#: Dispositions that let a target count toward `complete`.
D8_COMPLETE_SKIPS: frozenset = frozenset({
    D8SkipDisposition.TERMINAL, D8SkipDisposition.ABSENT,
    D8SkipDisposition.INCONCLUSIVE, D8SkipDisposition.PERMANENT_FAILURE})
D8_COMPLETE_STATES: frozenset = frozenset({
    D8CancelState.ACKNOWLEDGED, D8CancelState.REJECTED})


class ProcessEpochOpenedRecord(NamedTuple):
    """One process's durable epoch watermark (Gate A §3.1). Never blocks."""

    journal_schema: int
    seq: int
    process_epoch: str
    account_fingerprint: str
    mode: "JournalMode"
    opened_at: _datetime.datetime


class D8PassOpenedRecord(NamedTuple):
    """Freezes one pass's target set and digest. Never blocks."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    account_fingerprint: str
    mode: "JournalMode"
    epoch_seq: int
    target_set: Tuple[str, ...]
    target_set_digest: str
    excluded_count: int
    budget_seconds: float
    opened_at: _datetime.datetime


class D8PassNotRunRecord(NamedTuple):
    """One span's terminal "no selection" record. Never blocks."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    reason: D8NotRunReason
    recorded_at: _datetime.datetime


class D8TargetAdmittedRecord(NamedTuple):
    """Durable trace of one in-memory admission (L_A). Never blocks."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    attempt_id: str
    target_broker_order_id: str
    target_set_digest: str
    admitted_at: _datetime.datetime


class D8TargetSkipRecord(NamedTuple):
    """A target that was not sent a DELETE. Never blocks. Never absence."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    target_broker_order_id: str
    disposition: D8SkipDisposition
    observed_at: _datetime.datetime
    last_observation: Optional[Observation] = None


class D8CancelPreparedRecord(NamedTuple):
    """
    Durable commitment to AT MOST ONE D8 DELETE. RESTART-BLOCKING FOREVER
    (C-3). Whether the broker was contacted is not knowable from it.
    """

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    attempt_id: str
    account_fingerprint: str
    mode: "JournalMode"
    target_set_digest: str
    target_broker_order_id: str
    client_order_id: str
    owning_prepared_seq: int
    owning_ack_seq: int
    created_at: _datetime.datetime


class D8CancelTransitionRecord(NamedTuple):
    """The one outcome of a D8 attempt. The attempt stays blocking forever."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    attempt_id: str
    target_broker_order_id: str
    prev_state: D8CancelState
    state: D8CancelState
    transition_at: _datetime.datetime
    last_observation: Optional[Observation] = None


class D8PassClosedRecord(NamedTuple):
    """Pass processing result. `complete` is never a broker-safety claim."""

    journal_schema: int
    seq: int
    process_epoch: str
    operation_id: str
    result: D8CloseResult
    reason: D8CloseReason
    closed_at: _datetime.datetime


# -- field validators -------------------------------------------------------

def _d8_require_exact_int(value: object, field: str, minimum: int) -> int:
    if type(value) is not int:
        raise JournalRecordError(
            f"{field} must be an exact int, got {type(value).__name__}.")
    if value < minimum:
        raise JournalRecordError(f"{field} must be >= {minimum}, got {value}.")
    return value


def _d8_require_digest(value: object, field: str) -> str:
    if type(value) is not str or len(value) != 64 or any(
            c not in "0123456789abcdef" for c in value):
        raise JournalRecordError(
            f"{field} must be 64 lower-case hex characters.")
    return value


def _d8_require_client_order_id(value: object) -> str:
    if type(value) is not str or not value or len(value) > 128 \
            or value != value.strip():
        raise JournalRecordError(
            "client_order_id must be a non-empty exact str of at most 128 "
            "characters with no surrounding whitespace.")
    return value


def _d8_require_member(value: object, enum_cls: type, field: str):
    if type(value) is not enum_cls:
        raise JournalRecordError(
            f"{field} must be a {enum_cls.__name__} member, got "
            f"{type(value).__name__}.")
    return value


def _d8_require_target_set(value: object) -> Tuple[str, ...]:
    if type(value) is not tuple:
        raise JournalRecordError("target_set must be an exact tuple.")
    if not 1 <= len(value) <= D8_MAX_TARGETS:
        raise JournalRecordError(
            f"target_set must hold 1..{D8_MAX_TARGETS} targets, got "
            f"{len(value)}.")
    for item in value:
        _require_canonical_uuid(item, "target_set[*]")
    if list(value) != sorted(set(value)):
        raise JournalRecordError(
            "target_set must be sorted and unique: the frozen set is "
            "deterministic and a duplicate would name one order twice.")
    return value


def _d8_require_budget(value: object) -> float:
    if type(value) is not float or math.isnan(value) or math.isinf(value) \
            or value <= 0.0:
        raise JournalRecordError(
            "budget_seconds must be a finite positive exact float.")
    return value


def _d8_validate_base(record, record_cls) -> None:
    if type(record) is not record_cls:
        raise JournalRecordError(
            f"record must be exactly a {record_cls.__name__}, got "
            f"{type(record).__name__}.")
    _require_schema(record.journal_schema, "journal_schema", JOURNAL_SCHEMA)
    _d8_require_exact_int(record.seq, "seq", 1)
    _require_canonical_uuid(record.process_epoch, "process_epoch")


def _validate_process_epoch_opened(record) -> None:
    _d8_validate_base(record, ProcessEpochOpenedRecord)
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _require_utc(record.opened_at, "opened_at")


def _validate_d8_pass_opened(record) -> None:
    _d8_validate_base(record, D8PassOpenedRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _d8_require_exact_int(record.epoch_seq, "epoch_seq", 1)
    _d8_require_target_set(record.target_set)
    _d8_require_digest(record.target_set_digest, "target_set_digest")
    _d8_require_exact_int(record.excluded_count, "excluded_count", 0)
    _d8_require_budget(record.budget_seconds)
    _require_utc(record.opened_at, "opened_at")
    # The operation digest is RECOMPUTED by the writer and by replay (the
    # storage layer owns digests); this layer validates its shape only.
    if record.epoch_seq >= record.seq:
        raise JournalRecordError("epoch_seq must precede the pass record.")


def _validate_d8_pass_not_run(record) -> None:
    _d8_validate_base(record, D8PassNotRunRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _d8_require_member(record.reason, D8NotRunReason, "reason")
    _require_utc(record.recorded_at, "recorded_at")


def _validate_d8_target_admitted(record) -> None:
    _d8_validate_base(record, D8TargetAdmittedRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _require_canonical_uuid(record.attempt_id, "attempt_id")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _d8_require_digest(record.target_set_digest, "target_set_digest")
    _require_utc(record.admitted_at, "admitted_at")


def _validate_d8_target_skip(record) -> None:
    _d8_validate_base(record, D8TargetSkipRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _d8_require_member(record.disposition, D8SkipDisposition, "disposition")
    _require_utc(record.observed_at, "observed_at")
    _validate_observation(record.last_observation)


def _validate_d8_cancel_prepared(record) -> None:
    _d8_validate_base(record, D8CancelPreparedRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _require_canonical_uuid(record.attempt_id, "attempt_id")
    _require_account_fingerprint(record.account_fingerprint)
    _require_paper_mode(record.mode)
    _d8_require_digest(record.target_set_digest, "target_set_digest")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _d8_require_client_order_id(record.client_order_id)
    _d8_require_exact_int(record.owning_prepared_seq, "owning_prepared_seq", 1)
    _d8_require_exact_int(record.owning_ack_seq, "owning_ack_seq", 1)
    _require_utc(record.created_at, "created_at")
    if not (record.owning_prepared_seq < record.owning_ack_seq < record.seq):
        raise JournalRecordError(
            "owning_prepared_seq < owning_ack_seq < seq is required.")


def _validate_d8_cancel_transition(record) -> None:
    _d8_validate_base(record, D8CancelTransitionRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _require_canonical_uuid(record.attempt_id, "attempt_id")
    _require_canonical_uuid(record.target_broker_order_id,
                            "target_broker_order_id")
    _d8_require_member(record.prev_state, D8CancelState, "prev_state")
    _d8_require_member(record.state, D8CancelState, "state")
    _require_utc(record.transition_at, "transition_at")
    _validate_observation(record.last_observation)
    if record.state not in D8_LEGAL_TRANSITIONS[record.prev_state]:
        raise JournalRecordError(
            f"{record.prev_state.value} -> {record.state.value} is not a "
            f"legal D8 transition; no discharge edge exists.")


def _validate_d8_pass_closed(record) -> None:
    _d8_validate_base(record, D8PassClosedRecord)
    _require_canonical_uuid(record.operation_id, "operation_id")
    _d8_require_member(record.result, D8CloseResult, "result")
    _d8_require_member(record.reason, D8CloseReason, "reason")
    _require_utc(record.closed_at, "closed_at")
    complete = record.result is D8CloseResult.COMPLETE
    dispositioned = record.reason is D8CloseReason.ALL_TARGETS_DISPOSITIONED
    if complete != dispositioned:
        raise JournalRecordError(
            "result 'complete' requires reason 'all_targets_dispositioned' "
            "and that reason requires 'complete'.")


def _d8_observation_wire(observation: Optional[Observation]):
    if observation is None:
        return None
    return {"http_status": observation.http_status,
            "broker_code": observation.broker_code,
            "exception_type": observation.exception_type,
            "note": observation.note}


def _d8_check_type(mapping: Mapping[str, Any], expected: str,
                   keys: frozenset) -> None:
    if not isinstance(mapping, Mapping):
        raise JournalRecordError(
            f"stored {expected} record must be a mapping.")
    if mapping.get("record_type") != expected:
        raise JournalRecordError(
            f"record_type must be {expected!r}, got "
            f"{mapping.get('record_type')!r}.")
    _require_exact_keys(mapping, keys, expected)


def _d8_parse_utc(value: object, field: str) -> _datetime.datetime:
    parsed = _parse_utc(value, field)
    if parsed.isoformat() != value:
        raise JournalRecordError(f"{field} is not the canonical spelling.")
    return parsed


def serialize_process_epoch_opened(record) -> dict:
    _validate_process_epoch_opened(record)
    return {"journal_schema": record.journal_schema,
            "record_type": PROCESS_EPOCH_OPENED_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "account_fingerprint": record.account_fingerprint,
            "mode": record.mode.value,
            "opened_at": record.opened_at.isoformat()}


def deserialize_process_epoch_opened(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, PROCESS_EPOCH_OPENED_RECORD_TYPE,
                   PROCESS_EPOCH_OPENED_KEYS)
    record = ProcessEpochOpenedRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        account_fingerprint=mapping["account_fingerprint"],
        mode=_enum_from_value(mapping["mode"], JournalMode, "mode"),
        opened_at=_d8_parse_utc(mapping["opened_at"], "opened_at"))
    _validate_process_epoch_opened(record)
    return record


def serialize_d8_pass_opened(record) -> dict:
    _validate_d8_pass_opened(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_PASS_OPENED_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "account_fingerprint": record.account_fingerprint,
            "mode": record.mode.value, "epoch_seq": record.epoch_seq,
            "target_set": list(record.target_set),
            "target_set_digest": record.target_set_digest,
            "excluded_count": record.excluded_count,
            "budget_seconds": record.budget_seconds,
            "opened_at": record.opened_at.isoformat()}


def deserialize_d8_pass_opened(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_PASS_OPENED_RECORD_TYPE, D8_PASS_OPENED_KEYS)
    raw = mapping["target_set"]
    if type(raw) is not list:
        raise JournalRecordError("stored target_set must be a JSON list.")
    record = D8PassOpenedRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        account_fingerprint=mapping["account_fingerprint"],
        mode=_enum_from_value(mapping["mode"], JournalMode, "mode"),
        epoch_seq=mapping["epoch_seq"], target_set=tuple(raw),
        target_set_digest=mapping["target_set_digest"],
        excluded_count=mapping["excluded_count"],
        budget_seconds=mapping["budget_seconds"],
        opened_at=_d8_parse_utc(mapping["opened_at"], "opened_at"))
    _validate_d8_pass_opened(record)
    return record


def serialize_d8_pass_not_run(record) -> dict:
    _validate_d8_pass_not_run(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_PASS_NOT_RUN_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "reason": record.reason.value,
            "recorded_at": record.recorded_at.isoformat()}


def deserialize_d8_pass_not_run(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_PASS_NOT_RUN_RECORD_TYPE, D8_PASS_NOT_RUN_KEYS)
    record = D8PassNotRunRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        reason=_enum_from_value(mapping["reason"], D8NotRunReason, "reason"),
        recorded_at=_d8_parse_utc(mapping["recorded_at"], "recorded_at"))
    _validate_d8_pass_not_run(record)
    return record


def serialize_d8_target_admitted(record) -> dict:
    _validate_d8_target_admitted(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_TARGET_ADMITTED_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "attempt_id": record.attempt_id,
            "target_broker_order_id": record.target_broker_order_id,
            "target_set_digest": record.target_set_digest,
            "admitted_at": record.admitted_at.isoformat()}


def deserialize_d8_target_admitted(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_TARGET_ADMITTED_RECORD_TYPE,
                   D8_TARGET_ADMITTED_KEYS)
    record = D8TargetAdmittedRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        attempt_id=mapping["attempt_id"],
        target_broker_order_id=mapping["target_broker_order_id"],
        target_set_digest=mapping["target_set_digest"],
        admitted_at=_d8_parse_utc(mapping["admitted_at"], "admitted_at"))
    _validate_d8_target_admitted(record)
    return record


def serialize_d8_target_skip(record) -> dict:
    _validate_d8_target_skip(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_TARGET_SKIP_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "target_broker_order_id": record.target_broker_order_id,
            "disposition": record.disposition.value,
            "observed_at": record.observed_at.isoformat(),
            "last_observation": _d8_observation_wire(record.last_observation)}


def deserialize_d8_target_skip(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_TARGET_SKIP_RECORD_TYPE, D8_TARGET_SKIP_KEYS)
    record = D8TargetSkipRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        target_broker_order_id=mapping["target_broker_order_id"],
        disposition=_enum_from_value(mapping["disposition"],
                                     D8SkipDisposition, "disposition"),
        observed_at=_d8_parse_utc(mapping["observed_at"], "observed_at"),
        last_observation=_observation_from_raw(mapping["last_observation"]))
    _validate_d8_target_skip(record)
    return record


def serialize_d8_cancel_prepared(record) -> dict:
    _validate_d8_cancel_prepared(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_CANCEL_PREPARED_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "attempt_id": record.attempt_id,
            "account_fingerprint": record.account_fingerprint,
            "mode": record.mode.value,
            "target_set_digest": record.target_set_digest,
            "target_broker_order_id": record.target_broker_order_id,
            "client_order_id": record.client_order_id,
            "owning_prepared_seq": record.owning_prepared_seq,
            "owning_ack_seq": record.owning_ack_seq,
            "created_at": record.created_at.isoformat()}


def deserialize_d8_cancel_prepared(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_CANCEL_PREPARED_RECORD_TYPE,
                   D8_CANCEL_PREPARED_KEYS)
    record = D8CancelPreparedRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        attempt_id=mapping["attempt_id"],
        account_fingerprint=mapping["account_fingerprint"],
        mode=_enum_from_value(mapping["mode"], JournalMode, "mode"),
        target_set_digest=mapping["target_set_digest"],
        target_broker_order_id=mapping["target_broker_order_id"],
        client_order_id=mapping["client_order_id"],
        owning_prepared_seq=mapping["owning_prepared_seq"],
        owning_ack_seq=mapping["owning_ack_seq"],
        created_at=_d8_parse_utc(mapping["created_at"], "created_at"))
    _validate_d8_cancel_prepared(record)
    return record


def serialize_d8_cancel_transition(record) -> dict:
    _validate_d8_cancel_transition(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_CANCEL_TRANSITION_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "attempt_id": record.attempt_id,
            "target_broker_order_id": record.target_broker_order_id,
            "prev_state": record.prev_state.value,
            "state": record.state.value,
            "transition_at": record.transition_at.isoformat(),
            "last_observation": _d8_observation_wire(record.last_observation)}


def deserialize_d8_cancel_transition(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_CANCEL_TRANSITION_RECORD_TYPE,
                   D8_CANCEL_TRANSITION_KEYS)
    record = D8CancelTransitionRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        attempt_id=mapping["attempt_id"],
        target_broker_order_id=mapping["target_broker_order_id"],
        prev_state=_enum_from_value(mapping["prev_state"], D8CancelState,
                                    "prev_state"),
        state=_enum_from_value(mapping["state"], D8CancelState, "state"),
        transition_at=_d8_parse_utc(mapping["transition_at"],
                                    "transition_at"),
        last_observation=_observation_from_raw(mapping["last_observation"]))
    _validate_d8_cancel_transition(record)
    return record


def serialize_d8_pass_closed(record) -> dict:
    _validate_d8_pass_closed(record)
    return {"journal_schema": record.journal_schema,
            "record_type": D8_PASS_CLOSED_RECORD_TYPE,
            "seq": record.seq, "process_epoch": record.process_epoch,
            "operation_id": record.operation_id,
            "result": record.result.value, "reason": record.reason.value,
            "closed_at": record.closed_at.isoformat()}


def deserialize_d8_pass_closed(mapping: Mapping[str, Any]):
    _d8_check_type(mapping, D8_PASS_CLOSED_RECORD_TYPE, D8_PASS_CLOSED_KEYS)
    record = D8PassClosedRecord(
        journal_schema=mapping["journal_schema"], seq=mapping["seq"],
        process_epoch=mapping["process_epoch"],
        operation_id=mapping["operation_id"],
        result=_enum_from_value(mapping["result"], D8CloseResult, "result"),
        reason=_enum_from_value(mapping["reason"], D8CloseReason, "reason"),
        closed_at=_d8_parse_utc(mapping["closed_at"], "closed_at"))
    _validate_d8_pass_closed(record)
    return record


D8_SERIALIZERS: "Mapping[type, Any]" = MappingProxyType({
    ProcessEpochOpenedRecord: serialize_process_epoch_opened,
    D8PassOpenedRecord: serialize_d8_pass_opened,
    D8PassNotRunRecord: serialize_d8_pass_not_run,
    D8TargetAdmittedRecord: serialize_d8_target_admitted,
    D8TargetSkipRecord: serialize_d8_target_skip,
    D8CancelPreparedRecord: serialize_d8_cancel_prepared,
    D8CancelTransitionRecord: serialize_d8_cancel_transition,
    D8PassClosedRecord: serialize_d8_pass_closed,
})
D8_DESERIALIZERS: "Mapping[str, Any]" = MappingProxyType({
    PROCESS_EPOCH_OPENED_RECORD_TYPE: deserialize_process_epoch_opened,
    D8_PASS_OPENED_RECORD_TYPE: deserialize_d8_pass_opened,
    D8_PASS_NOT_RUN_RECORD_TYPE: deserialize_d8_pass_not_run,
    D8_TARGET_ADMITTED_RECORD_TYPE: deserialize_d8_target_admitted,
    D8_TARGET_SKIP_RECORD_TYPE: deserialize_d8_target_skip,
    D8_CANCEL_PREPARED_RECORD_TYPE: deserialize_d8_cancel_prepared,
    D8_CANCEL_TRANSITION_RECORD_TYPE: deserialize_d8_cancel_transition,
    D8_PASS_CLOSED_RECORD_TYPE: deserialize_d8_pass_closed,
})


# ---------------------------------------------------------------------------
# Shared D8 state and rules (writer and replay use exactly these)
# ---------------------------------------------------------------------------

class D8Target(NamedTuple):
    """One journal-selected target. Primitives only."""

    client_order_id: str
    broker_order_id: str
    owning_prepared_seq: int
    owning_ack_seq: int


class D8Inventory(NamedTuple):
    """
    The journal-only selection snapshot at `as_of_seq`. The broker is never
    listed; an order unknown to this epoch's span is never examined and
    never claimed absent.
    """

    epoch: ProcessEpochOpenedRecord
    as_of_seq: int
    targets: Tuple[D8Target, ...]
    excluded: Tuple[Tuple[str, str], ...]
    blocked_by_liquidation: bool


class D8TargetState(NamedTuple):
    """What the journal holds for ONE target, from any operation."""

    operation_id: str
    target_broker_order_id: str
    attempt_id: Optional[str] = None
    skip: Optional[D8SkipDisposition] = None
    prepared: Optional[D8CancelPreparedRecord] = None
    state: Optional[D8CancelState] = None


class D8OperationState(NamedTuple):
    """One opened pass."""

    operation_id: str
    process_epoch: str
    opened: D8PassOpenedRecord
    closed: Optional[D8PassClosedRecord] = None


class D8JournalState(NamedTuple):
    """
    The D8 family as durably recorded. IMMUTABLE; replaced per append.
    `epochs` is in sequence order; the current epoch at any new record is the
    last one (positional `cur(s)`). `span_outcome` is the current span's
    one opened-XOR-not_run record, if any. `epoch_activity` lists the epochs
    that carry at least one D8 record (diagnostic only).
    """

    epochs: Tuple[ProcessEpochOpenedRecord, ...] = ()
    span_outcome: Optional[object] = None
    operations: Mapping[str, D8OperationState] = MappingProxyType({})
    targets: Mapping[str, D8TargetState] = MappingProxyType({})
    attempts: Mapping[str, str] = MappingProxyType({})
    not_run: Tuple[D8PassNotRunRecord, ...] = ()
    epoch_activity: frozenset = frozenset()


EMPTY_D8_STATE = D8JournalState()


class D8OwnershipContext(NamedTuple):
    """
    The non-D8 journal facts O(target) reads, built identically by the
    writer (from its published state) and by replay (from its folds).
    `intents` maps client_order_id -> (JournalState, broker_order_id or None,
    PREPARED seq).
    """

    header_fingerprint: str
    header_mode: "JournalMode"
    intents: Mapping[str, Tuple[Any, Optional[str], int]]
    ack_seqs: Mapping[str, int]
    legacy_cancel_targets: frozenset
    transition_holders: Mapping[str, Any]
    observations: Any
    liquidation_present: bool


def d8_conflict_targets(state: D8JournalState) -> frozenset:
    """Every target that holds ANY D8 record (legacy-cancel guard)."""
    return frozenset(state.targets)


def _d8_target_ownership_error(ctx: D8OwnershipContext, epoch_seq: int,
                               client_order_id: str, broker_order_id: str,
                               as_of_seq: int,
                               d8_targets: Mapping[str, D8TargetState],
                               own_operation: Optional[str]
                               ) -> Optional[Tuple[str, str]]:
    """O(target) at *as_of_seq*. Returns (reason, message) or None."""
    held = ctx.intents.get(client_order_id)
    if held is None:
        return "binding_failure", "the intent is not in this journal"
    state, broker_id, prepared_seq = held
    if prepared_seq <= epoch_seq:
        return ("prior_epoch",
                "the intent was prepared before this process epoch")
    if state is not JournalState.ACKNOWLEDGED or broker_id is None:
        return "not_acknowledged", "the intent is not ACKNOWLEDGED"
    if broker_id != broker_order_id:
        return "binding_failure", "the intent's broker id differs"
    ack_seq = ctx.ack_seqs.get(client_order_id)
    if ack_seq is None or not (epoch_seq < prepared_seq < ack_seq < as_of_seq):
        return ("binding_failure",
                "W(E) < owning_prepared_seq < owning_ack_seq < seq fails")
    if broker_order_id in ctx.legacy_cancel_targets:
        return ("legacy_cancel_conflict",
                "a legacy cancellation names this target")
    existing = d8_targets.get(broker_order_id)
    if existing is not None and existing.operation_id != own_operation:
        return "d8_conflict", "another D8 operation already holds the target"
    holders = set(ctx.transition_holders.get(broker_order_id, ()))
    if holders != {client_order_id}:
        return ("holder_conflict",
                "the transition holders are not exactly this intent")
    observations = ctx.observations
    error = broker_ownership_error(
        intent_id=client_order_id, broker_order_id=broker_order_id,
        source=OwnershipSource.OBSERVATION,
        transition_broker_order_id=broker_id,
        transition_holders=ctx.transition_holders,
        observation_owners=observations.owners,
        observation_reservations=observations.reservations)
    if error is not None:
        return "holder_conflict", error
    return None


def d8_inventory(state: D8JournalState, ctx: D8OwnershipContext,
                 as_of_seq: int) -> D8Inventory:
    """The ONE selection predicate; writer snapshot and replay parity."""
    if not state.epochs:
        raise JournalRecordError("no process epoch: D8 selection refused")
    epoch = state.epochs[-1]
    eligible, excluded = [], []
    for cid in sorted(ctx.intents):
        _state, broker_id, _prep = ctx.intents[cid]
        error = _d8_target_ownership_error(
            ctx, epoch.seq, cid, broker_id or "", as_of_seq, state.targets,
            None)
        if error is None:
            eligible.append(D8Target(
                client_order_id=cid, broker_order_id=broker_id,
                owning_prepared_seq=_prep,
                owning_ack_seq=ctx.ack_seqs[cid]))
        else:
            excluded.append((cid, error[0]))
    return D8Inventory(
        epoch=epoch, as_of_seq=as_of_seq,
        targets=tuple(sorted(eligible, key=lambda t: t.broker_order_id)),
        excluded=tuple(excluded),
        blocked_by_liquidation=bool(ctx.liquidation_present))


def _d8_epoch_error(state: D8JournalState, record) -> Optional[str]:
    if not state.epochs:
        return "D8 record without a process epoch"
    if record.process_epoch != state.epochs[-1].process_epoch:
        return "foreign or stale process epoch (positional cur(s))"
    return None


def _d8_open_operation(state: D8JournalState, record
                       ) -> Tuple[Optional[str], Optional[D8OperationState]]:
    op = state.operations.get(record.operation_id)
    if op is None or op.process_epoch != record.process_epoch:
        return "no opened pass for this operation in this epoch", None
    if state.span_outcome is not op.opened:
        return "the operation's epoch span is closed", None
    if op.closed is not None:
        return "the pass is already closed", None
    return None, op


def d8_record_error(state: D8JournalState, record,
                    ctx: D8OwnershipContext) -> Optional[str]:
    """
    Every precondition for appending/folding ONE D8 or epoch record at
    `record.seq`, or None. PURE; identical in writer and replay.
    """
    t = type(record)
    if t is ProcessEpochOpenedRecord:
        if record.account_fingerprint != ctx.header_fingerprint \
                or record.mode is not ctx.header_mode:
            return "epoch account/mode differs from the journal header"
        if any(e.process_epoch == record.process_epoch for e in state.epochs):
            return "duplicate process_epoch"
        return None
    error = _d8_epoch_error(state, record)
    if error is not None:
        return error
    epoch = state.epochs[-1]
    if t is D8PassNotRunRecord:
        if state.span_outcome is not None:
            return "this epoch span already has an opened or not_run record"
        return None
    if t is D8PassOpenedRecord:
        if state.span_outcome is not None:
            return "this epoch span already has an opened or not_run record"
        if record.operation_id in state.operations:
            return "duplicate operation_id"
        if record.account_fingerprint != ctx.header_fingerprint \
                or record.mode is not ctx.header_mode:
            return "pass account/mode differs from the journal header"
        if record.epoch_seq != epoch.seq:
            return "epoch_seq is not the current epoch's sequence"
        inventory = d8_inventory(state, ctx, record.seq)
        if inventory.blocked_by_liquidation:
            return "a liquidation attempt is present (conflicting debt)"
        expected = tuple(t_.broker_order_id for t_ in inventory.targets)
        if record.target_set != expected:
            return "target_set is not exactly the eligible journal inventory"
        if record.excluded_count != len(inventory.excluded):
            return "excluded_count does not match the journal inventory"
        return None
    error, op = _d8_open_operation(state, record)
    if error is not None:
        return error
    if t is D8PassClosedRecord:
        if record.result is D8CloseResult.COMPLETE:
            for target in op.opened.target_set:
                held = state.targets.get(target)
                ok = held is not None and held.operation_id == \
                    record.operation_id and (
                        held.skip in D8_COMPLETE_SKIPS
                        or (held.prepared is not None
                            and held.state in D8_COMPLETE_STATES))
                if not ok:
                    return ("'complete' requires every target transitioned "
                            "ACKNOWLEDGED/REJECTED or skipped terminal/"
                            "absent/inconclusive/permanent_failure")
        return None
    target = record.target_broker_order_id
    if target not in op.opened.target_set:
        return "the target is not in the operation's frozen target set"
    held = state.targets.get(target)
    if held is not None and held.operation_id != record.operation_id:
        return "another D8 operation already holds the target"
    if t is D8TargetAdmittedRecord:
        if record.target_set_digest != op.opened.target_set_digest:
            return "target_set_digest differs from the opened pass"
        if held is not None:
            return "the target was already admitted or skipped (D-5)"
        if record.attempt_id in state.attempts:
            return "duplicate attempt_id"
        return None
    if t is D8TargetSkipRecord:
        if held is not None and (held.skip is not None
                                 or held.prepared is not None):
            return "the target already holds a skip or a PREPARED (D-5)"
        if record.disposition in D8_ADMITTED_SKIPS:
            if held is None or held.attempt_id is None:
                return "this skip requires a durable ADMITTED"
        elif held is not None:
            return "a not_admitted skip requires no D8 record for the target"
        return None
    if t is D8CancelPreparedRecord:
        if held is None or held.attempt_id is None:
            return "PREPARED requires a durable ADMITTED"
        if held.skip is not None or held.prepared is not None:
            return "PREPARED after a skip or a second PREPARED (D-5)"
        if record.attempt_id != held.attempt_id:
            return "attempt_id differs from the ADMITTED record"
        if record.target_set_digest != op.opened.target_set_digest:
            return "target_set_digest differs from the opened pass"
        if record.account_fingerprint != ctx.header_fingerprint \
                or record.mode is not ctx.header_mode:
            return "PREPARED account/mode differs from the journal header"
        if ctx.liquidation_present:
            return "a liquidation attempt is present (conflicting debt)"
        own = _d8_target_ownership_error(
            ctx, epoch.seq, record.client_order_id, target, record.seq,
            state.targets, record.operation_id)
        if own is not None:
            return "O(target) refused: %s (%s)" % own
        intent = ctx.intents[record.client_order_id]
        if record.owning_prepared_seq != intent[2] \
                or record.owning_ack_seq != ctx.ack_seqs.get(
                    record.client_order_id):
            return "owning_prepared_seq/owning_ack_seq do not match"
        return None
    if t is D8CancelTransitionRecord:
        if held is None or held.prepared is None:
            return "an outcome requires a durable D8 PREPARED"
        if record.attempt_id != held.attempt_id:
            return "attempt_id differs from the PREPARED record"
        if held.state is not D8CancelState.PREPARED \
                or record.prev_state is not D8CancelState.PREPARED:
            return "the attempt already has its one outcome"
        return None
    return "unknown D8 record type %s" % t.__name__


def apply_d8_record(state: D8JournalState, record) -> D8JournalState:
    """The new family state after *record* (already checked). PURE."""
    t = type(record)
    if t is ProcessEpochOpenedRecord:
        return state._replace(epochs=state.epochs + (record,),
                              span_outcome=None)
    activity = state.epoch_activity | {record.process_epoch}
    if t is D8PassNotRunRecord:
        return state._replace(span_outcome=record,
                              not_run=state.not_run + (record,),
                              epoch_activity=activity)
    if t is D8PassOpenedRecord:
        ops = dict(state.operations)
        ops[record.operation_id] = D8OperationState(
            operation_id=record.operation_id,
            process_epoch=record.process_epoch, opened=record)
        return state._replace(span_outcome=record,
                              operations=MappingProxyType(ops),
                              epoch_activity=activity)
    if t is D8PassClosedRecord:
        ops = dict(state.operations)
        ops[record.operation_id] = ops[record.operation_id]._replace(
            closed=record)
        return state._replace(operations=MappingProxyType(ops),
                              epoch_activity=activity)
    targets = dict(state.targets)
    attempts = dict(state.attempts)
    target = record.target_broker_order_id
    held = targets.get(target) or D8TargetState(
        operation_id=record.operation_id, target_broker_order_id=target)
    if t is D8TargetAdmittedRecord:
        held = held._replace(attempt_id=record.attempt_id)
        attempts[record.attempt_id] = target
    elif t is D8TargetSkipRecord:
        held = held._replace(skip=record.disposition)
    elif t is D8CancelPreparedRecord:
        held = held._replace(prepared=record, state=D8CancelState.PREPARED)
    elif t is D8CancelTransitionRecord:
        held = held._replace(state=record.state)
    targets[target] = held
    return state._replace(targets=MappingProxyType(targets),
                          attempts=MappingProxyType(attempts),
                          epoch_activity=activity)


def d8_blocking_attempt_ids(state: D8JournalState) -> Tuple[str, ...]:
    """Every attempt with a durable PREPARED, in ANY state (C-3)."""
    return tuple(sorted(held.attempt_id for held in state.targets.values()
                        if held.prepared is not None))


def d8_epochs_without_activity(state: D8JournalState) -> int:
    """Diagnostic only (OD-B3): epochs whose span carries no D8 record."""
    return sum(1 for e in state.epochs
               if e.process_epoch not in state.epoch_activity)
