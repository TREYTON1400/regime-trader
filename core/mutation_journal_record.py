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
from enum import Enum
from typing import Any, Mapping, NamedTuple, Optional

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


class JournalMode(Enum):
    """Trading destination a journal is bound to."""

    PAPER = "paper"
    LIVE = "live"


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
