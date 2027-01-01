"""
core/submission_recovery_observer.py -- F17 Slice B: an ISOLATED,
OBSERVATION-ONLY pass over a journal's outstanding submission debt.

WHAT THIS IS. A function that, for each outstanding submission obligation in
an already-verified replay, makes at most one exact `client_order_id` lookup
through a narrow injected client and classifies what that one read
established. It returns a bounded, immutable report. That is all.

WHAT THIS IS NOT -- and every line below depends on the distinction:

  * NOT RESOLUTION. Every classification, including an exact-identity order
    observed `filled`, leaves the obligation BLOCKING. A terminal order
    status is a fact about ONE ORDER at ONE OBSERVATION; it is not account,
    position or working-order reconciliation. Nothing here discharges debt.
  * NOT A JOURNAL WRITER. No record of any kind is appended. The module
    imports no writer, no session and no record constructor, and takes no
    runtime, authority, lease, permit or boundary.
  * NOT A MUTATION PATH. The client is used through exactly three members --
    `is_paper`, `account_identity()` and
    `lookup_order_evidence_by_client_order_id`.
    Nothing is submitted, cancelled, replaced, liquidated or resent.
  * NOT AN ADMISSION INPUT. The report carries no admission-safe flag,
    clearance token or authority. Only a fresh replay decides admission,
    and the obligations it reads are untouched by this pass.
  * UNWIRED. Its one production importer is the submission-observation
    recorder (`core/submission_observation_recorder.py`), which is itself
    unwired; census tests pin both. Startup integration is a separate,
    unapproved slice.

ABSENT IS NOT PROOF OF NO SUBMISSION. Only the client's narrow ABSENT (HTTP
404 with Alpaca code 40410000) is reported as `ABSENT`, and it stays
blocking. A lookup failure is never ABSENT and never terminal.

BOUNDS, STATED EXACTLY. The observer makes AT MOST ONE lookup INVOCATION per
eligible obligation, in deterministic order, and adds no retry of its own.
That invocation is the client's:
`AlpacaClient.lookup_order_evidence_by_client_order_id` runs through
`_with_retry`, so one invocation may issue several HTTP requests with
backoff. No wall-clock deadline is enforced here, per lookup
or per pass; a total startup bound is an unresolved policy decision.

FIELD COMPARISON IS EXACT, AND UNKNOWN EQUIVALENCE IS INCONSISTENCY. The
FOUND order -- as shaped by `AlpacaClient._order_to_dict` -- must carry the
exact `client_order_id`, a canonical UUID `id`, and, against the replayed
PREPARED record: the identical `symbol` string (no canonical/broker symbol
translation), the identical `side`, `type` and `time_in_force` values, a
finite `qty` exactly equal to the recorded quantity, and a `limit_price`
exactly equal for a LIMIT order and absent for a MARKET order, with no
`stop_price`. There is no numeric tolerance. A notional-sized intent cannot
be compared at all (the shaped order carries no notional) and is therefore
always INCONSISTENT_FIELDS. Venue rounding and crypto symbol forms are
UNKNOWN broker semantics and fail closed here.

FILL PRICE. Whatever the status, a positive `filled_qty` requires a finite,
positive `filled_avg_price`; a zero fill may report it absent (None) or
exactly zero. A missing key or any other representation is inconsistent.

UNREPORTED FILL. The shaped order turns an SDK `filled_qty` of None into 0.0,
so its value alone cannot say "zero". The evidence read's
`filled_qty_present` can: when it is False, `filled_qty` is a mismatched
field whatever the status, and every other check still runs.

OWNERSHIP. A canonical broker order id in a FOUND body -- whether or not the
other fields are consistent -- that differs from the id the journal already
holds for that intent, that belongs to another intent in the journal, or
that two observed intents share, is an ownership conflict: the pass ABORTS
with `SubmissionObservationAborted` and returns no report. Checking an
inconsistent observation's id is not attributing it: such an observation
records no ATTRIBUTED broker id. It carries that canonical id only as
`candidate_broker_order_id`, which is CHECK-ONLY -- evidence a later
ownership check may compare against, never attribution and never a
reservation. Every other kind's candidate is None.

COMPLETENESS. Before any client contact -- including on an empty batch --
every intent in the replay must be well-formed, and the supplied obligations
must be exactly the intents in `RECONCILIATION_STATES`. An omission refuses
the input; nothing is manufactured to fill it.
"""
from __future__ import annotations

import math
import re
import uuid
from collections.abc import Mapping
from enum import Enum
from typing import Any, Optional, Tuple

from core.alpaca_client import (
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome,
)
from core.cancel_reconciler import _KNOWN_LIVE_STATUSES
from core.mutation_journal import account_fingerprint
from core.mutation_journal_record import (
    RECONCILIATION_STATES,
    JournalMode,
    JournalOrderType,
    JournalRecordError,
    JournalState,
    verify_prepared_identity,
)
# `ReplayResult` IS DELIBERATELY NOT IMPORTED. The replay module has exactly
# one consumer, the session module, and that leaf shape is a pinned census.
# The observer instead VALIDATES every field it reads from the replay it is
# handed -- exact types, journal-state membership and each PREPARED record's
# own identity -- so a wrong-shaped or forged input is refused before any
# lookup either way.
# THE TERMINAL TAXONOMY IS IMPORTED, NEVER RESTATED -- the same discipline
# `cancel_reconciler` follows. `_CANCELLED_STATUSES` is deliberately NOT
# used: it includes `pending_cancel` and other not-yet-dead statuses.
from core.order_executor import _FILLED_STATUSES, _TERMINAL_DEAD_STATUSES

__all__ = [
    "ObservationKind",
    "AbortReason",
    "SubmissionObservation",
    "SubmissionObservationReport",
    "SubmissionObservationAborted",
    "classify_observation",
    "observe_submission_debt",
]


class ObservationKind(Enum):
    """
    What one exact lookup established about one obligation. EVERY MEMBER
    LEAVES THE OBLIGATION BLOCKING; the split exists so an operator can tell
    which kind of nothing -- or which order fact -- was established.
    """

    #: Exact identity, all compared fields equal, status filled. An order
    #: fact only -- not position or account reconciliation.
    TERMINAL_FILLED = "terminal_filled"
    #: Exact identity, all compared fields equal, status in the repository's
    #: dead-terminal set. May still carry a partial fill.
    TERMINAL_DEAD = "terminal_dead"
    #: Exact identity, all compared fields equal, a recognised live status.
    WORKING = "working"
    #: Exact identity, all compared fields equal, a status this build does
    #: not recognise. Establishes nothing about disposition.
    UNKNOWN_STATUS = "unknown_status"
    #: FOUND, but a compared field is missing, malformed, nonfinite or
    #: different. The order is not attributed to the intent.
    INCONSISTENT_FIELDS = "inconsistent_fields"
    #: The client's narrow ABSENT (404 + 40410000). Not proof of no
    #: submission.
    ABSENT = "absent"
    #: The lookup established nothing (5xx, timeout, reset, rate limit after
    #: the client's budget, malformed 404, unrecognised outcome or result).
    LOOKUP_INCONCLUSIVE = "lookup_inconclusive"
    #: The lookup cannot succeed as issued (400/401/403/422). Not absence.
    LOOKUP_PERMANENT_FAILURE = "lookup_permanent_failure"


class AbortReason(Enum):
    """Why a pass ended without a report. Fixed vocabulary."""

    INVALID_INPUT = "invalid_input"
    PROVENANCE_MISMATCH = "provenance_mismatch"
    INVALID_OBLIGATION = "invalid_obligation"
    IDENTITY_MISMATCH = "identity_mismatch"
    BROKER_ID_CONFLICT = "broker_id_conflict"


class SubmissionObservationAborted(RuntimeError):
    """
    The pass ended WITHOUT a report. Nothing was written; every obligation
    remains exactly as the journal records it.

    The message is a fixed sentence per reason. `client_order_id` is this
    application's own deterministic identity, when one is implicated; no
    broker payload, account identifier or caller object is rendered.
    """

    def __init__(self, reason: AbortReason, *,
                 client_order_id: Optional[str] = None,
                 lookups_completed: int = 0) -> None:
        super().__init__(
            "submission observation aborted (%s); no report was produced, "
            "nothing was written, and every obligation remains blocking."
            % reason.value)
        self.reason = reason
        self.client_order_id = client_order_id
        self.lookups_completed = lookups_completed


class SubmissionObservation:
    """
    One obligation's observation. IMMUTABLE and BOUNDED.

    No raw payload, account identifier, exception message or rendered object
    is held: only enum members, this application's own `client_order_id`, a
    canonical broker UUID when FOUND and consistent, a status string from a
    known vocabulary, field NAMES on inconsistency, structured HTTP facts and
    an exception CLASS NAME.
    """

    __slots__ = ("client_order_id", "starting_state", "kind",
                 "broker_order_id", "candidate_broker_order_id", "status",
                 "filled_quantity", "mismatched_fields", "http_status",
                 "broker_code", "exception_type")

    def __init__(self, *, client_order_id: str, starting_state: JournalState,
                 kind: ObservationKind,
                 broker_order_id: Optional[str] = None,
                 candidate_broker_order_id: Optional[str] = None,
                 status: Optional[str] = None,
                 filled_quantity: Optional[float] = None,
                 mismatched_fields: Tuple[str, ...] = (),
                 http_status: Optional[int] = None,
                 broker_code: Optional[int] = None,
                 exception_type: Optional[str] = None) -> None:
        for name, value in (
                ("client_order_id", client_order_id),
                ("starting_state", starting_state), ("kind", kind),
                ("broker_order_id", broker_order_id),
                ("candidate_broker_order_id", candidate_broker_order_id),
                ("status", status),
                ("filled_quantity", filled_quantity),
                ("mismatched_fields", tuple(mismatched_fields)),
                ("http_status", http_status), ("broker_code", broker_code),
                ("exception_type", exception_type)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("SubmissionObservation is immutable")

    @property
    def remains_blocking(self) -> bool:
        """Always True. No observation discharges an obligation."""
        return True

    def __repr__(self) -> str:
        return ("SubmissionObservation(client_order_id=%r, starting_state=%s, "
                "kind=%s)" % (self.client_order_id, self.starting_state.value,
                              self.kind.value))


class SubmissionObservationReport:
    """
    The result of one COMPLETE pass. Immutable.

    It has no admission flag and no notion of "safe". `observations` is in
    deterministic obligation order and covers every obligation the replay
    held as blocking; each one still is.
    """

    __slots__ = ("observations",)

    def __init__(self, observations: Tuple[SubmissionObservation, ...]):
        object.__setattr__(self, "observations", tuple(observations))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("SubmissionObservationReport is immutable")

    @property
    def obligations_remaining_blocking(self) -> Tuple[str, ...]:
        """Every observed obligation's id. All remain blocking."""
        return tuple(o.client_order_id for o in self.observations)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

# WHOLE-STRING, via `fullmatch`. A `match` with `$` would also accept one
# trailing newline, which the durable record's domain refuses.
_EXCEPTION_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,63}")


def _bounded_int(value: Any) -> Optional[int]:
    return value if type(value) is int else None


def _bounded_exception_name(value: Any) -> Optional[str]:
    if type(value) is str and _EXCEPTION_NAME.fullmatch(value):
        return value
    return None


def _finite_number(value: Any) -> Optional[float]:
    """A real, finite int/float (never bool), else None."""
    if type(value) not in (int, float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _canonical_uuid(value: Any) -> Optional[str]:
    """`value` iff it is exact-`str` canonical UUID text, else None."""
    if type(value) is not str:
        return None
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return None
    return value if str(parsed) == value else None


def _mismatched_fields(prepared, order: dict) -> Tuple[str, ...]:
    """
    Names of the compared fields that are missing, malformed, nonfinite or
    different. Empty tuple means every compared field is exactly equal.
    """
    bad = []

    def _exact_str(field: str, expected: str) -> None:
        value = order.get(field)
        if type(value) is not str or value != expected:
            bad.append(field)

    _exact_str("symbol", prepared.symbol)
    _exact_str("side", prepared.side.value)
    _exact_str("type", prepared.order_type.value)
    _exact_str("time_in_force", prepared.time_in_force.value)

    # QUANTITY. A notional-sized intent cannot be compared: the shaped
    # order has no notional field, so equivalence is unknown -- inconsistent.
    qty = _finite_number(order.get("qty"))
    if prepared.qty is None or qty is None or qty != prepared.qty:
        bad.append("qty")

    # PRICE. Exact for LIMIT; must be absent for MARKET. No stop price is
    # ever sent by this application, so one appearing is inconsistent.
    raw_limit = order.get("limit_price")
    if prepared.order_type is JournalOrderType.LIMIT:
        limit = _finite_number(raw_limit)
        if limit is None or prepared.limit_price is None \
                or limit != prepared.limit_price:
            bad.append("limit_price")
    elif raw_limit is not None:
        bad.append("limit_price")
    if order.get("stop_price") is not None:
        bad.append("stop_price")

    return tuple(bad)


def classify_observation(*, client_order_id: str, starting_state: JournalState,
                         prepared, result: Any
                         ) -> Tuple[SubmissionObservation, Optional[str]]:
    """
    Classify ONE lookup result. PURE: no network, no journal, no logging.

    Returns the observation and, whenever a FOUND order body carries a
    CANONICAL broker order id -- consistent fields or not -- that id, for the
    caller's ownership checks; otherwise None. Returning it for an
    INCONSISTENT_FIELDS observation is deliberate and is NOT attribution:
    the observation records no ATTRIBUTED broker id, only the same id as
    its check-only `candidate_broker_order_id`. An inconsistent
    symbol, quantity, price or status must never hide an ownership conflict
    the id alone would reveal.

    Raises:
        SubmissionObservationAborted: the FOUND order's identity does not
            match the one asked for (IDENTITY_MISMATCH).
    """
    def _obs(kind, **extra):
        return SubmissionObservation(client_order_id=client_order_id,
                                     starting_state=starting_state,
                                     kind=kind, **extra)

    if type(result) is not OrderEvidenceResult or (
            result.outcome is OrderLookupOutcome.FOUND
            and type(result.filled_qty_present) is not bool):
        # An unrecognised result shape is not evidence of anything. The
        # recorder refuses these before this function is reached.
        return _obs(ObservationKind.LOOKUP_INCONCLUSIVE), None

    facts = dict(http_status=_bounded_int(result.http_status),
                 broker_code=_bounded_int(result.broker_code),
                 exception_type=_bounded_exception_name(
                     result.exception_type))
    outcome = result.outcome

    if outcome is OrderLookupOutcome.ABSENT:
        return _obs(ObservationKind.ABSENT, **facts), None
    if outcome is OrderLookupOutcome.PERMANENT_FAILURE:
        return _obs(ObservationKind.LOOKUP_PERMANENT_FAILURE, **facts), None
    if outcome is not OrderLookupOutcome.FOUND:
        # INCONCLUSIVE, and any member a newer build might add.
        return _obs(ObservationKind.LOOKUP_INCONCLUSIVE, **facts), None

    # -- FOUND --------------------------------------------------------------
    # IDENTITY FIRST. A result or order body naming a DIFFERENT identity is
    # a broken contract, not data: abort. A body with no usable identity or
    # no body at all attributes nothing: inconsistent.
    if result.client_order_id != client_order_id:
        raise SubmissionObservationAborted(
            AbortReason.IDENTITY_MISMATCH, client_order_id=client_order_id)
    order = result.order
    if not isinstance(order, dict):
        return _obs(ObservationKind.INCONSISTENT_FIELDS,
                    mismatched_fields=("order",)), None
    echoed = order.get("client_order_id")
    if echoed != client_order_id:
        if type(echoed) is str and echoed:
            raise SubmissionObservationAborted(
                AbortReason.IDENTITY_MISMATCH,
                client_order_id=client_order_id)
        # Unattributed -- but a canonical id it carries still goes to the
        # ownership checks, for the same reason as any inconsistent field,
        # and is kept on the observation as a check-only candidate.
        candidate = _canonical_uuid(order.get("id"))
        return _obs(ObservationKind.INCONSISTENT_FIELDS,
                    candidate_broker_order_id=candidate,
                    mismatched_fields=("client_order_id",)), candidate

    broker_order_id = _canonical_uuid(order.get("id"))
    mismatched = list(_mismatched_fields(prepared, order))
    if broker_order_id is None:
        mismatched.insert(0, "id")

    status_raw = order.get("status")
    status = status_raw.lower() if type(status_raw) is str else None
    filled = _finite_number(order.get("filled_qty"))
    if result.filled_qty_present is not True:
        # NOT REPORTED. `filled` is then the client's 0.0 stand-in, never a
        # venue fact, so no status may be recorded with it.
        mismatched.append("filled_qty")
    elif filled is None or filled < 0 or (
            prepared.qty is not None and filled > prepared.qty):
        mismatched.append("filled_qty")
    elif status in _FILLED_STATUSES and filled != prepared.qty:
        mismatched.append("filled_qty")

    # FILL PRICE, FOR EVERY STATUS. `_order_to_dict` always carries the key,
    # as a float or None. A positive fill needs a finite, positive average;
    # a zero fill may report it absent (None) or exactly zero. A missing key,
    # a bool, a string, a nonfinite or negative value, or a price on a zero
    # fill is an unknown or contradictory representation: inconsistent.
    if "filled_avg_price" not in order:
        mismatched.append("filled_avg_price")
    else:
        raw_avg = order["filled_avg_price"]
        avg = _finite_number(raw_avg)
        if filled is not None and filled > 0:
            if avg is None or avg <= 0:
                mismatched.append("filled_avg_price")
        elif filled is not None and filled == 0:
            if raw_avg is not None and avg != 0:
                mismatched.append("filled_avg_price")

    if mismatched:
        return _obs(ObservationKind.INCONSISTENT_FIELDS,
                    candidate_broker_order_id=broker_order_id,
                    mismatched_fields=tuple(mismatched)), broker_order_id

    if status in _FILLED_STATUSES:
        kind = ObservationKind.TERMINAL_FILLED
    elif status in _TERMINAL_DEAD_STATUSES:
        kind = ObservationKind.TERMINAL_DEAD
    elif status in _KNOWN_LIVE_STATUSES:
        kind = ObservationKind.WORKING
    else:
        return _obs(ObservationKind.UNKNOWN_STATUS,
                    broker_order_id=broker_order_id,
                    filled_quantity=filled), broker_order_id
    return _obs(kind, broker_order_id=broker_order_id, status=status,
                filled_quantity=filled), broker_order_id


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

def _validate_replay_shape(replay: Any) -> None:
    """The journal-wide fields this pass reads, by exact type."""
    if replay is None or \
            type(getattr(replay, "mode", None)) is not JournalMode or \
            type(getattr(replay, "account_fingerprint", None)) is not str or \
            not isinstance(getattr(replay, "intents", None), Mapping) or \
            not hasattr(replay, "reconciliation"):
        raise SubmissionObservationAborted(AbortReason.INVALID_INPUT)


def _validate_batch(replay: Any) -> Tuple[Tuple[str, Any], ...]:
    """
    Validate every obligation BEFORE any network contact. Returns the
    obligations as (client_order_id, intent) in deterministic order.
    """
    ids = replay.reconciliation
    if type(ids) is not tuple or not all(type(cid) is str for cid in ids) \
            or len(set(ids)) != len(ids):
        raise SubmissionObservationAborted(AbortReason.INVALID_OBLIGATION)
    obligations = []
    for cid in sorted(ids):
        intent = replay.intents.get(cid)
        if intent is None \
                or getattr(intent, "client_order_id", None) != cid \
                or type(getattr(intent, "state", None)) is not JournalState \
                or intent.state not in RECONCILIATION_STATES:
            raise SubmissionObservationAborted(
                AbortReason.INVALID_OBLIGATION, client_order_id=cid)
        try:
            verified = verify_prepared_identity(intent.prepared)
        except JournalRecordError:
            verified = None
        if verified != cid:
            raise SubmissionObservationAborted(
                AbortReason.INVALID_OBLIGATION, client_order_id=cid)
        obligations.append((cid, intent))

    # COMPLETENESS, BEFORE ANY CLIENT CONTACT -- including the empty fast
    # path. Every intent the replay holds must be well-formed enough to say
    # whether it is debt, and the supplied obligations must be EXACTLY the
    # intents in RECONCILIATION_STATES. An omitted obligation would let a
    # pass report on less than the journal owes; nothing is manufactured to
    # fill the gap -- the input is refused. Nonblocking intents are allowed
    # and are not obligations.
    expected = set()
    for key, intent in replay.intents.items():
        if type(key) is not str \
                or getattr(intent, "client_order_id", None) != key \
                or type(getattr(intent, "state", None)) is not JournalState:
            raise SubmissionObservationAborted(
                AbortReason.INVALID_INPUT,
                client_order_id=key if type(key) is str else None)
        try:
            verified = verify_prepared_identity(
                getattr(intent, "prepared", None))
        except JournalRecordError:
            verified = None
        if verified != key:
            raise SubmissionObservationAborted(
                AbortReason.INVALID_INPUT, client_order_id=key)
        if intent.state in RECONCILIATION_STATES:
            expected.add(key)
    omitted = sorted(expected - set(ids))
    if omitted or len(expected) != len(ids):
        raise SubmissionObservationAborted(
            AbortReason.INVALID_INPUT,
            client_order_id=omitted[0] if omitted else None)

    # Broker ids the journal already holds must already be unique across
    # intents; if not, no FOUND order can be attributed safely.
    seen = {}
    for cid, intent in replay.intents.items():
        known = getattr(intent, "broker_order_id", None)
        if known is None:
            continue
        if type(known) is not str:
            raise SubmissionObservationAborted(
                AbortReason.INVALID_OBLIGATION,
                client_order_id=cid if type(cid) is str else None)
        if known in seen and seen[known] != cid:
            raise SubmissionObservationAborted(
                AbortReason.BROKER_ID_CONFLICT, client_order_id=cid)
        seen[known] = cid
    return tuple(obligations)


def _verify_provenance(replay: Any, client: Any) -> None:
    """
    The CLIENT must prove it addresses the journal's account and mode, from
    its own resolved state -- never from a label the caller passes.
    """
    is_paper = client.is_paper
    if type(is_paper) is not bool:
        raise SubmissionObservationAborted(AbortReason.PROVENANCE_MISMATCH)
    client_mode = JournalMode.PAPER if is_paper else JournalMode.LIVE
    if client_mode is not replay.mode:
        raise SubmissionObservationAborted(AbortReason.PROVENANCE_MISMATCH)
    account_id = client.account_identity()
    try:
        fingerprint = account_fingerprint(replay.mode, account_id)
    except Exception:
        raise SubmissionObservationAborted(
            AbortReason.PROVENANCE_MISMATCH) from None
    if fingerprint != replay.account_fingerprint:
        raise SubmissionObservationAborted(AbortReason.PROVENANCE_MISMATCH)


def observe_submission_debt(*, replay: Any, client: Any
                            ) -> SubmissionObservationReport:
    """
    Observe -- never resolve -- every outstanding submission obligation.

    Order of operations: validate the replay's shape and the whole batch, then
    verify the client's own account/mode provenance, and only then make at
    most one lookup invocation per obligation, in sorted `client_order_id`
    order. A complete pass returns a report; an identity or ownership
    conflict aborts with no report. Whatever the client's lookup RAISES
    propagates unchanged, except `OrderLookupIdentityError`, which aborts
    as IDENTITY_MISMATCH. Nothing raised is swallowed or converted to an
    outcome HERE. Note that the genuine `AlpacaClient` converts an ordinary
    exception raised inside its own `_trading` call into a returned
    INCONCLUSIVE result before this function sees it; such a result is
    classified like any other. Interrupts are never converted by it.

    A clean journal (no obligations) returns an empty report with no client
    contact at all.

    Args:
        replay: the `ReplayResult` a verified resume produced. Read only;
            never modified. Every field read is validated here, by exact
            type and by each PREPARED record's own identity check.
        client: an object exposing `is_paper`, `account_identity()` and
            `lookup_order_evidence_by_client_order_id(client_order_id)`.
            No other member is touched.

    Returns:
        SubmissionObservationReport: every observation, every one blocking.

    Raises:
        SubmissionObservationAborted: invalid input, invalid obligation,
            provenance mismatch (all before any lookup), identity mismatch,
            or a broker-id ownership conflict.
    """
    _validate_replay_shape(replay)
    obligations = _validate_batch(replay)
    if not obligations:
        return SubmissionObservationReport(())
    _verify_provenance(replay, client)

    # Every broker id the journal holds, by owning intent.
    owners = {intent.broker_order_id: cid
              for cid, intent in replay.intents.items()
              if getattr(intent, "broker_order_id", None) is not None}
    observed_owner = {}
    observations = []
    lookups = 0
    lookup = client.lookup_order_evidence_by_client_order_id
    for cid, intent in obligations:
        try:
            result = lookup(cid)
        except OrderLookupIdentityError:
            raise SubmissionObservationAborted(
                AbortReason.IDENTITY_MISMATCH, client_order_id=cid,
                lookups_completed=lookups) from None
        lookups += 1
        try:
            observation, found_id = classify_observation(
                client_order_id=cid, starting_state=intent.state,
                prepared=intent.prepared, result=result)
        except SubmissionObservationAborted as exc:
            raise SubmissionObservationAborted(
                exc.reason, client_order_id=cid,
                lookups_completed=lookups) from None
        if found_id is not None:
            known = intent.broker_order_id
            conflict = (
                (known is not None and known != found_id)
                or owners.get(found_id, cid) != cid
                or observed_owner.get(found_id, cid) != cid)
            if conflict:
                raise SubmissionObservationAborted(
                    AbortReason.BROKER_ID_CONFLICT, client_order_id=cid,
                    lookups_completed=lookups)
            observed_owner[found_id] = cid
        observations.append(observation)
    return SubmissionObservationReport(tuple(observations))
