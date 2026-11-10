"""
core/submission_determination.py -- F17 S1 Stage 1: ONE BOUNDED, CHECK-ONLY
determination pass over a journal's outstanding submission obligations.

For each obligation it makes at most one exact `client_order_id` EVIDENCE
read (`AlpacaClient.lookup_order_evidence_by_client_order_id`), decides
whether that read meets every S1 condition -- a consistent, simple,
unreplaced, leg-less order in a dead-terminal status with a REPORTED
cumulative fill of exactly zero -- and, when it does, appends one durable
`submission_determination` through the writer's one atomic API.

WHAT THIS IS NOT, and every line below depends on the distinction:

  * NOT RESOLUTION, NOT RELEASE. A determination is non-discharging and
    check-only. Every obligation remains BLOCKING on every path: no state,
    debt tuple, gate, HALT, authority, permit or lease changes, and nothing
    here re-arms anything. No release record, state or path exists.
  * NOT OWNERSHIP. The broker UUID is recorded only as a CHECK-ONLY
    candidate. No ownership index changes.
  * NOT A MUTATION PATH. The client is used through exactly three members
    -- `is_paper`, `account_identity()` and
    `lookup_order_evidence_by_client_order_id`. Nothing is submitted,
    cancelled, replaced, liquidated or resent.
  * NOT WIRED. Its one production caller is the explicitly invoked PAPER
    command `core.submission_determination_command`. Census tests pin that.
  * NOT THE OBSERVER. It imports neither the observer nor the recorder
    (contract D-IMP); the exact field-consistency rules are restated here
    and a drift test pins them equal to the observer's.

SAME SESSION (D10-S1). The caller owns the exclusive journal session; every
read in a pass precedes every append, inside that one session. That bounds
the read-to-append window to one pass. It does NOT make a broker read atomic
with the journal append, and nothing here claims it does.

A DETERMINATION IS NOT PROOF of finality, corrected fills, identity reuse
over time, or position reconciliation. Stage 1 only records what one read
reported.
"""
from __future__ import annotations

import datetime as _datetime
import math
import uuid
import weakref
from enum import Enum
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from core.alpaca_client import (
    OrderEvidenceResult,
    OrderLookupIdentityError,
    OrderLookupOutcome,
)
from core.mutation_journal import (
    JournalPoisonedError,
    MutationJournalError,
    MutationJournalWriter,
    WriterState,
    account_fingerprint,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    RECONCILIATION_STATES,
    S1_DEAD_STATUSES,
    S1_DETERMINATION_POLICY_ID,
    S1_INSUFFICIENT_REASONS,
    S1_ORDER_CLASSES,
    SEQ_UNASSIGNED,
    DeterminationSuitability,
    JournalMode,
    JournalOrderType,
    JournalRecordError,
    JournalState,
    SubmissionDeterminationReason,
    SubmissionDeterminationRecord,
    SubmissionOrderStatus,
    apply_submission_determination,
    determination_suitability,
    liquidation_created_order_ids,
    liquidation_sweep_present,
    referencing_cancel_ids,
    serialize_submission_determination,
    submission_determination_error,
    verify_prepared_identity,
)
from core.mutation_journal_session import JournalOrigin, JournalSession

# ONE INTERPRETER, ONE CANONICAL MODULE OBJECT -- the recorder's rule, for
# the same reason: an alias or reload would create a second, independent
# pass guard.
if __name__ != "core.submission_determination":
    raise ImportError(
        "the submission determination pass must be imported as "
        "core.submission_determination; alias or path loading is "
        "unsupported because it would create a second, independent guard.")
if "_GUARD_SLOT" in globals():
    raise ImportError(
        "reloading core.submission_determination is unsupported: it would "
        "replace the pass guard while a pass may hold it.")

__all__ = [
    "DeterminationPassStatus",
    "DeterminationOutcome",
    "DeterminationRefusal",
    "DeterminationAbortReason",
    "DeterminationPassReason",
    "SubmissionDeterminationRefused",
    "SubmissionDeterminationAborted",
    "SubmissionDeterminationAppendUncertain",
    "DeterminationIntentResult",
    "SubmissionDeterminationPassResult",
    "record_submission_determinations",
]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class DeterminationPassStatus(Enum):
    """How a returned pass ended. No member means anything was resolved."""

    NO_OBLIGATIONS = "no_obligations"
    #: Every obligation was evaluated; eligible ones were recorded.
    EVALUATED = "evaluated"
    #: The pass decided not to record before any append. Nothing written.
    NOT_RECORDED = "not_recorded"
    #: A pre-write refusal stopped the append phase after a definite prefix.
    STOPPED = "stopped"


class DeterminationOutcome(Enum):
    """One intent's outcome. RECORDED is evidence, never clearance."""

    RECORDED = "recorded"
    REFUSED = "refused"
    INSUFFICIENT = "insufficient"
    NOT_ATTEMPTED = "not_attempted"


class DeterminationRefusal(Enum):
    """Why a pass was refused before any lookup. Fixed vocabulary."""

    DETERMINER_BUSY = "determiner_busy"
    DETERMINER_GUARD_ORPHANED = "determiner_guard_orphaned"
    INVALID_SESSION = "invalid_session"
    WRITER_NOT_READY = "writer_not_ready"
    INVALID_CLIENT = "invalid_client"
    CLOCK_INVALID = "clock_invalid"
    CLOCK_REGRESSION = "clock_regression"


class DeterminationAbortReason(Enum):
    """Why a pass ended with no result. Fixed vocabulary."""

    IDENTITY_MISMATCH = "identity_mismatch"
    BROKER_ID_CONFLICT = "broker_id_conflict"
    INVALID_INPUT = "invalid_input"
    PROVENANCE_MISMATCH = "provenance_mismatch"


class DeterminationPassReason(Enum):
    """Why a returned pass did not complete (NOT_RECORDED or STOPPED)."""

    WRITER_NOT_READY = "writer_not_ready"
    MALFORMED_LOOKUP_RESULT = "malformed_lookup_result"
    CLOCK_INVALID = "clock_invalid"
    CLOCK_REGRESSION = "clock_regression"
    APPEND_REFUSED = "append_refused"
    #: R-W1. An earlier append is unresolved (ARMED or POISONED); the
    #: next record did not start. Only a fresh verified replay decides.
    PRIOR_APPEND_UNCERTAIN = "prior_append_uncertain"


class SubmissionDeterminationRefused(RuntimeError):
    """Refused before any broker lookup. Nothing was read or written."""

    def __init__(self, reason: DeterminationRefusal) -> None:
        super().__init__(
            "submission determination refused (%s); no lookup was made, "
            "nothing was written, and every obligation remains blocking."
            % reason.value)
        self.reason = reason


class SubmissionDeterminationAborted(RuntimeError):
    """The pass aborted with no result. Nothing was written."""

    def __init__(self, reason: DeterminationAbortReason, *,
                 client_order_id: Optional[str] = None,
                 lookups: int = 0) -> None:
        super().__init__(
            "submission determination aborted (%s); nothing was written and "
            "every obligation remains blocking." % reason.value)
        self.reason = reason
        self.client_order_id = client_order_id
        self.lookups = lookups


class SubmissionDeterminationAppendUncertain(RuntimeError):
    """
    An ordinary exception ended the append phase and ONE append's outcome
    is uncertain (absent, torn or durable). `recorded`, the uncertain id and
    `not_attempted` partition the appends. Only a fresh verified replay
    decides; the caller must close the session first.
    """

    def __init__(self, *, recorded: Tuple[str, ...],
                 uncertain_client_order_id: str,
                 not_attempted: Tuple[str, ...], lookups: int,
                 obligations_remaining_blocking: Tuple[str, ...],
                 cause: BaseException) -> None:
        super().__init__(
            "submission determination append outcome is uncertain after %d "
            "definite record(s); close the session and use a fresh verified "
            "replay. Every obligation remains blocking." % len(recorded))
        self.recorded = recorded
        self.uncertain_client_order_id = uncertain_client_order_id
        self.not_attempted = not_attempted
        self.lookups = lookups
        self.obligations_remaining_blocking = obligations_remaining_blocking
        self.cause = cause


class DeterminationIntentResult(NamedTuple):
    """One intent's structured result. There is NO clearance/authority
    field; `remains_blocking` is always True."""

    client_order_id: str
    outcome: DeterminationOutcome
    reason: Optional[SubmissionDeterminationReason]
    suitability: DeterminationSuitability
    stale_reasons: Tuple[str, ...]
    cancel_reference_count: int
    cancel_reference_unexplained: bool
    liquidation_sweep_present: bool
    remains_blocking: bool = True


class SubmissionDeterminationPassResult(NamedTuple):
    """A returned pass. Every obligation remains blocking."""

    status: DeterminationPassStatus
    lookups: int
    intents: Tuple[DeterminationIntentResult, ...]
    obligations_remaining_blocking: Tuple[str, ...]
    pass_reason: Optional[DeterminationPassReason] = None


# ---------------------------------------------------------------------------
# The pass guard (the recorder's pattern)
# ---------------------------------------------------------------------------

_GUARD_KEY = "determination-pass"
_GUARD_SLOT: Dict[str, Any] = {}


class _PassToken:
    """A dedicated guard token. Never handed to any foreign callable."""

    __slots__ = ("__weakref__",)


def _no_owner() -> None:
    return None


def _claim_guard(token: _PassToken) -> None:
    owner = _GUARD_SLOT.setdefault(_GUARD_KEY, weakref.ref(token))
    if owner() is token:
        return
    orphaned = owner() is None and _GUARD_SLOT.get(_GUARD_KEY) is owner
    raise SubmissionDeterminationRefused(
        DeterminationRefusal.DETERMINER_GUARD_ORPHANED if orphaned
        else DeterminationRefusal.DETERMINER_BUSY)


def _release_guard(token: _PassToken) -> None:
    if _GUARD_SLOT.get(_GUARD_KEY, _no_owner)() is token:
        del _GUARD_SLOT[_GUARD_KEY]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

_NUMERIC_ORDER_KEYS = ("qty", "filled_qty", "filled_avg_price",
                       "limit_price", "stop_price")
_DIGEST_CHARS = frozenset("0123456789abcdef")
_MAX_OBSERVED_AT_TEXT = 32
_DEAD_STATUS_VALUES = frozenset(s.value for s in S1_DEAD_STATUSES)


def _utc_now() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


def _alpaca_client_type() -> type:
    """The genuine broker client type, resolved at call time."""
    from core.alpaca_client import AlpacaClient
    return AlpacaClient


def _clock_value(value: Any) -> Optional[_datetime.datetime]:
    if type(value) is not _datetime.datetime or value.tzinfo is None \
            or value.utcoffset() != _datetime.timedelta(0):
        return None
    text = value.isoformat()
    if len(text) > _MAX_OBSERVED_AT_TEXT or not text.isascii():
        return None
    return value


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
    RESTATED, NOT IMPORTED (D-IMP): the observer's exact field-consistency
    rules. A drift test pins this equal to
    `submission_recovery_observer._mismatched_fields`.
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

    qty = _finite_number(order.get("qty"))
    if prepared.qty is None or qty is None or qty != prepared.qty:
        bad.append("qty")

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


def _evidence_shape_ok(result: Any, client_order_id: str) -> bool:
    """
    True iff *result* has exactly a shape the genuine
    `lookup_order_evidence_by_client_order_id` can return. Exact types.
    """
    if type(result) is not OrderEvidenceResult:
        return False
    if type(result.outcome) is not OrderLookupOutcome:
        return False
    if type(result.client_order_id) is not str \
            or result.client_order_id != client_order_id:
        return False
    lineage = (result.filled_qty_present, result.order_class,
               result.replaces, result.replaced_by, result.legs_present)
    if result.outcome is OrderLookupOutcome.FOUND:
        if result.http_status is not None or result.broker_code is not None \
                or result.exception_type is not None \
                or type(result.order) is not dict:
            return False
        for key in _NUMERIC_ORDER_KEYS:
            value = result.order.get(key)
            if value is not None and type(value) is not float:
                return False
        if type(result.filled_qty_present) is not bool \
                or type(result.legs_present) is not bool:
            return False
        for value in (result.order_class, result.replaces,
                      result.replaced_by):
            if value is not None and type(value) is not str:
                return False
        return True
    if result.order is not None or any(v is not None for v in lineage):
        return False
    for value in (result.http_status, result.broker_code):
        if value is not None and type(value) is not int:
            return False
    if result.exception_type is not None \
            and type(result.exception_type) is not str:
        return False
    return True


_NON_FOUND_REASONS = {
    OrderLookupOutcome.ABSENT: SubmissionDeterminationReason.LOOKUP_ABSENT,
    OrderLookupOutcome.PERMANENT_FAILURE:
        SubmissionDeterminationReason.LOOKUP_PERMANENT_FAILURE,
}


def _classify(client_order_id: str, prepared, result: OrderEvidenceResult
              ) -> Tuple[Optional[SubmissionDeterminationReason],
                         Optional[str], Optional[str]]:
    """
    E1 and E5-E8 for ONE shape-checked evidence read. PURE.

    Returns (reason, candidate_uuid, status_value): reason is None iff every
    condition holds. Raises `SubmissionDeterminationAborted` on an identity
    mismatch -- a broken contract, never data.
    """
    R = SubmissionDeterminationReason
    if result.outcome is not OrderLookupOutcome.FOUND:
        return _NON_FOUND_REASONS.get(result.outcome,
                                      R.LOOKUP_INCONCLUSIVE), None, None
    order = result.order
    echoed = order.get("client_order_id")
    if echoed != client_order_id:
        if type(echoed) is str and echoed:
            raise SubmissionDeterminationAborted(
                DeterminationAbortReason.IDENTITY_MISMATCH,
                client_order_id=client_order_id)
        return R.IDENTITY_UNATTRIBUTED, None, None
    candidate = _canonical_uuid(order.get("id"))
    if candidate is None:
        return R.FIELD_MISMATCH, None, None
    if prepared.qty is None:
        return R.NOTIONAL_INTENT, candidate, None
    if _mismatched_fields(prepared, order):
        return R.FIELD_MISMATCH, candidate, None
    status_raw = order.get("status")
    status = status_raw.lower() if type(status_raw) is str else None
    if status not in _DEAD_STATUS_VALUES:
        return R.STATUS_NOT_DEAD, candidate, None
    if result.filled_qty_present is not True:
        return R.FILL_NOT_REPORTED, candidate, status
    filled = order.get("filled_qty")
    if type(filled) is not float or filled != 0.0 \
            or math.copysign(1.0, filled) < 0.0:
        return R.FILL_NOT_ZERO, candidate, status
    avg = order.get("filled_avg_price")
    if avg is not None and (type(avg) is not float or avg != 0.0):
        return R.FILL_NOT_ZERO, candidate, status
    if result.order_class not in S1_ORDER_CLASSES:
        return R.ORDER_CLASS_NOT_SIMPLE, candidate, status
    if result.replaces is not None or result.replaced_by is not None:
        return R.REPLACEMENT_PRESENT, candidate, status
    if result.legs_present is not False:
        return R.LEGS_PRESENT, candidate, status
    return None, candidate, status


# ---------------------------------------------------------------------------
# Entry checks
# ---------------------------------------------------------------------------

def _require_entry(session: Any, client: Any) -> Tuple[Any, Any]:
    """P0: session, writer and client, before any lookup."""
    if type(session) is not JournalSession:
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.INVALID_SESSION)
    try:
        session.validate()
    except MutationJournalError:
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.INVALID_SESSION) from None
    replay = session.replay
    if session.origin is not JournalOrigin.RESUMED or replay is None:
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.INVALID_SESSION)
    writer = session.writer
    if type(writer) is not MutationJournalWriter \
            or writer.state is not WriterState.READY:
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.WRITER_NOT_READY)
    if type(client) is not _alpaca_client_type() \
            or "lookup_order_evidence_by_client_order_id" in vars(client) \
            or "account_identity" in vars(client):
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.INVALID_CLIENT)
    return writer, replay


def _validate_batch(replay: Any) -> Tuple[str, ...]:
    """
    P1: the obligations must be EXACTLY the replay's intents in
    RECONCILIATION_STATES, each well-formed and digest-bound; and no broker
    id may be held by two intents (legacy duplicates abort the pass).
    """
    A = DeterminationAbortReason
    ids = replay.reconciliation
    if type(ids) is not tuple or not all(type(c) is str for c in ids) \
            or len(set(ids)) != len(ids):
        raise SubmissionDeterminationAborted(A.INVALID_INPUT)
    expected = set()
    holders: Dict[str, set] = {}
    for key, intent in replay.intents.items():
        state = getattr(intent, "state", None)
        if type(key) is not str \
                or getattr(intent, "client_order_id", None) != key \
                or type(state) is not JournalState:
            raise SubmissionDeterminationAborted(A.INVALID_INPUT)
        try:
            verified = verify_prepared_identity(
                getattr(intent, "prepared", None))
        except JournalRecordError:
            verified = None
        if verified != key:
            raise SubmissionDeterminationAborted(
                A.INVALID_INPUT, client_order_id=key)
        if state in RECONCILIATION_STATES:
            expected.add(key)
        known = getattr(intent, "broker_order_id", None)
        if known is not None:
            holders.setdefault(known, set()).add(key)
    if expected != set(ids):
        raise SubmissionDeterminationAborted(A.INVALID_INPUT)
    for cid in ids:
        digest = replay.prepared_digests.get(cid)
        if type(digest) is not str or len(digest) != 64 \
                or not set(digest) <= _DIGEST_CHARS:
            raise SubmissionDeterminationAborted(
                A.INVALID_INPUT, client_order_id=cid)
    for owners in holders.values():
        if len(owners) > 1:
            raise SubmissionDeterminationAborted(
                A.BROKER_ID_CONFLICT, client_order_id=sorted(owners)[0])
    return tuple(sorted(ids))


def _verify_provenance(writer: Any, replay: Any, client: Any) -> None:
    """P2: the client's own mode and account bind to this journal."""
    if writer.mode is not JournalMode.PAPER \
            or replay.mode is not JournalMode.PAPER \
            or client.is_paper is not True:
        raise SubmissionDeterminationAborted(
            DeterminationAbortReason.PROVENANCE_MISMATCH)
    account_id = client.account_identity()
    if type(account_id) is not str or not account_id.strip() \
            or account_fingerprint(JournalMode.PAPER, account_id) \
            != writer.fingerprint \
            or replay.account_fingerprint != writer.fingerprint:
        raise SubmissionDeterminationAborted(
            DeterminationAbortReason.PROVENANCE_MISMATCH)


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

class _Context(NamedTuple):
    """The journal facts every per-intent decision reads. Snapshot."""

    holders: Dict[str, set]
    cancel_targets: Dict[str, str]
    liquidation_created: frozenset
    liquidation_sweep: bool


def _context(replay: Any) -> _Context:
    holders: Dict[str, set] = {}
    for cid, intent in replay.intents.items():
        if intent.broker_order_id is not None:
            holders.setdefault(intent.broker_order_id, set()).add(cid)
    return _Context(
        holders=holders,
        cancel_targets={cancel_id: entry.target_broker_order_id
                        for cancel_id, entry in replay.cancel_states.items()},
        liquidation_created=liquidation_created_order_ids(
            replay.liquidation_outcome,
            replay.liquidation_recovery_observations),
        liquidation_sweep=liquidation_sweep_present(
            replay.liquidation_attempt))


def _intent_result(cid: str, outcome: DeterminationOutcome,
                   reason: Optional[SubmissionDeterminationReason],
                   candidate: Optional[str], replay: Any, writer: Any,
                   ctx: _Context) -> DeterminationIntentResult:
    intent = replay.intents[cid]
    determinations = writer.submission_determinations
    latest = [d for d in determinations.latest if d.client_order_id == cid]
    if latest:
        suitability, stale = determination_suitability(
            latest[0], current_state=intent.state,
            transition_broker_order_id=intent.broker_order_id,
            transition_holders=ctx.holders,
            observations=writer.submission_observations,
            determinations=determinations,
            cancel_targets=ctx.cancel_targets,
            liquidation_created=ctx.liquidation_created,
            liquidation_sweep=ctx.liquidation_sweep)
    else:
        suitability, stale = DeterminationSuitability.NONE, ()
    refs = (referencing_cancel_ids(ctx.cancel_targets, candidate)
            if candidate is not None else ())
    return DeterminationIntentResult(
        client_order_id=cid, outcome=outcome, reason=reason,
        suitability=suitability, stale_reasons=stale,
        cancel_reference_count=len(refs),
        cancel_reference_unexplained=bool(refs)
        and not ctx.holders.get(candidate),
        liquidation_sweep_present=ctx.liquidation_sweep,
        remains_blocking=True)


def _run_pass(session: Any, client: Any,
              clock: Optional[Callable[[], Any]]
              ) -> SubmissionDeterminationPassResult:
    clock = _utc_now if clock is None else clock
    writer, replay = _require_entry(session, client)
    ids = _validate_batch(replay)
    if not ids:
        return SubmissionDeterminationPassResult(
            status=DeterminationPassStatus.NO_OBLIGATIONS, lookups=0,
            intents=(), obligations_remaining_blocking=())
    _verify_provenance(writer, replay, client)
    ctx = _context(replay)

    def _not_recorded(reason: DeterminationPassReason, lookups: int
                      ) -> SubmissionDeterminationPassResult:
        return SubmissionDeterminationPassResult(
            status=DeterminationPassStatus.NOT_RECORDED, lookups=lookups,
            intents=tuple(_intent_result(
                cid, DeterminationOutcome.NOT_ATTEMPTED, None, None, replay,
                writer, ctx) for cid in ids),
            obligations_remaining_blocking=ids, pass_reason=reason)

    # P2: the entry clock.
    entry = _clock_value(clock())
    if entry is None:
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.CLOCK_INVALID)
    if any(entry < replay.intents[cid].prepared.created_at for cid in ids):
        raise SubmissionDeterminationRefused(
            DeterminationRefusal.CLOCK_REGRESSION)

    # P3: at most one evidence read per obligation, sorted; EVERY read
    # precedes EVERY append (D10-S1). Interrupts and the caller's own clock
    # exceptions (its cooperative deadline) propagate unchanged.
    reads: Dict[str, Tuple[OrderEvidenceResult, _datetime.datetime]] = {}
    previous = entry
    lookups = 0
    for cid in ids:
        if writer.state is not WriterState.READY:
            return _not_recorded(
                DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
                if writer.durability_unresolved
                else DeterminationPassReason.WRITER_NOT_READY, lookups)
        try:
            result = client.lookup_order_evidence_by_client_order_id(cid)
        except OrderLookupIdentityError:
            raise SubmissionDeterminationAborted(
                DeterminationAbortReason.IDENTITY_MISMATCH,
                client_order_id=cid, lookups=lookups + 1) from None
        lookups += 1
        if not _evidence_shape_ok(result, cid):
            return _not_recorded(
                DeterminationPassReason.MALFORMED_LOOKUP_RESULT, lookups)
        at = _clock_value(clock())
        if at is None:
            return _not_recorded(DeterminationPassReason.CLOCK_INVALID,
                                 lookups)
        if at < previous or at < replay.intents[cid].prepared.created_at:
            return _not_recorded(DeterminationPassReason.CLOCK_REGRESSION,
                                 lookups)
        previous = at
        reads[cid] = (result, at)

    # P4: classify, build and preflight, folding this pass's own records so
    # a candidate two intents share is caught exactly as the writer would.
    decided: Dict[str, Tuple[DeterminationOutcome,
                             Optional[SubmissionDeterminationReason],
                             Optional[str]]] = {}
    records = []
    folded = writer.submission_determinations
    observations = writer.submission_observations
    for cid in ids:
        intent = replay.intents[cid]
        result, observed_at = reads[cid]
        try:
            reason, candidate, status = _classify(cid, intent.prepared,
                                                  result)
        except SubmissionDeterminationAborted as exc:
            raise SubmissionDeterminationAborted(
                exc.reason, client_order_id=cid, lookups=lookups) from None
        if reason is not None:
            decided[cid] = (DeterminationOutcome.REFUSED, reason, candidate)
            continue
        refs = referencing_cancel_ids(ctx.cancel_targets, candidate)
        record = SubmissionDeterminationRecord(
            journal_schema=JOURNAL_SCHEMA,
            client_order_id=cid,
            prepared_seq=intent.prepared.seq,
            prepared_digest=replay.prepared_digests[cid],
            determined_state=intent.state,
            account_fingerprint=writer.fingerprint,
            mode=JournalMode.PAPER,
            candidate_broker_order_id=candidate,
            order_status=SubmissionOrderStatus(status),
            filled_quantity=0.0,
            filled_qty_reported=True,
            fields_consistent=True,
            order_class="simple",
            replaces_present=False,
            replaced_by_present=False,
            legs_present=False,
            referencing_cancel_ids=refs,
            cancel_reference_unexplained=bool(refs)
            and not ctx.holders.get(candidate),
            liquidation_sweep_present=ctx.liquidation_sweep,
            policy_id=S1_DETERMINATION_POLICY_ID,
            observed_at=observed_at,
            seq=SEQ_UNASSIGNED,
        )
        refusal = submission_determination_error(
            record=record, journal_fingerprint=writer.fingerprint,
            journal_mode=writer.mode, prepared=intent.prepared,
            prepared_digest=replay.prepared_digests[cid],
            current_state=intent.state,
            transition_broker_order_id=intent.broker_order_id,
            transition_holders=ctx.holders, observations=observations,
            determinations=folded, cancel_targets=ctx.cancel_targets,
            liquidation_created=ctx.liquidation_created,
            liquidation_sweep=ctx.liquidation_sweep)
        if refusal is not None:
            reason = refusal[0]
            decided[cid] = ((DeterminationOutcome.INSUFFICIENT
                             if reason in S1_INSUFFICIENT_REASONS
                             else DeterminationOutcome.REFUSED),
                            reason, candidate)
            continue
        # The record layer's full-domain validation on a placeholder seq.
        # Over-limit or out-of-domain input is refused, never truncated.
        try:
            serialize_submission_determination(
                record._replace(seq=record.prepared_seq + 1))
        except JournalRecordError:
            decided[cid] = (
                DeterminationOutcome.REFUSED,
                SubmissionDeterminationReason.EVIDENCE_UNREPRESENTABLE,
                candidate)
            continue
        folded = apply_submission_determination(folded, record)
        records.append(record)
        decided[cid] = (DeterminationOutcome.NOT_ATTEMPTED, None, candidate)

    # P5: append, in sorted order. Interrupts are never caught.
    recorded: Tuple[str, ...] = ()
    stopped = False
    stop_reason = DeterminationPassReason.APPEND_REFUSED
    for index, record in enumerate(records):
        cid = record.client_order_id
        if writer.state is not WriterState.READY:
            stopped = True
            if writer.durability_unresolved:
                stop_reason = DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
            break
        try:
            writer.append_submission_determination_at_next_seq(record)
        except JournalPoisonedError:
            # R-W1: this record did not start; an earlier append is
            # unresolved.
            stopped = True
            stop_reason = DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
            break
        except MutationJournalError as exc:
            if not writer.durability_unresolved:
                stopped = True
                break
            raise SubmissionDeterminationAppendUncertain(
                recorded=recorded, uncertain_client_order_id=cid,
                not_attempted=tuple(r.client_order_id
                                    for r in records[index + 1:]),
                lookups=lookups, obligations_remaining_blocking=ids,
                cause=exc) from exc
        except Exception as exc:
            raise SubmissionDeterminationAppendUncertain(
                recorded=recorded, uncertain_client_order_id=cid,
                not_attempted=tuple(r.client_order_id
                                    for r in records[index + 1:]),
                lookups=lookups, obligations_remaining_blocking=ids,
                cause=exc) from exc
        recorded += (cid,)
        decided[cid] = (DeterminationOutcome.RECORDED, None,
                        decided[cid][2])

    intents = tuple(_intent_result(cid, decided[cid][0], decided[cid][1],
                                   decided[cid][2], replay, writer, ctx)
                    for cid in ids)
    if not stopped and writer.durability_unresolved:
        # R-W1: never success-shaped over an unresolved append.
        stopped = True
        stop_reason = DeterminationPassReason.PRIOR_APPEND_UNCERTAIN
    if stopped:
        return SubmissionDeterminationPassResult(
            status=DeterminationPassStatus.STOPPED, lookups=lookups,
            intents=intents, obligations_remaining_blocking=ids,
            pass_reason=stop_reason)
    return SubmissionDeterminationPassResult(
        status=DeterminationPassStatus.EVALUATED, lookups=lookups,
        intents=intents, obligations_remaining_blocking=ids)


def record_submission_determinations(
        *, session: Any, client: Any,
        clock: Optional[Callable[[], Any]] = None
        ) -> SubmissionDeterminationPassResult:
    """
    Evaluate every outstanding submission obligation in *session*'s verified
    replay and record each S1-eligible one as a durable, CHECK-ONLY,
    NON-DISCHARGING determination. Every obligation remains blocking.

    Args:
        session: a RESUMED `JournalSession` the caller owns exclusively and
            keeps owning; it is never closed here.
        client: exactly an `AlpacaClient` that resolved PAPER for this
            journal's account.
        clock: returns an aware-UTC `datetime`; read at entry and once after
            each lookup. An exception it raises (a cooperative deadline)
            propagates before any append.

    Raises:
        SubmissionDeterminationRefused: refused before any lookup.
        SubmissionDeterminationAborted: identity mismatch, broker-id
            conflict (including legacy duplicates), invalid input or
            provenance mismatch. Nothing written.
        SubmissionDeterminationAppendUncertain: one append is uncertain.
    """
    token = _PassToken()
    try:
        try:
            _claim_guard(token)
            return _run_pass(session, client, clock)
        finally:
            _release_guard(token)
    finally:
        _release_guard(token)
