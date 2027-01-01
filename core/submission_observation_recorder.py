"""
core/submission_observation_recorder.py -- F17: the observer-to-journal
adapter. ONE BOUNDED PASS that observes every outstanding submission
obligation through the read-only observer and records each faithfully
representable observation as a durable, NON-RESOLVING
`submission_recovery_observation`.

TWO DIFFERENT KINDS OF EFFECT, AND THEY MUST NOT BE CONFUSED.

  * TOWARD THE BROKER IT IS READ-ONLY. The client is used through exactly
    three members -- `is_paper`, `account_identity()` and
    `lookup_order_evidence_by_client_order_id` -- and at most one lookup
    invocation is made per obligation, in sorted `client_order_id` order.
    Nothing is submitted, cancelled, replaced, liquidated or resent.
  * TOWARD THE JOURNAL IT WRITES. Each record is appended through the
    writer's one atomic observation API. Nothing else is appended.

WHAT THIS IS NOT.

  * NOT RESOLUTION. Every observation -- even an exact-identity order
    observed `filled` -- leaves its obligation BLOCKING. No debt, HALT,
    authority, permit or lease changes, and nothing here re-arms anything.
  * NOT AN EXCLUSION OVER THE JOURNAL. The caller BORROWS its
    `JournalSession`; borrowing serialises nothing. Another thread may
    close the session, transition an intent or append other records while
    a pass runs. The writer, under its own lock and against its own state,
    is the sole authority for every append, and the pass reports truthfully
    whatever happened. The recorder never opens, creates, closes or
    poisons a session or writer.
  * NOT WIRED. Nothing in production calls this module; census tests pin
    that. Startup integration, frequency and a wall-clock budget are
    separate, undecided policy.
  * PAPER ONLY.

CANDIDATE IDS ARE CHECK-ONLY. An INCONSISTENT_FIELDS observation records no
attributed broker id. A canonical id its order body carried is recorded as
`candidate_broker_order_id`: the observer, this module's preflight and the
writer all check it for ownership conflicts, but it is never attributed and
never reserved.

EXCEPTIONS. This module catches nothing around the client, the clock or
the observer: an exception that reaches it propagates UNCHANGED, and
nothing is fabricated in its place. WHERE THE CLIENT BOUNDARY LIES matters,
because the genuine
`AlpacaClient.lookup_order_evidence_by_client_order_id` itself converts
some failures before they reach this module:

  * An ordinary `Exception` raised INSIDE its `_trading` call (SDK and
    transport errors, and anything else ordinary) is caught by the client
    and RETURNED as a shaped result -- usually INCONCLUSIVE, carrying only
    the exception's class name and any HTTP status or broker code. That is
    a lookup result, not an exception. If it passes the exact-shape check
    it is classified and recorded like any other (e.g. LOOKUP_INCONCLUSIVE).
  * So a nested recorder call made from inside `_trading` is refused
    RECORDER_BUSY with no lookup or append of its own, the client converts
    that refusal into INCONCLUSIVE with `exception_type` naming
    `SubmissionObservationRecordingRefused`, and the outer pass may record
    it as LOOKUP_INCONCLUSIVE: truthful, non-resolving evidence that the
    lookup established nothing.
  * What ESCAPES the lookup propagates unchanged: anything from the
    client's `_rate_limit` (called before that conversion, so a nested
    refusal raised there propagates with zero writes), conversion failures
    in `_order_to_dict` after it, and every interrupt (`KeyboardInterrupt`
    and `SystemExit` are not `Exception`s, so the client never converts
    them). An `OrderLookupIdentityError` also escapes, and the observer turns
    it into `SubmissionObservationAborted(IDENTITY_MISMATCH)`.

Clock errors and observer aborts propagate unchanged. During the append
phase an ordinary exception after which the outcome of one
append is uncertain is raised as `SubmissionObservationAppendUncertain`,
carrying the definite prefix, the one uncertain id and the ids not
attempted. A pre-write refusal (a `MutationJournalError` with the writer
not POISONED afterwards) wrote nothing and ends the pass as STOPPED.
`KeyboardInterrupt`, `SystemExit` and other non-`Exception` interrupts are
never wrapped and carry no in-memory progress. In every uncertain case
the caller must close the session and use a FRESH VERIFIED REPLAY, which
alone decides what is durable.

THE RECORDER GUARD, AND ITS SCOPE. One recorder pass at a time is admitted
per CPython interpreter and per canonical module object
`core.submission_observation_recorder`. The guard is not a lock: a claim is
one atomic `dict.setdefault` made inside two armed `finally` clauses, it
never blocks, and a concurrent or recursive call is refused immediately.
It excludes ONLY other recorder passes. It implies no cross-process or
cross-interpreter exclusion; the writer's flock alone owns the journal
across processes. Loading this file under any other module name, and
`importlib.reload`, are refused at import. Removing the module from
`sys.modules` and importing it again, subinterpreters, free-threaded
builds and non-CPython runtimes are UNSUPPORTED: they could create a
second, independent guard.

INTERRUPTION LIMITS OF THE GUARD, STATED EXACTLY. One asynchronous
interrupt anywhere -- in the claim, the pass or either release attempt --
leaves the guard free before the interrupt leaves this module, and the
interrupt propagates. Only REPEATED interruption inside cleanup (one
interrupt aborting the first release attempt, a second aborting the
second) can strand it. A stranded guard is FAIL-CLOSED for the life of the
process: claims are refused with
  * RECORDER_BUSY while the terminated pass is still referenced (a kept
    exception, traceback or frame), and
  * RECORDER_GUARD_ORPHANED once nothing references it.
RECORDER_BUSY therefore means only that a live pass token held the guard
when the claim was made; it does NOT prove a pass is executing. There is
deliberately no reset, clear or force-release, no finalizer cleanup and no
automatic recovery of any kind. Whether to restart a process is an
operator decision outside this module. Arbitrary termination (`os._exit`,
a fatal signal, a killed process) is outside any cleanup guarantee.
"""
from __future__ import annotations

import datetime as _datetime
import logging
import weakref
from enum import Enum
from typing import Any, Callable, Dict, NamedTuple, Optional, Tuple

from core.alpaca_client import (
    ORDER_NOT_FOUND_BROKER_CODE,
    OrderEvidenceResult,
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
    SEQ_UNASSIGNED,
    JournalMode,
    JournalRecordError,
    OwnershipSource,
    SubmissionLookupEvidence,
    SubmissionObservationKind,
    SubmissionObservationState,
    SubmissionOrderStatus,
    SubmissionRecoveryObservationRecord,
    apply_submission_observation,
    broker_ownership_error,
    serialize_submission_observation,
    submission_observation_error,
)
from core.mutation_journal_session import JournalOrigin, JournalSession
from core.submission_recovery_observer import observe_submission_debt

# ONE INTERPRETER, ONE CANONICAL MODULE OBJECT. Both checks run before any
# definition, so a refused load or reload creates no second guard and
# rebinds nothing the live guard depends on.
if __name__ != "core.submission_observation_recorder":
    raise ImportError(
        "the submission observation recorder must be imported as "
        "core.submission_observation_recorder; alias or path loading is "
        "unsupported because it would create a second, independent guard.")
if "_GUARD_SLOT" in globals():
    raise ImportError(
        "reloading core.submission_observation_recorder is unsupported: it "
        "would replace the recorder guard while a pass may hold it.")

logger = logging.getLogger(__name__)

__all__ = [
    "RecordingRefusal",
    "RecordingStatus",
    "UnrecordedReason",
    "SubmissionObservationRecordingRefused",
    "SubmissionObservationRecorderDefect",
    "SubmissionObservationAppendUncertain",
    "SubmissionObservationRecording",
    "record_submission_observations",
]


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

class RecordingRefusal(Enum):
    """Why a pass was refused before any lookup. Fixed vocabulary."""

    #: A live pass token held the guard at claim time: another thread's
    #: pass, a recursive call, or a terminated pass still referenced after
    #: repeated interruption of its cleanup. NOT proof of an executing pass.
    RECORDER_BUSY = "recorder_busy"
    #: The guard still holds the record of a pass that no longer exists
    #: (its cleanup was interrupted repeatedly). Fail-closed for the life
    #: of the process; nothing here clears it.
    RECORDER_GUARD_ORPHANED = "recorder_guard_orphaned"
    INVALID_SESSION = "invalid_session"
    WRITER_NOT_READY = "writer_not_ready"
    PROVENANCE_MISMATCH = "provenance_mismatch"
    INVALID_BINDING = "invalid_binding"
    CLOCK_INVALID = "clock_invalid"
    CLOCK_REGRESSION = "clock_regression"


class RecordingStatus(Enum):
    """How a pass ended. No member means anything was resolved."""

    NO_OBLIGATIONS = "no_obligations"
    #: Every observation is durable. Durable EVIDENCE, never resolution.
    RECORDED = "recorded"
    #: The pass decided not to record before any append. Nothing written.
    NOT_RECORDED = "not_recorded"
    #: A pre-write refusal stopped the append phase after a definite prefix.
    STOPPED = "stopped"


class UnrecordedReason(Enum):
    """Why a returned pass did not record everything. Fixed vocabulary."""

    WRITER_NOT_READY = "writer_not_ready"
    MALFORMED_LOOKUP_RESULT = "malformed_lookup_result"
    CLOCK_INVALID = "clock_invalid"
    CLOCK_REGRESSION = "clock_regression"
    EVIDENCE_UNREPRESENTABLE = "evidence_unrepresentable"
    STALE_STATE = "stale_state"
    OWNERSHIP_CONFLICT = "ownership_conflict"
    APPEND_REFUSED = "append_refused"
    #: R-W1. The writer holds an earlier append whose durability is
    #: unresolved (ARMED or POISONED). The id named, if any, did NOT
    #: start. Only a fresh verified replay decides the earlier append.
    PRIOR_APPEND_UNCERTAIN = "prior_append_uncertain"


class SubmissionObservationRecordingRefused(RuntimeError):
    """
    The pass was refused before any broker lookup. Nothing was read or
    written. The message is a fixed sentence per reason and names no
    account, fingerprint or broker payload.
    """

    def __init__(self, reason: RecordingRefusal) -> None:
        super().__init__(
            "submission observation recording refused (%s); no lookup was "
            "made, nothing was written, and every obligation remains "
            "blocking." % reason.value)
        self.reason = reason


class SubmissionObservationRecorderDefect(RuntimeError):
    """
    The recorder's own lookup bound was violated: a second lookup of one
    obligation, or a lookup of an id outside the obligation set. A defect,
    never data. Nothing was written.
    """

    def __init__(self, lookups: int) -> None:
        super().__init__(
            "submission observation recorder defect: the one-lookup-per-"
            "obligation bound was violated; nothing was written.")
        self.lookups = lookups


class SubmissionObservationAppendUncertain(RuntimeError):
    """
    An ordinary exception ended the append phase, and ONE append's outcome
    is uncertain: its record may be absent, torn or durable.

    `recorded` (appends that returned normally), `uncertain_client_order_id`
    and `not_attempted` partition the obligation ids. Only a fresh verified
    replay decides the uncertain record; the caller must close the session
    first. The original exception is `cause` and `__cause__`.
    """

    def __init__(self, *, recorded: Tuple[str, ...],
                 uncertain_client_order_id: str,
                 not_attempted: Tuple[str, ...], lookups: int,
                 obligations_remaining_blocking: Tuple[str, ...],
                 cause: BaseException) -> None:
        super().__init__(
            "submission observation append outcome is uncertain after %d "
            "definite record(s); close the session and use a fresh verified "
            "replay. Every obligation remains blocking." % len(recorded))
        self.recorded = recorded
        self.uncertain_client_order_id = uncertain_client_order_id
        self.not_attempted = not_attempted
        self.lookups = lookups
        self.obligations_remaining_blocking = obligations_remaining_blocking
        self.cause = cause


class SubmissionObservationRecording(NamedTuple):
    """
    A returned pass. Never contains an uncertain record: `recorded`, the
    unrecorded id (if any) and `not_attempted` partition the obligations,
    and every obligation remains blocking.
    """

    status: RecordingStatus
    lookups: int
    recorded: Tuple[str, ...]
    unrecorded_reason: Optional[UnrecordedReason]
    unrecorded_client_order_id: Optional[str]
    not_attempted: Tuple[str, ...]
    obligations_remaining_blocking: Tuple[str, ...]


# ---------------------------------------------------------------------------
# The recorder guard
# ---------------------------------------------------------------------------

_GUARD_KEY = "recorder-pass"
#: At most one entry: `_GUARD_KEY` -> a CALLBACK-FREE weakref to the owning
#: pass's token. Mutated only by `setdefault` in `_claim_guard` and `del` in
#: `_release_guard`.
_GUARD_SLOT: Dict[str, Any] = {}


class _PassToken:
    """A dedicated guard token. Never handed to any foreign callable."""

    __slots__ = ("__weakref__",)


def _no_owner() -> None:
    return None


def _claim_guard(token: _PassToken) -> None:
    # ONE atomic test-and-set under the GIL. Ownership is recorded by the
    # same call that decides it.
    owner = _GUARD_SLOT.setdefault(_GUARD_KEY, weakref.ref(token))
    if owner() is token:
        return
    # Orphaned only if the dead record is STILL the one in the slot. A record
    # whose pass released it and then ended was merely busy at claim time.
    orphaned = owner() is None and _GUARD_SLOT.get(_GUARD_KEY) is owner
    raise SubmissionObservationRecordingRefused(
        RecordingRefusal.RECORDER_GUARD_ORPHANED if orphaned
        else RecordingRefusal.RECORDER_BUSY)


def _release_guard(token: _PassToken) -> None:
    # Identity-checked and idempotent: a refused, recursive or never-claimed
    # call releases nothing, and a second attempt after a release is a no-op.
    if _GUARD_SLOT.get(_GUARD_KEY, _no_owner)() is token:
        del _GUARD_SLOT[_GUARD_KEY]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

#: FOUND order keys `AlpacaClient._order_to_dict` converts to float or None.
_NUMERIC_ORDER_KEYS = ("qty", "filled_qty", "filled_avg_price",
                       "limit_price", "stop_price")
_PERMANENT_FAILURE_HTTP = frozenset({400, 401, 403, 422})
_DIGEST_CHARS = frozenset("0123456789abcdef")
_MAX_OBSERVED_AT_TEXT = 32


def _utc_now() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


def _alpaca_client_type() -> type:
    """The genuine broker client type, resolved at call time."""
    from core.alpaca_client import AlpacaClient
    return AlpacaClient


def _clock_value(value: Any) -> Optional[_datetime.datetime]:
    """*value* iff it is an exact, aware-UTC datetime within the record's
    text domain; otherwise None. Never clamped or converted."""
    if type(value) is not _datetime.datetime or value.tzinfo is None \
            or value.utcoffset() != _datetime.timedelta(0):
        return None
    text = value.isoformat()
    if len(text) > _MAX_OBSERVED_AT_TEXT or not text.isascii():
        return None
    return value


def _lookup_shape_ok(result: Any, client_order_id: str) -> bool:
    """
    True iff *result* has exactly a shape the genuine
    `AlpacaClient.lookup_order_evidence_by_client_order_id` can return for
    *client_order_id*. Exact types throughout: a subclass, a dict subclass,
    an unconverted numeric field or a FOUND without a real boolean
    `filled_qty_present` is not that shape. The lineage fields are checked
    for shape only; nothing here records or interprets them.
    """
    if type(result) is not OrderEvidenceResult:
        return False
    outcome = result.outcome
    if type(outcome) is not OrderLookupOutcome:
        return False
    if type(result.client_order_id) is not str \
            or result.client_order_id != client_order_id:
        return False
    order, http_status = result.order, result.http_status
    broker_code, exception_type = result.broker_code, result.exception_type
    if outcome is OrderLookupOutcome.FOUND:
        if http_status is not None or broker_code is not None \
                or exception_type is not None or type(order) is not dict:
            return False
        for key in _NUMERIC_ORDER_KEYS:
            value = order.get(key)
            if value is not None and type(value) is not float:
                return False
        if type(result.filled_qty_present) is not bool \
                or type(result.legs_present) is not bool:
            return False
        return all(value is None or type(value) is str for value in (
            result.order_class, result.replaces, result.replaced_by))
    if order is not None or any(value is not None for value in (
            result.filled_qty_present, result.order_class, result.replaces,
            result.replaced_by, result.legs_present)):
        return False
    if exception_type is not None and type(exception_type) is not str:
        return False
    if http_status is not None and type(http_status) is not int:
        return False
    if broker_code is not None and type(broker_code) is not int:
        return False
    not_found = (http_status == 404
                 and broker_code == ORDER_NOT_FOUND_BROKER_CODE)
    if outcome is OrderLookupOutcome.ABSENT:
        return not_found
    if outcome is OrderLookupOutcome.PERMANENT_FAILURE:
        return http_status in _PERMANENT_FAILURE_HTTP
    return not not_found                         # INCONCLUSIVE


class _PassStop(Exception):
    """The pass decided not to record. Private; identified by its token."""

    def __init__(self, stop_token: object, reason: UnrecordedReason,
                 client_order_id: Optional[str]) -> None:
        super().__init__(reason.value)
        self.token = stop_token
        self.reason = reason
        self.client_order_id = client_order_id


class _LookupProxy:
    """
    The client as the observer sees it, for ONE pass. Before each lookup it
    enforces the one-lookup bound and makes an advisory writer READY check;
    after it, the exact-shape check and one clock reading. The SAME result
    object it checked is handed on. Any foreign exception propagates.
    """

    def __init__(self, *, client: Any, writer: Any, clock: Callable[[], Any],
                 obligations: Dict[str, Any],
                 previous: _datetime.datetime) -> None:
        self._client = client
        self._writer = writer
        self._clock = clock
        self._obligations = obligations
        self._stop_token = object()
        self._previous = previous
        self._requested: set = set()
        self.lookups = 0
        self.observed_at: Dict[str, _datetime.datetime] = {}

    @property
    def is_paper(self) -> Any:
        return self._client.is_paper

    def account_identity(self) -> Any:
        return self._client.account_identity()

    def _stop(self, reason: UnrecordedReason,
              client_order_id: Optional[str]) -> _PassStop:
        return _PassStop(self._stop_token, reason, client_order_id)

    def owns(self, stop: _PassStop) -> bool:
        return stop.token is self._stop_token

    def lookup_order_evidence_by_client_order_id(
            self, client_order_id: str) -> Any:
        intent = self._obligations.get(client_order_id) \
            if type(client_order_id) is str else None
        if intent is None or client_order_id in self._requested:
            raise SubmissionObservationRecorderDefect(self.lookups)
        self._requested.add(client_order_id)
        if self._writer.state is not WriterState.READY:
            raise self._stop(
                UnrecordedReason.PRIOR_APPEND_UNCERTAIN
                if self._writer.durability_unresolved
                else UnrecordedReason.WRITER_NOT_READY, None)
        result = self._client.lookup_order_evidence_by_client_order_id(
            client_order_id)
        self.lookups += 1
        if not _lookup_shape_ok(result, client_order_id):
            raise self._stop(UnrecordedReason.MALFORMED_LOOKUP_RESULT,
                             client_order_id)
        at = _clock_value(self._clock())
        if at is None:
            raise self._stop(UnrecordedReason.CLOCK_INVALID, client_order_id)
        if at < self._previous or at < intent.prepared.created_at:
            raise self._stop(UnrecordedReason.CLOCK_REGRESSION,
                             client_order_id)
        self._previous = at
        self.observed_at[client_order_id] = at
        return result


def _to_record(observation: Any, intent: Any, digest: str, fingerprint: str,
               observed_at: _datetime.datetime
               ) -> Optional[SubmissionRecoveryObservationRecord]:
    """
    The durable record for one observation, or None when the record cannot
    hold it faithfully. PURE. Never strips, trims, clamps, nulls or
    relabels: a value outside the record's domain is refused.
    """
    try:
        kind = SubmissionObservationKind(observation.kind.value)
    except ValueError:
        return None
    broker_order_id = candidate = order_status = filled = None
    mismatched: Tuple[str, ...] = ()
    evidence = SubmissionLookupEvidence(
        observation.http_status, observation.broker_code,
        observation.exception_type)
    if kind is SubmissionObservationKind.UNKNOWN_STATUS:
        if observation.status is not None:
            return None
        broker_order_id = observation.broker_order_id
        order_status = SubmissionOrderStatus.UNRECOGNIZED
        filled = observation.filled_quantity
    elif kind in (SubmissionObservationKind.TERMINAL_FILLED,
                  SubmissionObservationKind.TERMINAL_DEAD,
                  SubmissionObservationKind.WORKING):
        try:
            order_status = SubmissionOrderStatus(observation.status)
        except ValueError:
            return None
        broker_order_id = observation.broker_order_id
        filled = observation.filled_quantity
    elif kind is SubmissionObservationKind.INCONSISTENT_FIELDS:
        candidate = observation.candidate_broker_order_id
        mismatched = tuple(sorted(observation.mismatched_fields))
    record = SubmissionRecoveryObservationRecord(
        journal_schema=JOURNAL_SCHEMA,
        client_order_id=observation.client_order_id,
        prepared_seq=intent.prepared.seq,
        prepared_digest=digest,
        observed_state=observation.starting_state,
        account_fingerprint=fingerprint,
        mode=JournalMode.PAPER,
        kind=kind,
        broker_order_id=broker_order_id,
        candidate_broker_order_id=candidate,
        order_status=order_status,
        filled_quantity=filled,
        mismatched_fields=mismatched,
        evidence=evidence,
        observed_at=observed_at,
        seq=SEQ_UNASSIGNED,
    )
    # The record layer's own full-domain validation, on a copy carrying a
    # placeholder sequence just after its PREPARED. The draft keeps
    # SEQ_UNASSIGNED; the writer assigns the real one.
    try:
        serialize_submission_observation(
            record._replace(seq=record.prepared_seq + 1))
    except JournalRecordError:
        return None
    return record


def _preflight(records: Tuple[SubmissionRecoveryObservationRecord, ...],
               replay: Any, observed: SubmissionObservationState
               ) -> Optional[Tuple[UnrecordedReason, str]]:
    """
    The writer's own pure rules against the session's replay and ONE
    snapshot of the writer's observation state, folded across the batch.
    A filter, not a guarantee: the writer re-checks every append.
    """
    holders: Dict[str, set] = {}
    for cid, intent in replay.intents.items():
        if intent.broker_order_id is not None:
            holders.setdefault(intent.broker_order_id, set()).add(cid)
    for record in records:
        cid = record.client_order_id
        intent = replay.intents[cid]
        if submission_observation_error(
                prepared=intent.prepared,
                prepared_digest=replay.prepared_digests.get(cid),
                current_state=intent.state, record=record) is not None:
            return UnrecordedReason.STALE_STATE, cid
        for claimed in (record.broker_order_id,
                        record.candidate_broker_order_id):
            if broker_ownership_error(
                    intent_id=cid, broker_order_id=claimed,
                    source=OwnershipSource.OBSERVATION,
                    transition_broker_order_id=intent.broker_order_id,
                    transition_holders=holders,
                    observation_owners=observed.owners,
                    observation_reservations=observed.reservations
                    ) is not None:
                return UnrecordedReason.OWNERSHIP_CONFLICT, cid
        observed = apply_submission_observation(observed, record)
    return None


# ---------------------------------------------------------------------------
# The pass
# ---------------------------------------------------------------------------

def _require_entry(session: Any, client: Any) -> Tuple[Any, Any]:
    """P1: session, writer, provenance and bindings, before any lookup."""
    if type(session) is not JournalSession:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.INVALID_SESSION)
    try:
        session.validate()
    except MutationJournalError:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.INVALID_SESSION) from None
    replay = session.replay
    if session.origin is not JournalOrigin.RESUMED or replay is None:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.INVALID_SESSION)
    writer = session.writer
    if type(writer) is not MutationJournalWriter \
            or writer.state is not WriterState.READY:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.WRITER_NOT_READY)

    # PROVENANCE. The trust root is the two objects: an exact AlpacaClient
    # that resolved PAPER, whose own account fingerprints to this journal.
    # Exact type limits capability; it does not prove the data well formed.
    if writer.mode is not JournalMode.PAPER \
            or replay.mode is not JournalMode.PAPER \
            or type(client) is not _alpaca_client_type() \
            or "lookup_order_evidence_by_client_order_id" in vars(client) \
            or "account_identity" in vars(client):
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.PROVENANCE_MISMATCH)
    if client.is_paper is not True:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.PROVENANCE_MISMATCH)
    account_id = client.account_identity()
    if type(account_id) is not str or not account_id.strip() \
            or account_fingerprint(JournalMode.PAPER, account_id) \
            != writer.fingerprint \
            or replay.account_fingerprint != writer.fingerprint:
        raise SubmissionObservationRecordingRefused(
            RecordingRefusal.PROVENANCE_MISMATCH)

    # BINDINGS. Every obligation the replay names must carry an exact
    # PREPARED sequence and a well-formed content digest. A malformed
    # obligation itself is the observer's to refuse, before any lookup.
    ids = replay.reconciliation
    if type(ids) is tuple:
        for cid in ids:
            intent = replay.intents.get(cid) if type(cid) is str else None
            if intent is None:
                continue
            digest = replay.prepared_digests.get(cid)
            if type(getattr(intent.prepared, "seq", None)) is not int \
                    or type(digest) is not str or len(digest) != 64 \
                    or not set(digest) <= _DIGEST_CHARS:
                raise SubmissionObservationRecordingRefused(
                    RecordingRefusal.INVALID_BINDING)
    return writer, replay


def _result(status: RecordingStatus, *, lookups: int, ids: Tuple[str, ...],
            recorded: Tuple[str, ...] = (),
            reason: Optional[UnrecordedReason] = None,
            client_order_id: Optional[str] = None
            ) -> SubmissionObservationRecording:
    done = set(recorded) | {client_order_id}
    if status in (RecordingStatus.NOT_RECORDED, RecordingStatus.STOPPED):
        logger.warning(
            "submission observation pass %s (%s): %d recorded, %d lookups; "
            "every obligation remains blocking.", status.value,
            None if reason is None else reason.value, len(recorded), lookups)
    return SubmissionObservationRecording(
        status=status, lookups=lookups, recorded=recorded,
        unrecorded_reason=reason,
        unrecorded_client_order_id=client_order_id,
        not_attempted=tuple(cid for cid in ids if cid not in done),
        obligations_remaining_blocking=ids)


def _run_pass(session: Any, client: Any, clock: Optional[Callable[[], Any]]
              ) -> SubmissionObservationRecording:
    clock = _utc_now if clock is None else clock
    writer, replay = _require_entry(session, client)
    ids = replay.reconciliation

    # P2: the entry clock, skipped when there is nothing to observe.
    entry = None
    if not (type(ids) is tuple and not ids):
        entry = _clock_value(clock())
        if entry is None:
            raise SubmissionObservationRecordingRefused(
                RecordingRefusal.CLOCK_INVALID)
        for cid in ids if type(ids) is tuple else ():
            intent = replay.intents.get(cid) if type(cid) is str else None
            created = getattr(getattr(intent, "prepared", None),
                              "created_at", None)
            if type(created) is _datetime.datetime and entry < created:
                raise SubmissionObservationRecordingRefused(
                    RecordingRefusal.CLOCK_REGRESSION)

    # P3: observe, through the proxy. Only this pass's own stop is caught.
    obligations = {cid: replay.intents.get(cid)
                   for cid in (ids if type(ids) is tuple else ())
                   if type(cid) is str}
    proxy = _LookupProxy(client=client, writer=writer, clock=clock,
                         obligations=obligations,
                         previous=entry if entry is not None
                         else _datetime.datetime.min.replace(
                             tzinfo=_datetime.timezone.utc))
    try:
        report = observe_submission_debt(replay=replay, client=proxy)
    except _PassStop as stop:
        if not proxy.owns(stop):
            raise
        return _result(RecordingStatus.NOT_RECORDED, lookups=proxy.lookups,
                       ids=tuple(sorted(obligations)), reason=stop.reason,
                       client_order_id=stop.client_order_id)
    ids = tuple(o.client_order_id for o in report.observations)
    if not ids:
        return _result(RecordingStatus.NO_OBLIGATIONS, lookups=proxy.lookups,
                       ids=())

    # P4: map and preflight. Pure apart from one locked read of the writer's
    # observation state and one advisory READY check.
    records = []
    for observation in report.observations:
        cid = observation.client_order_id
        intent = replay.intents[cid]
        if observation.starting_state is not intent.state:
            return _result(RecordingStatus.NOT_RECORDED,
                           lookups=proxy.lookups, ids=ids,
                           reason=UnrecordedReason.STALE_STATE,
                           client_order_id=cid)
        record = _to_record(observation, intent,
                            replay.prepared_digests[cid], writer.fingerprint,
                            proxy.observed_at[cid])
        if record is None:
            return _result(RecordingStatus.NOT_RECORDED,
                           lookups=proxy.lookups, ids=ids,
                           reason=UnrecordedReason.EVIDENCE_UNREPRESENTABLE,
                           client_order_id=cid)
        records.append(record)
    refusal = _preflight(tuple(records), replay,
                         writer.submission_observations)
    if refusal is not None:
        return _result(RecordingStatus.NOT_RECORDED, lookups=proxy.lookups,
                       ids=ids, reason=refusal[0],
                       client_order_id=refusal[1])
    if writer.state is not WriterState.READY:
        return _result(RecordingStatus.NOT_RECORDED, lookups=proxy.lookups,
                       ids=ids,
                       reason=UnrecordedReason.PRIOR_APPEND_UNCERTAIN
                       if writer.durability_unresolved
                       else UnrecordedReason.WRITER_NOT_READY)

    # P5: append, in sorted order. Each outcome is classified only after
    # the writer returned or raised. Interrupts are never caught.
    recorded: Tuple[str, ...] = ()
    for index, record in enumerate(records):
        cid = record.client_order_id
        try:
            writer.append_submission_observation_at_next_seq(record)
        except JournalPoisonedError:
            # R-W1: refused at entry. THIS record did not start; an
            # EARLIER append is unresolved. Never reported as a clean
            # pre-write refusal.
            return _result(RecordingStatus.STOPPED,
                           lookups=proxy.lookups, ids=ids,
                           recorded=recorded,
                           reason=UnrecordedReason.PRIOR_APPEND_UNCERTAIN,
                           client_order_id=cid)
        except MutationJournalError as exc:
            if not writer.durability_unresolved:
                # Pre-write refusal: definitely not written.
                return _result(RecordingStatus.STOPPED,
                               lookups=proxy.lookups, ids=ids,
                               recorded=recorded,
                               reason=UnrecordedReason.APPEND_REFUSED,
                               client_order_id=cid)
            raise SubmissionObservationAppendUncertain(
                recorded=recorded, uncertain_client_order_id=cid,
                not_attempted=ids[index + 1:], lookups=proxy.lookups,
                obligations_remaining_blocking=ids, cause=exc) from exc
        except Exception as exc:
            raise SubmissionObservationAppendUncertain(
                recorded=recorded, uncertain_client_order_id=cid,
                not_attempted=ids[index + 1:], lookups=proxy.lookups,
                obligations_remaining_blocking=ids, cause=exc) from exc
        recorded += (cid,)

    # P6. R-W1: never success-shaped over an unresolved append.
    if writer.durability_unresolved:
        return _result(RecordingStatus.STOPPED, lookups=proxy.lookups,
                       ids=ids, recorded=recorded,
                       reason=UnrecordedReason.PRIOR_APPEND_UNCERTAIN)
    return _result(RecordingStatus.RECORDED, lookups=proxy.lookups, ids=ids,
                   recorded=recorded)


def record_submission_observations(
        *, session: Any, client: Any,
        clock: Optional[Callable[[], Any]] = None
        ) -> SubmissionObservationRecording:
    """
    Observe every outstanding submission obligation in *session*'s verified
    replay and record each observation durably. NON-RESOLVING: every
    obligation remains blocking on every path.

    Args:
        session: a RESUMED `JournalSession`, borrowed. The caller owns it
            and keeps owning it on every path; it is never closed here.
        client: exactly an `AlpacaClient` that resolved PAPER for this
            journal's account.
        clock: returns an aware-UTC `datetime`; read once at entry and once
            after each lookup. Defaults to the system clock.

    Returns:
        SubmissionObservationRecording: NO_OBLIGATIONS, RECORDED,
        NOT_RECORDED (nothing written) or STOPPED (a definite prefix
        written, then a pre-write refusal).

    Raises:
        SubmissionObservationRecordingRefused: refused before any lookup,
            including RECORDER_BUSY and RECORDER_GUARD_ORPHANED.
        SubmissionObservationAppendUncertain: one append's outcome is
            uncertain after an ordinary exception.
        SubmissionObservationRecorderDefect: the lookup bound was violated.
        Anything that escapes the client's lookup, the clock or the
        observer, unchanged -- including `SubmissionObservationAborted` and
        every interrupt. An ordinary exception raised inside the genuine
        client's `_trading` call does not escape: the client returns it as
        a shaped lookup result, which may be recorded (module docstring).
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
