"""
core/liquidation_recovery.py -- ONE BOUNDED, READ-ONLY RECOVERY PASS over a
durable liquidation attempt's attributable close orders (circuit-breaker
L2-R2).

WHAT THIS IS. A synchronous function that, for the journal's durable
liquidation attempt, reads each close order the authoritative ACKNOWLEDGED
outcome attributes to it EXACTLY ONCE, and appends what each read
established as a non-resolving `liquidation_recovery_observation`.

TWO DIFFERENT KINDS OF EFFECT, AND THEY MUST NOT BE CONFUSED.

  * TOWARD THE BROKER IT IS READ-ONLY. Exactly one client method is ever
    called, `lookup_order_by_broker_order_id` -- a GET. Nothing is
    submitted, cancelled, replaced or liquidated, here or in any cleanup.
  * TOWARD THE JOURNAL IT WRITES. Each faithfully representable read is
    made durable through the writer's one atomic recovery append. Nothing
    else is appended, and no writer or replay state is touched directly.

WHAT THIS IS NOT.

  * NOT RESOLUTION. Every observation is evidence only. The attempt stays
    liquidation debt, the reservation stays, HALT stays, and no authority
    is granted or restored -- even when every order reads `filled` or
    `canceled`. A terminal close order is a fact about that order, not
    about the account: it does not prove flatness, completed cancellation
    or the absence of pending broker effects.
  * NOT A WORKER. No thread, no schedule, no loop over passes, no sleep and
    no retry layer of its own. A second pass is a second explicit call.
  * NOT A DEADLINE. The pass is bounded in LOOKUPS -- at most one per
    attributable order, so at most `MAX_LIQUIDATION_OBSERVATIONS` -- not in
    wall-clock time. Each lookup inherits the client's ordinary read
    policy (`_with_retry`: 404 and other permanent statuses fail fast; 429,
    5xx, resets and timeouts back off up to `reconnect_max_attempts`, each
    request under the installed request timeout), so one pass can take
    several of those budgets in sequence. No claim is made about the total.

THE SURFACE IS THE CONTRACT. The function takes the journal writer and the
broker client, and an optional clock. It is NOT given a runtime, an
authority, a lease, a liquidation capability, a permit, a boundary or any
mutation callable, so "performs no mutation" is a fact about the
signature rather than a discipline. The caller owns the writer (normally
through its `JournalSession`) and must keep it open until this returns;
nothing here closes it.
"""
from __future__ import annotations

import datetime as _datetime
import logging
from enum import Enum
from typing import Any, Callable, NamedTuple, Optional, Tuple

from core.alpaca_client import (
    ORDER_NOT_FOUND_BROKER_CODE,
    BrokerOrderLookupResult,
    OrderLookupOutcome,
)
from core.mutation_journal import (
    JournalMode,
    MutationJournalError,
    MutationJournalWriter,
    WriterState,
    account_fingerprint,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    MAX_LIQUIDATION_OBSERVATIONS,
    SEQ_UNASSIGNED,
    JournalRecordError,
    LiquidationEvidence,
    LiquidationLookupDisposition,
    LiquidationOrderStatus,
    LiquidationOutcomeState,
    LiquidationPositionResult,
    LiquidationRecoveryObservationRecord,
    serialize_liquidation_recovery,
)

logger = logging.getLogger(__name__)

__all__ = [
    "LiquidationRecoveryProvenanceError",
    "RecoveryPassStatus",
    "UnrecordableReason",
    "LiquidationRecoveryPass",
    "read_liquidation_recovery",
]


class LiquidationRecoveryProvenanceError(RuntimeError):
    """
    The writer or client is not a genuine PAPER pair for ONE account.
    Raised BEFORE any broker read; nothing is read and nothing is written.
    """


class RecoveryPassStatus(Enum):
    """
    How the pass ended. NONE OF THESE IS RESOLUTION OR PERMISSION.
    """

    #: The journal holds no durable liquidation attempt. No read.
    NO_LIQUIDATION_ATTEMPT = "no_liquidation_attempt"
    #: A PREPARED with no outcome: nothing is attributable. No read, and
    #: the attempt stays blocking.
    PREPARED_WITHOUT_OUTCOME = "prepared_without_outcome"
    #: The outcome attributes no close order uniquely -- REJECTED,
    #: AMBIGUOUS, an empty or unattributing ACKNOWLEDGED, or only duplicate
    #: ids. No read, and the attempt stays blocking.
    NO_ATTRIBUTABLE_ORDERS = "no_attributable_orders"
    #: The clock reads earlier than the durable outcome, so no observation
    #: could be recorded truthfully. No read; the timestamp is not falsified.
    CLOCK_REGRESSION = "clock_regression"
    #: Every attributable order was read exactly once. Some reads may have
    #: been unrecordable; see `unrecordable`.
    COMPLETED = "completed"
    #: A read's evidence could not be appended though the journal is
    #: healthy (a pre-write refusal, or the clock regressed mid-pass). The
    #: pass stopped; later orders were NOT read.
    STOPPED = "stopped"


class UnrecordableReason(Enum):
    """
    Why one read produced no record. A CLOSED vocabulary, never broker text.
    """

    #: The client returned something other than a `BrokerOrderLookupResult`.
    UNSUPPORTED_RESULT = "unsupported_result"
    #: The outcome is not one of the four known lookup dispositions.
    UNSUPPORTED_OUTCOME = "unsupported_outcome"
    #: The result, or the FOUND order, names a different or unreadable id.
    IDENTITY_MISMATCH = "identity_mismatch"
    #: FOUND, but the order is not a plain mapping or carries lookup-failure
    #: diagnostics a FOUND record cannot hold.
    MALFORMED_FOUND = "malformed_found"
    #: FOUND, but the order's symbol is not the one the outcome attributed.
    SYMBOL_MISMATCH = "symbol_mismatch"
    #: ABSENT without exactly HTTP 404 and the not-found broker code.
    ABSENT_WITHOUT_NOT_FOUND = "absent_without_not_found"
    #: The diagnostics cannot be stored in full (wrong types, oversized or
    #: message-like text). Refused rather than dropped or truncated.
    EVIDENCE_UNREPRESENTABLE = "evidence_unrepresentable"
    #: The writer refused the append before writing (the journal is still
    #: READY). The pass stops here.
    APPEND_REFUSED = "append_refused"
    #: The clock read earlier than the durable outcome after this read. The
    #: pass stops here.
    CLOCK_REGRESSION = "clock_regression"


class LiquidationRecoveryPass(NamedTuple):
    """
    What one pass did. BOUNDED, AND NEVER PERMISSION.

    Every tuple holds at most `MAX_LIQUIDATION_OBSERVATIONS` entries. No raw
    broker payload or exception message appears anywhere. Nothing here says
    the attempt is resolved -- no field can -- and a caller must not branch
    on it for authority: only a fresh replay decides eligibility, and
    liquidation debt survives every outcome of this pass.
    """

    status: RecoveryPassStatus
    #: The durable attempt the pass concerned, or None if there is none.
    attempt_id: Optional[str]
    #: Broker lookups actually issued. Never more than one per order.
    lookups: int
    #: The observations made durable, in pass order.
    recorded: Tuple[LiquidationRecoveryObservationRecord, ...] = ()
    #: `(order_id, reason)` for each read that produced no record.
    unrecordable: Tuple[Tuple[str, UnrecordableReason], ...] = ()
    #: Order ids in more than one SUCCEEDED entry: not attributed, not read.
    ambiguous_order_ids: Tuple[str, ...] = ()
    #: Attributable order ids the pass stopped before reading.
    not_read: Tuple[str, ...] = ()


def _utc_now() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


def _alpaca_client_type() -> type:
    """The genuine broker client type, resolved at call time."""
    from core.alpaca_client import AlpacaClient
    return AlpacaClient


def _require_provenance(writer: Any, client: Any) -> None:
    """
    Establish ONE genuine PAPER account for both sides, or raise.

    THE TRUST ROOT IS THE TWO OBJECTS, NOT A STRING, matching the L2-D2B
    adapter issuer: the client must be exactly an `AlpacaClient` that
    resolved PAPER, and the fingerprint is computed HERE from that client's
    own account identity and compared with the journal's -- no caller
    supplies an account or a mode.
    """
    if type(writer) is not MutationJournalWriter:
        raise LiquidationRecoveryProvenanceError(
            f"writer must be exactly a MutationJournalWriter, got "
            f"{type(writer).__name__}.")
    if writer.state is not WriterState.READY:
        raise LiquidationRecoveryProvenanceError(
            f"the journal writer is {writer.state.value}, not ready; no "
            f"evidence could be recorded, so nothing is read.")
    if writer.mode is not JournalMode.PAPER:
        raise LiquidationRecoveryProvenanceError(
            "the journal is not PAPER; recovery reads are PAPER-only.")
    if type(client) is not _alpaca_client_type():
        raise LiquidationRecoveryProvenanceError(
            f"client must be exactly an AlpacaClient, got "
            f"{type(client).__name__}.")
    if client.is_paper is not True:
        raise LiquidationRecoveryProvenanceError(
            "the broker client did not resolve PAPER; refusing to read.")
    if account_fingerprint(JournalMode.PAPER,
                           client.account_identity()) != writer.fingerprint:
        raise LiquidationRecoveryProvenanceError(
            "the broker client's account is not this journal's account. "
            "Neither fingerprint is printed.")


def _require_clock_value(value: Any) -> _datetime.datetime:
    if type(value) is not _datetime.datetime or value.tzinfo is None \
            or value.utcoffset() != _datetime.timedelta(0):
        raise TypeError(
            f"clock must return an aware UTC datetime, got {value!r}.")
    return value


def _attributable(outcome) -> Tuple[Tuple[Tuple[str, str], ...],
                                    Tuple[str, ...]]:
    """
    `((order_id, symbol), ...)` attributed exactly once, and the ambiguous
    ids -- in outcome order. The same rule the writer re-checks.
    """
    counts: dict = {}
    for obs in outcome.observations:
        if obs.result is LiquidationPositionResult.SUCCEEDED:
            counts[obs.order_id] = counts.get(obs.order_id, 0) + 1
    unique, ambiguous, seen = [], [], set()
    for obs in outcome.observations:
        if obs.result is not LiquidationPositionResult.SUCCEEDED \
                or obs.order_id in seen:
            continue
        seen.add(obs.order_id)
        if counts[obs.order_id] == 1:
            unique.append((obs.order_id, obs.symbol))
        else:
            ambiguous.append(obs.order_id)
    return tuple(unique), tuple(ambiguous)


def _evidence(http_status: Any, broker_code: Any,
              exception_type: Any) -> Optional[LiquidationEvidence]:
    if http_status is None and broker_code is None and exception_type is None:
        return None
    return LiquidationEvidence(http_status=http_status,
                               broker_code=broker_code,
                               exception_type=exception_type)


def _status_of(order: dict) -> LiquidationOrderStatus:
    """
    The closed status for a FOUND order. Normalised exactly as the cancel
    reconciler's `classify_target` reads it; anything missing, non-string or
    unknown is UNRECOGNIZED -- never a guess, never terminal.
    """
    raw = order.get("status")
    raw = getattr(raw, "value", raw)
    if type(raw) is not str:
        return LiquidationOrderStatus.UNRECOGNIZED
    text = raw.lower()
    if text == LiquidationOrderStatus.UNRECOGNIZED.value:
        return LiquidationOrderStatus.UNRECOGNIZED
    try:
        return LiquidationOrderStatus(text)
    except ValueError:
        return LiquidationOrderStatus.UNRECOGNIZED


def _map(result: Any, order_id: str, symbol: str
         ) -> Tuple[Optional[LiquidationLookupDisposition], Any, Any,
                    Optional[UnrecordableReason]]:
    """
    `(disposition, (symbol, status), evidence, None)` or
    `(None, None, None, reason)`. PURE, and strict: nothing outside the
    client's documented shapes becomes a disposition.
    """
    if type(result) is not BrokerOrderLookupResult:
        return None, None, None, UnrecordableReason.UNSUPPORTED_RESULT
    outcome = result.outcome
    if type(outcome) is not OrderLookupOutcome:
        return None, None, None, UnrecordableReason.UNSUPPORTED_OUTCOME
    if type(result.broker_order_id) is not str \
            or result.broker_order_id != order_id:
        return None, None, None, UnrecordableReason.IDENTITY_MISMATCH

    if outcome is OrderLookupOutcome.FOUND:
        order = result.order
        if type(order) is not dict or result.http_status is not None \
                or result.broker_code is not None \
                or result.exception_type is not None \
                or result.detail is not None:
            return None, None, None, UnrecordableReason.MALFORMED_FOUND
        returned = order.get("id")
        if type(returned) is not str or returned != order_id:
            return None, None, None, UnrecordableReason.IDENTITY_MISMATCH
        if type(order.get("symbol")) is not str \
                or order["symbol"] != symbol:
            return None, None, None, UnrecordableReason.SYMBOL_MISMATCH
        return (LiquidationLookupDisposition.FOUND,
                (symbol, _status_of(order)), None, None)

    # `detail` is deliberately NOT carried: it is the CLIENT's closed
    # vocabulary, and the evidence record has no field for it -- the cancel
    # reconciler's convention. Everything that IS carried must fit whole.
    evidence = _evidence(result.http_status, result.broker_code,
                         result.exception_type)
    if outcome is OrderLookupOutcome.ABSENT:
        if evidence is None or type(evidence.http_status) is not int \
                or evidence.http_status != 404 \
                or type(evidence.broker_code) is not int \
                or evidence.broker_code != ORDER_NOT_FOUND_BROKER_CODE:
            return (None, None, None,
                    UnrecordableReason.ABSENT_WITHOUT_NOT_FOUND)
        return LiquidationLookupDisposition.ABSENT, None, evidence, None
    if outcome is OrderLookupOutcome.PERMANENT_FAILURE:
        return (LiquidationLookupDisposition.PERMANENT_FAILURE, None,
                evidence, None)
    return LiquidationLookupDisposition.INCONCLUSIVE, None, evidence, None


def read_liquidation_recovery(*, writer: Any, client: Any,
                              clock: Optional[Callable[[], Any]] = None
                              ) -> LiquidationRecoveryPass:
    """
    One synchronous, bounded, read-only pass. Evidence only.

    ORDER, AND EVERY STEP BEFORE A READ IS LOCAL:

        provenance (exact writer and client types, PAPER, one account) ->
        the writer's durable PREPARED and outcome -> attributable ids ->
        clock not before the outcome -> for each id, exactly once:
        writer still READY -> one lookup -> observation time -> strict
        mapping -> one atomic append

    FAILURE CONTRACT.

      * Provenance: `LiquidationRecoveryProvenanceError` before any read.
      * A lookup raising an `Exception`: recorded as INCONCLUSIVE carrying
        the exception CLASS NAME only (the client's own convention), if
        that name is storable; otherwise unrecordable. The pass continues
        -- a GET cannot create exposure.
      * An unrepresentable read: reported in `unrecordable`, nothing is
        written for it, and the pass continues to the next order.
      * The writer refusing an append while staying READY, or the clock
        reading before the outcome mid-pass: the pass STOPS, the remaining
        ids are reported in `not_read`, and nothing is retried.
      * The writer not READY before a read, or an append that leaves it
        not READY (poisoned or closed): the error PROPAGATES and no further
        read is issued. An uncertain append is never retried.
      * `BaseException` from anywhere: propagates unchanged. Nothing claims
        success and nothing is cleaned up toward the broker.

    Args:
        writer: the journal's `MutationJournalWriter`, exactly. The caller
            owns it and keeps it open until this returns.
        client: the genuine PAPER `AlpacaClient`. Only
            `lookup_order_by_broker_order_id` is called on it.
        clock: optional, returns an aware UTC datetime. For tests; it
            affects timestamps only, never provenance.

    Returns:
        LiquidationRecoveryPass: bounded diagnostics. NOT permission, and
        never a statement that the attempt is resolved.
    """
    now = _utc_now if clock is None else clock
    _require_provenance(writer, client)

    attempt = writer.liquidation_attempt
    if attempt is None:
        return LiquidationRecoveryPass(
            RecoveryPassStatus.NO_LIQUIDATION_ATTEMPT, None, 0)
    if attempt.account_fingerprint != writer.fingerprint \
            or attempt.mode is not JournalMode.PAPER:
        raise LiquidationRecoveryProvenanceError(
            "the durable attempt does not belong to this PAPER journal.")
    outcome = writer.liquidation_outcome
    if outcome is None:
        return LiquidationRecoveryPass(
            RecoveryPassStatus.PREPARED_WITHOUT_OUTCOME, attempt.attempt_id,
            0)
    if outcome.attempt_id != attempt.attempt_id \
            or outcome.prepared_seq != attempt.seq:
        raise LiquidationRecoveryProvenanceError(
            "the durable outcome does not belong to the durable attempt.")
    if outcome.outcome is not LiquidationOutcomeState.ACKNOWLEDGED:
        return LiquidationRecoveryPass(
            RecoveryPassStatus.NO_ATTRIBUTABLE_ORDERS, attempt.attempt_id, 0)

    eligible, ambiguous = _attributable(outcome)
    if len(eligible) > MAX_LIQUIDATION_OBSERVATIONS:
        raise MutationJournalError(
            "more attributable orders than an outcome can hold; refusing "
            "an unbounded pass.")
    if not eligible:
        return LiquidationRecoveryPass(
            RecoveryPassStatus.NO_ATTRIBUTABLE_ORDERS, attempt.attempt_id, 0,
            ambiguous_order_ids=ambiguous)
    if _require_clock_value(now()) < outcome.observed_at:
        return LiquidationRecoveryPass(
            RecoveryPassStatus.CLOCK_REGRESSION, attempt.attempt_id, 0,
            ambiguous_order_ids=ambiguous,
            not_read=tuple(oid for oid, _ in eligible))

    lookups = 0
    recorded, unrecordable = [], []
    status = RecoveryPassStatus.COMPLETED
    not_read: Tuple[str, ...] = ()
    for index, (order_id, symbol) in enumerate(eligible):
        # NO READ WHOSE EVIDENCE COULD NOT BE RECORDED. A writer closed or
        # poisoned since the last append stops the pass before the network.
        if writer.state is not WriterState.READY:
            raise MutationJournalError(
                f"the journal writer became {writer.state.value} during the "
                f"recovery pass; no further order is read.")

        try:
            result = client.lookup_order_by_broker_order_id(order_id)
            read_error = None
        except Exception as exc:  # BaseException deliberately propagates.
            result, read_error = None, exc
        lookups += 1
        observed_at = _require_clock_value(now())

        if read_error is not None:
            disposition, found, reason = (
                LiquidationLookupDisposition.INCONCLUSIVE, None, None)
            evidence = LiquidationEvidence(
                exception_type=type(read_error).__name__)
        else:
            disposition, found, evidence, reason = _map(result, order_id,
                                                        symbol)
        if reason is not None:
            unrecordable.append((order_id, reason))
            continue

        if observed_at < outcome.observed_at:
            unrecordable.append((order_id,
                                 UnrecordableReason.CLOCK_REGRESSION))
            status = RecoveryPassStatus.STOPPED
            not_read = tuple(oid for oid, _ in eligible[index + 1:])
            break

        record = LiquidationRecoveryObservationRecord(
            journal_schema=JOURNAL_SCHEMA,
            attempt_id=attempt.attempt_id,
            prepared_seq=attempt.seq,
            outcome_seq=outcome.seq,
            source_trip_key=attempt.source_trip_key,
            trip_record_seq=attempt.trip_record_seq,
            status=attempt.status,
            account_fingerprint=attempt.account_fingerprint,
            mode=attempt.mode,
            order_id=order_id,
            disposition=disposition,
            order_symbol=None if found is None else found[0],
            order_status=None if found is None else found[1],
            evidence=evidence,
            observed_at=observed_at,
            seq=SEQ_UNASSIGNED,
        )
        # SHAPE CHECK, PURE AND LOCAL, so evidence that cannot be stored
        # whole is reported rather than handed to the writer. The seq is
        # the one just after the durable outcome -- valid for the shape
        # rule and never read from the writer; the writer assigns the real
        # one under its lock.
        try:
            serialize_liquidation_recovery(record._replace(
                seq=outcome.seq + 1))
        except JournalRecordError:
            unrecordable.append((order_id,
                                 UnrecordableReason.EVIDENCE_UNREPRESENTABLE))
            continue

        try:
            durable = writer.append_liquidation_recovery_observation_at_next_seq(
                record)
        except Exception:
            # A READY writer refused BEFORE writing: nothing is durable, and
            # the journal is healthy, but this pass's view no longer agrees
            # with it -- stop rather than keep reading. Anything else
            # (poisoned, closed) is an uncertain or impossible append:
            # propagate, never retry.
            if writer.state is not WriterState.READY:
                raise
            unrecordable.append((order_id,
                                 UnrecordableReason.APPEND_REFUSED))
            status = RecoveryPassStatus.STOPPED
            not_read = tuple(oid for oid, _ in eligible[index + 1:])
            break
        recorded.append(durable)

    logger.warning(
        "Liquidation recovery pass %s: %d lookup(s), %d observation(s) "
        "recorded, %d unrecordable. Evidence only -- the attempt remains "
        "liquidation debt and no authority is restored.",
        status.value, lookups, len(recorded), len(unrecordable))
    return LiquidationRecoveryPass(
        status=status, attempt_id=attempt.attempt_id, lookups=lookups,
        recorded=tuple(recorded), unrecordable=tuple(unrecordable),
        ambiguous_order_ids=ambiguous, not_read=not_read)
