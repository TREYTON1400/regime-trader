"""
liquidation_boundary.py -- circuit-breaker L2-D2B: the PROTECTED liquidation.

WHAT THIS OWNS. The one ordered sequence that may send a bulk liquidation:

    lifecycle admission (this module's gate, not the mutation lease)
    -> authorize under the EXISTING mutation lease (L2-C)
    -> durable liquidation PREPARED (L2-D1)
    -> consume the single-use permit
    -> invoke the bound adapter EXACTLY ONCE
    -> classify the answer conservatively; append ONE outcome (L2-D2A)
    -> revoke mutation authority
    -> release the lease, then the lifecycle scope

UNWIRED. The runtime constructs the boundary; NO production module calls
`execute`. Nothing here is a reconciliation, a debt discharge or a re-arm:
every outcome -- including a full ACKNOWLEDGED -- leaves the attempt as
blocking debt, and the returned result is never permission to retry.

LOCK ORDER, AND WHAT IS NEVER HELD. lifecycle-gate lock (brief, only to
register or retire a scope) -> mutation lease (held from authorization to
release) -> authorizer lock / writer append lock (brief, inside individual
calls). The gate lock is never held while waiting for the lease, while
calling the adapter, or during I/O; the writer's append lock is never held
across the adapter call; there is no nested mutation lease.

REVOCATION. Once a PREPARED is durable -- or may be, because its append
failed after bytes may have reached disk -- every exit revokes mutation
authority BEFORE the lease is released, success included. Revocation does
not recall a request already sent; it stops anything further. A refusal
before any write, with the writer still READY and no new intent, does not
revoke.

CLASSIFICATION. REJECTED is never produced: nothing the current adapter
reports proves the whole operation was refused before it was applied.
Every uncertain answer -- an adapter or parser exception, an unsupported
result shape, more than `MAX_LIQUIDATION_OBSERVATIONS` entries, an entry
that fails validation, a record that would not frame -- is AMBIGUOUS, and
no broker text is stored. The adapter is never called a second time.

THIS IS A STATIC-AND-BEHAVIOURAL FIREWALL, NOT A SANDBOX. Python reflection
can reach any object; what is pinned is that ordinary supported interfaces
cannot construct an accepted boundary, swap its adapter, or reach the bulk
broker call by another route.
"""
from __future__ import annotations

import datetime as _datetime
import threading
from contextlib import contextmanager
from typing import Any, Iterator, NamedTuple, Optional, Tuple

from core.liquidation_permit import LiquidationAuthorizer
from core.mutation_journal import (
    MutationJournalError,
    WriterState,
    account_fingerprint,
    frame_record,
    liquidation_attempt_id,
)
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    MAX_LIQUIDATION_OBSERVATIONS,
    SEQ_UNASSIGNED,
    JournalMode,
    JournalRecordError,
    LiquidationEvidence,
    LiquidationMalformation,
    LiquidationOperation,
    LiquidationOutcomeRecord,
    LiquidationOutcomeState,
    LiquidationPositionObservation,
    LiquidationPositionResult,
    LiquidationPreparedRecord,
    serialize_liquidation_outcome,
)
from core.mutation_journal_session import JournalSession

__all__ = [
    "LiquidationBoundaryError",
    "LiquidationRuntimeBusyError",
    "LiquidationAdmissionClosedError",
    "LiquidationLifecycleGate",
    "PaperLiquidationAdapter",
    "issue_paper_liquidation_adapter",
    "LiquidationExecution",
    "LiquidationBoundary",
]

#: Fixed revocation reasons. Trusted primitives built here, so the
#: authority's state lock never converts a caller-controlled object.
REVOKE_REASON_LIQUIDATION_INTENT = (
    "liquidation PREPARED is durable; its broker outcome is unresolved debt")
REVOKE_REASON_LIQUIDATION_UNCERTAIN = (
    "liquidation PREPARED append failed after bytes may have been written")


#: The placeholder sequence a draft outcome is VALIDATED and FRAMED at
#: before it is appended. Deliberately not the writer's `next_seq`: only the
#: journal allocates or reads sequences. THIS IS A HEURISTIC, NOT A PROOF.
#: Framing depends on the sequence through its decimal width, so the
#: preflight is conservative only for real sequences below 10**15 -- which
#: nothing enforces. The AUTHORITATIVE check is the writer's own framing at
#: append time; if it refuses before any byte, with the writer still READY
#: and nothing published, one minimal-AMBIGUOUS fallback is attempted.
_PREFLIGHT_SEQ: int = 10 ** 15


def _utc_now() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


def _alpaca_client_type() -> type:
    """The genuine broker client type, resolved lazily at issuance."""
    from core.alpaca_client import AlpacaClient
    return AlpacaClient


#: The construction key for the adapter. Module-private: only
#: `issue_paper_liquidation_adapter` passes it.
_ISSUE = object()


def _runtime_type() -> type:
    """The one owner type, resolved lazily (the root imports this module)."""
    from core.mutation_runtime import MutationRuntime
    return MutationRuntime


class LiquidationBoundaryError(RuntimeError):
    """The boundary refused, or its composition is not the owner's."""


class LiquidationRuntimeBusyError(RuntimeError):
    """
    `close()` was refused because a liquidation scope is active.

    NOTHING WAS CLOSED. The runtime, its journal and the active scope are
    left exactly as they were; admission is closed so no NEW execution can
    start. Retry the close once the active execution has finished.
    """


class LiquidationAdmissionClosedError(RuntimeError):
    """The runtime is closing or closed; no liquidation may begin."""


# ---------------------------------------------------------------------------
# Lifecycle admission
# ---------------------------------------------------------------------------

class LiquidationLifecycleGate:
    """
    Runtime-close versus execution admission. NOT a mutation lock.

    Each execution holds one identity-bound scope token for its whole
    active interval. There is no public begin/end counter: a scope is
    retired only by the context manager that registered it, by identity.

    RACE CONTRACT. Close and admission take the same short lock:
      * close wins -> admission is closed; every later execution refuses;
      * execution wins -> close raises `LiquidationRuntimeBusyError`,
        closes admission (no NEW execution may start), and destroys nothing
        -- the active scope runs to completion and a later close succeeds.

    LEAKED-BUSY IS FAIL-CLOSED. If an interrupt lands inside the scope's
    own cleanup, the token may stay registered; close then refuses forever
    rather than reporting false quiescence.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._admitting = True
        self._active: set = set()

    @property
    def admitting(self) -> bool:
        with self._lock:
            return self._admitting

    @property
    def active(self) -> int:
        """Diagnostic only; never an admission test."""
        with self._lock:
            return len(self._active)

    @contextmanager
    def _scope(self) -> Iterator[None]:
        token = object()
        with self._lock:
            if not self._admitting:
                raise LiquidationAdmissionClosedError(
                    "the mutation runtime is closing or closed; no "
                    "liquidation may begin.")
            self._active.add(token)
        try:
            yield
        finally:
            with self._lock:
                self._active.discard(token)

    def close_admission(self) -> None:
        """
        Close admission atomically; raise if a scope is still active.

        Called by `MutationRuntime.close()` BEFORE any resource is
        released. On a busy refusal admission stays closed and nothing else
        changes.
        """
        with self._lock:
            self._admitting = False
            if self._active:
                raise LiquidationRuntimeBusyError(
                    "refusing to close the mutation runtime: a liquidation "
                    "is in progress. Nothing was closed; no new liquidation "
                    "may start. Retry once it has finished.")


# ---------------------------------------------------------------------------
# The bound adapter
# ---------------------------------------------------------------------------

class PaperLiquidationAdapter:
    """
    The ONE narrow route from the boundary to the broker's bulk close.

    NOT PUBLICLY CONSTRUCTIBLE. Only `issue_paper_liquidation_adapter`
    mints one, and only over a GENUINE `AlpacaClient` (exact type) that
    resolved PAPER; the account fingerprint is derived from that client's
    own `account_identity()`, never supplied by a caller. Holds nothing
    else. Its one method makes exactly one `liquidate_all()` call, which is
    itself one un-retried bulk DELETE. Immutable, uncopyable, unpicklable.
    """

    __slots__ = ("_client", "_account_fingerprint")

    def __init__(self, *, _key: object, client: Any,
                 account_fingerprint: str) -> None:
        if _key is not _ISSUE:
            raise TypeError(
                "PaperLiquidationAdapter cannot be constructed directly; "
                "use issue_paper_liquidation_adapter(client).")
        object.__setattr__(self, "_client", client)
        object.__setattr__(self, "_account_fingerprint", account_fingerprint)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("the liquidation adapter is immutable")

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("the liquidation adapter cannot be copied or "
                        "serialised")

    def __reduce__(self) -> Any:
        return self.__reduce_ex__(2)

    @property
    def account_fingerprint(self) -> str:
        return self._account_fingerprint

    @property
    def mode(self) -> JournalMode:
        """PAPER only: the bootstrap refuses any other client."""
        return JournalMode.PAPER

    def invoke(self) -> Any:
        """ONE bulk liquidation call. Never retried here or by the caller."""
        return self._client.liquidate_all()


def issue_paper_liquidation_adapter(client: Any
                                    ) -> Optional[PaperLiquidationAdapter]:
    """
    Issue the liquidation adapter for a GENUINE PAPER broker client, or None.

    THE TRUST ROOT IS THE CLIENT OBJECT, NOT A STRING. A duck-typed check
    (`is_paper`, `account_identity()`) can be satisfied by any object, so
    it cannot ground a broker-capable route on its own. The client must be
    exactly an `AlpacaClient` -- the class whose `liquidate_all` is the
    reviewed single-attempt bulk DELETE -- that resolved PAPER at
    construction. The fingerprint is computed here from that client's own
    account identity, so no caller-chosen account string is involved.

    Returns None -- no liquidation capability, fail-closed -- for any other
    object, a subclass, or a client that did not resolve PAPER.
    """
    if type(client) is not _alpaca_client_type():
        return None
    if client.is_paper is not True:
        return None
    return PaperLiquidationAdapter(
        _key=_ISSUE, client=client,
        account_fingerprint=account_fingerprint(JournalMode.PAPER,
                                                client.account_identity()))


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

class LiquidationExecution(NamedTuple):
    """
    What one execution recorded. NEVER permission to retry.

    `outcome` is None only when no outcome could be made durable; the
    attempt is outstanding debt either way, and authority is revoked.
    """

    attempt: LiquidationPreparedRecord
    outcome: Optional[LiquidationOutcomeRecord]
    adapter_exception_type: Optional[str]


# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------

class LiquidationBoundary:
    """
    One runtime's protected liquidation. Constructed ONLY by its owning
    `MutationRuntime`, which passes itself, its lifecycle gate and the
    adapter the bootstrap bound. No other collaborator can be supplied, and
    none can be swapped afterwards.
    """

    def __init__(self, *, owner: Any, lifecycle: Any,
                 adapter: Any) -> None:
        if type(owner) is not _runtime_type():
            raise TypeError(
                "owner must be exactly a MutationRuntime, got %s."
                % type(owner).__name__)
        if owner.liquidation_boundary is not None:
            raise LiquidationBoundaryError(
                "this runtime already owns a liquidation boundary.")
        if type(lifecycle) is not LiquidationLifecycleGate:
            raise TypeError("lifecycle must be the runtime's "
                            "LiquidationLifecycleGate.")
        if type(adapter) is not PaperLiquidationAdapter:
            raise TypeError(
                "adapter must be exactly a PaperLiquidationAdapter, got %s."
                % type(adapter).__name__)
        authorizer = owner.liquidation_authorizer
        session = owner.session
        authority = owner.mutation_authority
        if type(authorizer) is not LiquidationAuthorizer or authority is None:
            raise LiquidationBoundaryError(
                "the runtime holds no liquidation authorisation; no boundary "
                "is composed.")
        if type(session) is not JournalSession:
            raise TypeError("the owner's session must be exactly a "
                            "JournalSession.")
        writer = session.writer
        if writer.mode is not JournalMode.PAPER \
                or adapter.mode is not JournalMode.PAPER:
            raise LiquidationBoundaryError(
                "liquidation is PAPER-only; this journal or adapter is not.")
        if adapter.account_fingerprint != writer.fingerprint:
            raise LiquidationBoundaryError(
                "the adapter is bound to a different account than this "
                "runtime's journal.")
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "_lifecycle", lifecycle)
        object.__setattr__(self, "_adapter", adapter)
        object.__setattr__(self, "_authorizer", authorizer)
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "_writer", writer)
        object.__setattr__(self, "_authority", authority)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("the liquidation boundary is immutable")

    # -- the one operation ---------------------------------------------------

    def execute(self, *, capability: Any,
                timeout: Optional[float] = None) -> LiquidationExecution:
        """
        Attempt the ONE protected bulk liquidation for the accepted trip.

        Raises before any intent is recorded (zero adapter calls) when the
        runtime is closing, the boundary is not the owner's, the
        authoriser refuses (policy, capability, trip, writer, lease), or
        authority is revoked. After a PREPARED may be durable, authority is
        revoked on every exit; a non-`Exception` interrupt is re-raised
        after the outcome is recorded and authority revoked.
        """
        with self._lifecycle._scope():
            self._require_bound()
            with self._authorizer.authorize(capability=capability,
                                            timeout=timeout) as permit:
                return self._execute_under_lease(permit, capability)

    # -- internals -------------------------------------------------------------

    def _require_bound(self) -> None:
        owner = self._owner
        if owner.liquidation_boundary is not self \
                or owner.liquidation_authorizer is not self._authorizer \
                or owner.session is not self._session \
                or owner.mutation_authority is not self._authority:
            raise LiquidationBoundaryError(
                "this boundary is not the one its runtime owns, or the "
                "runtime's composition no longer matches it.")

    def _execute_under_lease(self, permit: Any,
                             capability: Any) -> LiquidationExecution:
        writer = self._writer
        facts = dict(source_trip_key=permit.source_trip_key,
                     trip_record_seq=permit.trip_record_seq,
                     status=permit.status,
                     account_fingerprint=permit.account_fingerprint,
                     mode=permit.mode,
                     operation=LiquidationOperation.CLOSE_ALL_POSITIONS,
                     cancel_open_orders=True)
        prepared = LiquidationPreparedRecord(
            journal_schema=JOURNAL_SCHEMA,
            attempt_id=liquidation_attempt_id(**facts),
            prepared_at=_utc_now(), seq=SEQ_UNASSIGNED, **facts)

        before = writer.liquidation_attempt
        try:
            attempt = writer.append_liquidation_prepared_at_next_seq(prepared)

            # The permit is spent only once the intent is durable.
            self._authorizer.consume(permit, capability=capability)

            results: Any = None
            adapter_exc: Optional[BaseException] = None
            try:
                results = self._adapter.invoke()
            except BaseException as exc:          # noqa: B902 -- deliberate
                adapter_exc = exc

            outcome = self._record_outcome(attempt, results, adapter_exc)
            if adapter_exc is not None \
                    and not isinstance(adapter_exc, Exception):
                raise adapter_exc
            return LiquidationExecution(
                attempt=attempt, outcome=outcome,
                adapter_exception_type=(None if adapter_exc is None
                                        else type(adapter_exc).__name__))
        finally:
            # DECIDED FROM THE WRITER, NOT FROM A LOCAL FLAG, so no window
            # between the append returning and a flag being set can skip
            # it. A published attempt is durable intent; a writer that is no
            # longer READY may hold one. Either way: revoke, before the
            # lease is released by the enclosing `authorize()`.
            published = writer.liquidation_attempt is not before
            if published or writer.state is not WriterState.READY:
                self._authority.revoke(
                    reason=(REVOKE_REASON_LIQUIDATION_INTENT if published
                            else REVOKE_REASON_LIQUIDATION_UNCERTAIN),
                    client_order_id=None)

    def _record_outcome(self, attempt: LiquidationPreparedRecord,
                        results: Any, adapter_exc: Optional[BaseException]
                        ) -> Optional[LiquidationOutcomeRecord]:
        """
        Append ONE outcome: the faithful one if it validates and frames,
        otherwise a minimal AMBIGUOUS one. Never a second append through a
        writer whose durability is uncertain.
        """
        writer = self._writer
        observed_at = _utc_now()
        exc_name = None if adapter_exc is None else type(adapter_exc).__name__
        candidate = _faithful_outcome(attempt, results, exc_name, observed_at)
        minimal = candidate is None or not _frames(candidate)
        if minimal:
            candidate = _minimal_ambiguous(attempt, exc_name, observed_at)
        try:
            return writer.append_liquidation_outcome_at_next_seq(candidate)
        except (MutationJournalError, JournalRecordError):
            # ONE fallback, and only for a refusal BEFORE any byte: the
            # writer is still READY and published nothing. A writer whose
            # durability is uncertain is never written to again.
            retryable = (not minimal
                         and writer.state is WriterState.READY
                         and writer.liquidation_outcome is None)
            if not retryable:
                raise
            return writer.append_liquidation_outcome_at_next_seq(
                _minimal_ambiguous(attempt, exc_name, observed_at))


# ---------------------------------------------------------------------------
# Conversion (pure)
# ---------------------------------------------------------------------------

def _evidence(exc_name: Optional[str]) -> Optional[LiquidationEvidence]:
    if exc_name is None:
        return None
    return LiquidationEvidence(exception_type=exc_name)


def _base_fields(attempt: LiquidationPreparedRecord) -> dict:
    return dict(journal_schema=JOURNAL_SCHEMA, attempt_id=attempt.attempt_id,
                prepared_seq=attempt.seq,
                source_trip_key=attempt.source_trip_key,
                trip_record_seq=attempt.trip_record_seq,
                status=attempt.status,
                account_fingerprint=attempt.account_fingerprint,
                mode=attempt.mode, seq=SEQ_UNASSIGNED)


def _minimal_ambiguous(attempt: LiquidationPreparedRecord,
                       exc_name: Optional[str],
                       observed_at: _datetime.datetime
                       ) -> LiquidationOutcomeRecord:
    evidence = _evidence(exc_name)
    record = LiquidationOutcomeRecord(
        outcome=LiquidationOutcomeState.AMBIGUOUS, observations=(),
        evidence=evidence, observed_at=observed_at, **_base_fields(attempt))
    try:
        serialize_liquidation_outcome(record._replace(seq=_PREFLIGHT_SEQ))
    except JournalRecordError:
        # An exception class name that is not a dotted identifier cannot be
        # recorded; the bare AMBIGUOUS is still faithful to what is known.
        record = record._replace(evidence=None)
    return record


def _convert(entry: Any) -> LiquidationPositionObservation:
    """One parser result -> one observation. Raises on anything unusual."""
    result = LiquidationPositionResult(entry.outcome.value)
    reason = entry.reason
    return LiquidationPositionObservation(
        result=result, symbol=entry.symbol, http_status=entry.http_status,
        order_id=entry.order_id, failure_code=entry.failure_code,
        reason=(None if reason is None else LiquidationMalformation(reason)))


def _faithful_outcome(attempt: LiquidationPreparedRecord, results: Any,
                      exc_name: Optional[str],
                      observed_at: _datetime.datetime
                      ) -> Optional[LiquidationOutcomeRecord]:
    """The ACKNOWLEDGED record the answer supports, or None (-> AMBIGUOUS)."""
    if exc_name is not None:
        return None
    if type(results) is not tuple:
        return None
    if len(results) > MAX_LIQUIDATION_OBSERVATIONS:
        return None
    try:
        observations: Tuple[LiquidationPositionObservation, ...] = tuple(
            _convert(entry) for entry in results)
        record = LiquidationOutcomeRecord(
            outcome=LiquidationOutcomeState.ACKNOWLEDGED,
            observations=observations, evidence=None,
            observed_at=observed_at, **_base_fields(attempt))
        serialize_liquidation_outcome(record._replace(seq=_PREFLIGHT_SEQ))
        return record
    except Exception:
        return None


def _frames(record: LiquidationOutcomeRecord) -> bool:
    """Would this record frame at the placeholder sequence? A heuristic."""
    try:
        frame_record(serialize_liquidation_outcome(
            record._replace(seq=_PREFLIGHT_SEQ)))
        return True
    except (MutationJournalError, JournalRecordError):
        return False
