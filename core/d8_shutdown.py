"""
d8_shutdown.py

Full D8: the once-per-process shutdown cancellation pass (REV4).

WHAT THIS OWNS. The coordinator that admits at most one D8 attempt per
journal-selected target, the pre-armed append gate every D8 append goes
through, the conservative send latch, the one-shot admission tokens, the
boundary sequence B1..B21 for one target, and the process-epoch append used
at startup step 7a.

WHAT THIS DOES NOT OWN. No broker client: the executor hands the boundary a
`lookup` and a `mutate` callable and owns the lease, the sentinel, revocation
and re-raise (F-2). No legacy cancel boundary and no cancel permit registry:
D8 debt never enters the legacy cancellation states. No discharge, adoption,
authority restoration or startup relaxation exists anywhere here: every
durable `d8_cancel_prepared_v1` blocks restart forever.

CONTAINMENT IS LIFECYCLE-SCOPED, NOT GLOBAL LEASE BLOCKING (R-30).
"""
from __future__ import annotations

import contextlib
import datetime as _datetime
import threading
import time
import uuid
from enum import Enum
from typing import Callable, NamedTuple, Optional, Tuple

# CAPABILITY-NEUTRAL CANCELLATION HELPERS ONLY. The lookup RESULT types the
# executor's exact read already returns, the definitive-rejection status
# set, and three pure, non-raising diagnostic extractors. Nothing here can
# construct, call or route to the legacy `CancelBoundary`, the
# `CancelPermitRegistry` or the cancellation reconciler, and D8 neither
# raises nor catches the legacy boundary's error type: D8 contract
# failures are `D8BoundaryError`. Pinned by `test_d8_cancel_helper_separation`.
from core.cancel_boundary import (
    CANCEL_REJECTED_STATUSES,
    CancelTargetDisposition,
    CancelTargetLookup,
    _broker_code,
    _http_status,
    _note,
)
from core.mutation_authority import MutationAuthorityState, MutationHaltError
from core.mutation_journal import (
    D8SnapshotRefused,
    JournalDurabilityError,
    JournalInputTypeError,
    JournalPoisonedError,
    MutationJournalError,
    WriterState,
    d8_target_set_digest,
)
from core.mutation_lease import MutationLeaseError
from core.mutation_journal_record import (
    JOURNAL_SCHEMA,
    D8CancelPreparedRecord,
    D8CancelState,
    D8CancelTransitionRecord,
    D8CloseReason,
    D8CloseResult,
    D8Inventory,
    D8NotRunReason,
    D8PassClosedRecord,
    D8PassNotRunRecord,
    D8PassOpenedRecord,
    D8SkipDisposition,
    D8Target,
    D8TargetAdmittedRecord,
    D8TargetSkipRecord,
    JournalRecordError,
    Observation,
    ProcessEpochOpenedRecord,
    D8_COMPLETE_SKIPS,
    D8_MAX_TARGETS,
    d8_epochs_without_activity,
)

__all__ = [
    "D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS",
    "REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE",
    "CONTAINMENT_CLASS",
    "REVOCATION_CONFIRMED",
    "REVOCATION_NOT_REQUIRED",
    "EpochState",
    "EpochStateError",
    "D8PassState",
    "D8PassPhase",
    "D8AppendGate",
    "D8AppendClass",
    "D8AdmissionReason",
    "D8AdmissionError",
    "D8PassBusyError",
    "D8SendUnresolvedError",
    "D8Inventory",
    "D8Target",
    "D8AttemptOutcome",
    "D8PassLifecycle",
    "D8ShutdownCoordinator",
    "D8CancelBoundary",
    "InertShutdownHandle",
    "append_process_epoch",
    "D8NotRunReason",
    "D8SkipDisposition",
    "D8CloseReason",
    "D8CloseResult",
    "D8CancelState",
    "D8_MAX_TARGETS",
    "d8_epochs_without_activity",
    "selection_refusal_reason",
    "attempt_stop",
    "is_pass_abort",
    "D8NotRunWrite",
    "R34_NO_DELETE_SENT",
    "R34_DELETE_ENTRY_UNKNOWN",
    "R34_MAY_HAVE_BEEN_SENT",
    "R34_SENT_OUTCOME_UNRECORDED",
    "R34_JOURNAL_UNCERTAIN_NO_PASS",
    "R34_EPOCH_NO_ACTIVITY",
    "attempt_statement",
    "not_run_outcome",
    "pass_abort_detail",
    "pass_failure_outcome",
    "pass_close_outcome",
    "D8PassStage",
    "D8PassAppendFact",
    "U3_JOURNAL_UNCERTAIN",
    "D8_SELECTION_FAILED_BEFORE_OPENING",
    "D8_OPENING_REFUSED_BEFORE_WRITE",
    "D8_PASS_ENDED_BEFORE_CLOSE",
    "D8_CLOSE_REFUSED_BEFORE_WRITE",
    "D8_OUTCOME_NOT_CLASSIFIED",
    "d8_complete_qualifies",
]

#: F-1 (owner-approved): ONE bounded diagnostic lock wait per pass, outside
#: the cooperative budget. A timeout means UNKNOWN; never a retry loop.
D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS: float = 1.0
if not (0.0 < D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS < float("inf")):
    raise RuntimeError("D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS must be finite >0")

#: C-5 R-12 (trusted constant).
REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE = (
    "the process epoch could not be durably recorded at startup; mutation "
    "was not enabled and no protected mutation may be made by this process")

#: C-5 R-30, on every D8 report.
CONTAINMENT_CLASS = "lifecycle-scoped (not global lease blocking)"

REVOCATION_NOT_REQUIRED = "not required"
REVOCATION_CONFIRMED = "confirmed"
_REVOCATION_NOT_CONFIRMED = "revocation not confirmed"


class EpochState(Enum):
    """Runtime epoch state (L9). One-way; FAILED is terminal."""

    NOT_OPENED = "not_opened"
    OPENING = "opening"
    OPENED = "opened"
    FAILED = "failed"


class EpochStateError(RuntimeError):
    """A second `open_process_epoch`, or one after FAILED."""


class D8PassState(Enum):
    """`D8PassLifecycle` state (Gate A §6.2)."""

    IDLE = "idle"
    RUNNING = "running"
    FINISHED = "finished"


class D8PassPhase(Enum):
    """Orchestrator pass state machine (C-5 R-14/R-15). No P2."""

    P0_NOT_REQUESTED = "P0 NOT_REQUESTED"
    P1_DEFERRED_WORKER = "P1 DEFERRED_WORKER"
    P3_RUNNING = "P3 RUNNING"
    P4_FINISHED = "P4 FINISHED"
    P5_NOT_RUN = "P5 NOT_RUN"
    P6_NOT_APPLICABLE = "P6 NOT_APPLICABLE"
    P7_ABORTED = "P7 ABORTED"


class D8AppendGate(Enum):
    """C-5 R-28 (DR-19). OPEN only after a commit or a completed
    REFUSED_BEFORE_WRITE; never reopened from UNCERTAIN/UNAVAILABLE."""

    OPEN = "open"
    IN_FLIGHT = "in_flight"
    UNCERTAIN = "uncertain"
    UNAVAILABLE = "unavailable"


class D8AppendClass(Enum):
    """C-5 R-27. Classification only; never a broker claim."""

    NOT_ATTEMPTED = "NOT_ATTEMPTED"
    REFUSED_BEFORE_WRITE = "REFUSED_BEFORE_WRITE"
    REFUSED_CLOSED = "REFUSED_CLOSED"
    PRIOR_APPEND_UNCERTAIN = "PRIOR_APPEND_UNCERTAIN"
    DURABILITY_UNKNOWN = "DURABILITY_UNKNOWN"


_GATE_AFTER = {
    D8AppendClass.REFUSED_BEFORE_WRITE: D8AppendGate.OPEN,
    D8AppendClass.REFUSED_CLOSED: D8AppendGate.UNAVAILABLE,
    D8AppendClass.PRIOR_APPEND_UNCERTAIN: D8AppendGate.UNCERTAIN,
    D8AppendClass.DURABILITY_UNKNOWN: D8AppendGate.UNCERTAIN,
}


class D8AdmissionReason(Enum):
    """C-5 R-10: exactly six reasons."""

    PASS_ALREADY_RUN = "PASS_ALREADY_RUN"
    RUNTIME_CLOSED = "RUNTIME_CLOSED"
    NO_RUNNING_PASS = "NO_RUNNING_PASS"
    SEND_UNRESOLVED = "SEND_UNRESOLVED"
    EPOCH_NOT_OPENED = "EPOCH_NOT_OPENED"
    LEASE_FOREIGN = "LEASE_FOREIGN"


class D8PassStage(Enum):
    """Where the 4c pass driver was when it stopped. Explicit control flow
    (set by the driver immediately before each step); in-memory only."""

    BEFORE_SELECTION = "before_selection"   # pass scope entered
    SELECTION = "selection"                 # selection lease requested
    OPENING = "opening"                     # open_pass called
    OPENED = "opened"                       # open_pass returned a handle


class D8PassAppendFact(Enum):
    """In-memory fact about ONE pass-level append (opened / closed), taken
    when that append returns or fails. R-28: after a failed append the gate
    is OPEN only after a completed REFUSED_BEFORE_WRITE, which proves that
    nothing was written; every other failure (and a suppressed append)
    leaves the gate not OPEN. Never a broker claim; never persisted."""

    WRITTEN = "written"
    REFUSED_BEFORE_WRITE = "refused_before_write"
    GATE_NOT_OPEN = "gate_not_open"


def _failed_append_fact(gate: "D8AppendGate") -> D8PassAppendFact:
    if gate is D8AppendGate.OPEN:
        return D8PassAppendFact.REFUSED_BEFORE_WRITE
    return D8PassAppendFact.GATE_NOT_OPEN


class D8NotRunWrite(Enum):
    """What `record_not_run` did. In-memory only; never persisted."""

    WRITTEN = "written"
    EPOCH_ABSENT = "epoch_absent"
    SUPPRESSED = "suppressed"
    FAILED = "failed"


class D8AdmissionError(RuntimeError):
    """A pass/attempt admission refusal. Nothing written by the refusal."""

    def __init__(self, reason: D8AdmissionReason) -> None:
        super().__init__("D8 admission refused: %s" % reason.value)
        self.reason = reason
        #: R-23: every admission refusal maps to the existing member.
        self.disposition = D8SkipDisposition.NOT_ADMITTED_PASS_TERMINATED


class D8PassBusyError(RuntimeError):
    """Runtime close refused: a D8 pass scope is active or leaked. Nothing
    was closed (R-09)."""


class D8SendUnresolvedError(RuntimeError):
    """Runtime close refused: the C-2 send latch is armed. Nothing was
    closed; never retried (R-09, DR-17)."""


# -- PRIVATE (U-5): never in __all__, never persisted, never in reports ---

class D8AppendSuppressed(RuntimeError):
    """A D8 append was not attempted: the append gate is not OPEN."""


class D8BoundaryError(RuntimeError):
    """A D8 boundary invariant failed (contradiction / unrecognised)."""


# `D8SnapshotRefused` (private) is raised by the WRITER and imported above;
# it is re-used here unchanged so every caller sees one refusal type.


class _D8BudgetExpired(Exception):
    """X-1: the ORIGINAL shared deadline was reached before admission."""


class _DeleteSentinel:
    """Pre-created: `entered` is set by `mutate` immediately before the one
    DELETE. A plain slot store; nothing above it in `mutate`."""
    __slots__ = ("entered",)

    def __init__(self) -> None:
        self.entered = False


class D8AttemptOutcome(NamedTuple):
    """What one attempt did. `state` describes the DELETE, never the target."""

    kind: str                                   # "MUTATED" | "SKIPPED"
    state: Optional[D8CancelState] = None
    recorded: bool = False
    exception_type: Optional[str] = None
    disposition: Optional[D8SkipDisposition] = None


class InertShutdownHandle:
    """Identity of one opened pass. Grants nothing by itself."""
    __slots__ = ("operation_id", "targets", "by_broker_id", "digest",
                 "process_epoch", "_owner")

    def __reduce__(self):  # pragma: no cover - deliberate refusal
        raise TypeError("a D8 pass handle cannot be pickled")


class _Token:
    """One-shot admission token: ISSUED -> PREPARED_BOUND -> CONSUMED |
    EXPIRED. Minted only by the coordinator at the grant."""
    __slots__ = ("owner", "target", "attempt_id", "state", "thread_ident",
                 "lease", "sentinel")

    def __reduce__(self):  # pragma: no cover - deliberate refusal
        raise TypeError("a D8 admission token cannot be pickled")


_ISSUED, _BOUND, _CONSUMED, _EXPIRED = ("issued", "prepared_bound",
                                         "consumed", "expired")


def _utcnow() -> _datetime.datetime:
    return _datetime.datetime.now(_datetime.timezone.utc)


def _is_r_class(exc: BaseException) -> bool:
    if isinstance(exc, (JournalPoisonedError, JournalDurabilityError)):
        return False
    return isinstance(exc, (JournalInputTypeError, JournalRecordError,
                            MutationJournalError))


class D8PassLifecycle:
    """IDLE -> RUNNING -> FINISHED under the coordinator lock (L5). A leaked
    scope makes `close_admission` refuse forever (fail-closed)."""

    __slots__ = ("_lock", "_state", "_admitting", "_active")

    def __init__(self, lock) -> None:
        self._lock = lock
        self._state = D8PassState.IDLE
        self._admitting = True
        self._active = set()

    @property
    def state(self) -> D8PassState:
        with self._lock:
            return self._state

    @contextlib.contextmanager
    def pass_scope(self):
        token = object()
        with self._lock:
            if not self._admitting:
                raise D8AdmissionError(D8AdmissionReason.RUNTIME_CLOSED)
            if self._state is not D8PassState.IDLE:
                raise D8AdmissionError(D8AdmissionReason.PASS_ALREADY_RUN)
            self._state = D8PassState.RUNNING
            self._active.add(token)
        try:
            yield
        finally:
            with self._lock:
                self._active.discard(token)
                self._state = D8PassState.FINISHED

    def close_admission(self) -> None:
        with self._lock:
            self._admitting = False
            if self._active:
                raise D8PassBusyError(
                    "a D8 pass scope is active or leaked; nothing was closed")


class D8ShutdownCoordinator:
    """
    One per runtime with authority. Lock L5 is never held across I/O and is
    never held while taking the writer lock (L5 <-> L7 never nest).
    """

    __slots__ = (
        "_lock", "_writer", "_lease_manager", "_epoch_opened", "_clock",
        "_wall_clock", "_append_gate", "_diag_reads_left", "_send_unresolved",
        "_delete_entered", "_delete_sentinel", "_revocation", "_lifecycle",
        "_closed", "_deadline", "_selection_admitted", "_admitted",
        "_tokens", "_handle", "_last_append_class", "_failures",
        "_consumed_targets", "_mint_key", "_events", "_release_failed",
        "_recorded_outcomes", "_cleared_attempts", "_open_append",
        "_close_append")

    def __init__(self, *, session, lease_manager,
                 epoch_opened: Callable[[], bool],
                 clock: Callable[[], float] = time.monotonic,
                 wall_clock: Callable[[], _datetime.datetime] = _utcnow
                 ) -> None:
        self._lock = threading.Lock()                        # L5
        self._writer = session.writer
        self._lease_manager = lease_manager
        self._epoch_opened = epoch_opened
        self._clock = clock
        self._wall_clock = wall_clock
        self._append_gate = D8AppendGate.OPEN
        self._diag_reads_left = 1
        self._send_unresolved = False
        self._delete_entered = False
        self._delete_sentinel = None
        self._revocation = REVOCATION_NOT_REQUIRED
        self._lifecycle = D8PassLifecycle(self._lock)
        self._closed = False
        self._deadline = None
        self._selection_admitted = False
        self._admitted = set()
        self._tokens = []
        self._handle = None
        self._last_append_class = None
        self._failures = []
        self._consumed_targets = set()
        self._mint_key = object()
        self._events = []
        self._release_failed = False
        #: attempt_id -> D8CancelState of its DURABLY appended transition.
        self._recorded_outcomes = {}
        #: attempt_ids whose latch was cleared on a durable ACK/REJECTED.
        self._cleared_attempts = set()
        #: D8PassAppendFact of this pass's opened / closed append; None
        #: while that append has not been reached.
        self._open_append = None
        self._close_append = None

    # -- deadline (U-2: the ORIGINAL shared shutdown deadline) ------------

    def remaining(self) -> float:
        deadline = self._deadline
        if deadline is None:
            return 0.0
        return max(0.0, deadline - self._clock())

    # -- pass scope and runtime close -------------------------------------

    @contextlib.contextmanager
    def pass_scope(self, *, deadline: float):
        """The pass scope. Binds the shared deadline ONCE (never reset)."""
        with self._lifecycle.pass_scope():
            with self._lock:
                if self._deadline is None:
                    self._deadline = float(deadline)
            yield

    def close_admission(self) -> None:
        """Called by `MutationRuntime.close()`. Raises with nothing closed."""
        self._lifecycle.close_admission()
        if self._send_unresolved is not False:
            raise D8SendUnresolvedError(
                "a D8 cancellation outcome is unresolved; nothing was closed")

    def close(self) -> None:
        """After a successful close_admission: expire every unspent token."""
        with self._lock:
            self._closed = True
            for token in self._tokens:
                if token.state in (_ISSUED, _BOUND):
                    token.state = _EXPIRED

    # -- the pre-armed append gate (Gate C §2.2) --------------------------

    def _d8_append(self, fn, *args, **kwargs):
        if self._append_gate is not D8AppendGate.OPEN:                # A1
            raise D8AppendSuppressed(self._append_gate.value)          # A2
        self._append_gate = D8AppendGate.IN_FLIGHT                     # A3
        try:                                                           # A4
            result = fn(*args, **kwargs)                               # A5
        except BaseException as exc:                                   # A6
            cls = self._classify_append_failure(exc)                   # A7
            self._append_gate = _GATE_AFTER[cls]                       # A8
            self._last_append_class = cls                              # A9
            self._note_failure(cls, exc)
            raise                                                      # A10
        self._append_gate = D8AppendGate.OPEN                          # A11
        if type(result) is D8CancelTransitionRecord:     # durable outcome
            self._recorded_outcomes[result.attempt_id] = result.state
        return result                                                  # A12

    def _classify_append_failure(self, exc: BaseException) -> D8AppendClass:
        if isinstance(exc, JournalPoisonedError):
            return D8AppendClass.PRIOR_APPEND_UNCERTAIN
        if not _is_r_class(exc):
            return D8AppendClass.DURABILITY_UNKNOWN
        if self._diag_reads_left != 1:
            return D8AppendClass.DURABILITY_UNKNOWN
        self._diag_reads_left = 0                       # consumed BEFORE read
        try:
            state = self._writer.try_read_state(
                timeout=D8_DIAGNOSTIC_READ_TIMEOUT_SECONDS)
        except Exception:
            return D8AppendClass.DURABILITY_UNKNOWN
        if state is WriterState.READY:
            return D8AppendClass.REFUSED_BEFORE_WRITE
        if state is WriterState.CLOSED:
            return D8AppendClass.REFUSED_CLOSED
        return D8AppendClass.DURABILITY_UNKNOWN

    def _note_failure(self, cls: D8AppendClass, exc: BaseException) -> None:
        try:
            self._failures.append((cls.value, type(exc).__name__))
        except BaseException:                             # noqa: BLE001
            pass

    def _record(self, fn, record) -> bool:
        """Best-effort record through the gate. False if not written."""
        try:
            self._d8_append(fn, record)
            return True
        except D8AppendSuppressed:
            return False
        except Exception:
            return False

    # -- selection (site 5; contract REV4 §1.1) ---------------------------

    def _owns_current_lease(self, lease) -> bool:
        """
        The lease manager's own exact-type, lock-protected validation. No
        manager private state is read here. Evaluated BEFORE L5 is taken:
        the answer is stable for the calling thread while it is inside its
        own lease body (only that thread's exit clears ownership), so L5
        never nests the manager's leaf lock.
        """
        return self._lease_manager.lease_matches(lease=lease) is True

    def require_selection_admissible(self, *, lease) -> None:
        owned = self._owns_current_lease(lease)                        # pre-L5
        with self._lock:
            if self._closed:                                           # 1
                raise D8AdmissionError(D8AdmissionReason.RUNTIME_CLOSED)
            if self._lifecycle._state is not D8PassState.RUNNING:      # 2
                raise D8AdmissionError(D8AdmissionReason.NO_RUNNING_PASS)
            if self._selection_admitted:                               # 3
                raise D8AdmissionError(D8AdmissionReason.PASS_ALREADY_RUN)
            if not self._epoch_opened():                               # 4
                raise D8AdmissionError(D8AdmissionReason.EPOCH_NOT_OPENED)
            if not owned:                                              # 5
                raise D8AdmissionError(D8AdmissionReason.LEASE_FOREIGN)
            if self._send_unresolved:                                  # 6
                raise D8AdmissionError(D8AdmissionReason.SEND_UNRESOLVED)
            if self._append_gate is not D8AppendGate.OPEN:             # 7
                raise D8AppendSuppressed(self._append_gate.value)
            self._lease_manager.authority.require_allowed()            # 8
            if not (self._clock() < self._deadline):                   # 9 C-1
                raise _D8BudgetExpired()
            self._selection_admitted = True                            # 10

    def selection_snapshot(self) -> D8Inventory:
        """Journal-only. The WRITER raises private D8SnapshotRefused (no
        record); it is propagated unchanged, never re-wrapped."""
        return self._writer.d8_inventory_snapshot()

    def _epoch_of(self, inventory: D8Inventory):
        return inventory.epoch

    def epoch_is_opened(self) -> bool:
        """Diagnostic: has this process's epoch been opened (7a)?"""
        return bool(self._epoch_opened())

    def record_not_run(self, reason: D8NotRunReason) -> "D8NotRunWrite":
        """
        Healthy-writer not-run record through the append gate. The epoch is
        bound by the WRITER under its lock (no coordinator epoch read):

        WRITTEN         durably recorded;
        EPOCH_ABSENT    this process opened no epoch; nothing written
                        (R-20, in-memory only) -- never journal uncertainty;
        SUPPRESSED      the gate was not OPEN; nothing attempted;
        FAILED          attempted and refused/failed; the gate state says
                        whether durability is known (see `append_gate`).
        """
        try:
            written = self._d8_append(
                self._writer.append_d8_pass_not_run_at_next_seq,
                operation_id=str(uuid.uuid4()), reason=reason,
                recorded_at=self._wall_clock())
        except D8AppendSuppressed:
            return D8NotRunWrite.SUPPRESSED
        except Exception:
            return D8NotRunWrite.FAILED
        if written is None:
            return D8NotRunWrite.EPOCH_ABSENT
        return D8NotRunWrite.WRITTEN

    @property
    def append_gate(self) -> "D8AppendGate":
        """Diagnostic: the pre-armed append gate's current state."""
        return self._append_gate

    @property
    def opening_append(self) -> Optional["D8PassAppendFact"]:
        """The pass-opened append's fact; None if it was never reached."""
        return self._open_append

    @property
    def close_append(self) -> Optional["D8PassAppendFact"]:
        """The pass-closed append's fact; None if it was never reached."""
        return self._close_append

    def open_pass(self, inventory: D8Inventory, *,
                  budget_seconds: float) -> InertShutdownHandle:
        """Append `d8_pass_opened_v1` (freezes the set). Raises on failure."""
        targets = tuple(t.broker_order_id for t in inventory.targets)
        if not 1 <= len(targets) <= D8_MAX_TARGETS:
            raise D8BoundaryError("target set out of range")
        epoch = inventory.epoch
        operation_id = str(uuid.uuid4())
        digest = d8_target_set_digest(
            operation_id=operation_id, process_epoch=epoch.process_epoch,
            account_fingerprint=epoch.account_fingerprint, mode=epoch.mode,
            targets=targets)
        record = D8PassOpenedRecord(
            journal_schema=JOURNAL_SCHEMA, seq=1,
            process_epoch=epoch.process_epoch, operation_id=operation_id,
            account_fingerprint=epoch.account_fingerprint, mode=epoch.mode,
            epoch_seq=epoch.seq, target_set=targets,
            target_set_digest=digest,
            excluded_count=len(inventory.excluded),
            budget_seconds=float(budget_seconds),
            opened_at=self._wall_clock())
        try:
            self._d8_append(self._writer.append_d8_pass_opened_at_next_seq,
                            record)
        except BaseException:
            self._open_append = _failed_append_fact(self._append_gate)
            raise
        self._open_append = D8PassAppendFact.WRITTEN
        handle = InertShutdownHandle()
        handle.operation_id = operation_id
        handle.targets = targets
        handle.by_broker_id = {t.broker_order_id: t for t in inventory.targets}
        handle.digest = digest
        handle.process_epoch = epoch.process_epoch
        handle._owner = self
        with self._lock:
            self._handle = handle
        return handle

    # -- per-target attempt admission (site 4; contract REV4 §1.3/§2.1a) --

    def precheck(self, handle, target: str) -> None:
        with self._lock:
            if self._lifecycle._state is not D8PassState.RUNNING \
                    or handle is not self._handle \
                    or target not in handle.targets:
                raise D8AdmissionError(D8AdmissionReason.NO_RUNNING_PASS)
            if self._append_gate is not D8AppendGate.OPEN:
                raise D8AppendSuppressed(self._append_gate.value)
            if self._send_unresolved:
                raise D8AdmissionError(D8AdmissionReason.SEND_UNRESOLVED)
            if target in self._admitted:
                raise D8AdmissionError(D8AdmissionReason.PASS_ALREADY_RUN)
            if not (self._clock() < self._deadline):
                raise _D8BudgetExpired()

    def new_delete_sentinel(self) -> _DeleteSentinel:
        sentinel = _DeleteSentinel()
        self._delete_sentinel = sentinel
        return sentinel

    def _grant_locked(self, handle, target: str) -> _Token:
        self._lease_manager.authority.require_allowed()              # L_A
        self._admitted.add(target)
        token = _Token()
        token.owner = self._mint_key
        token.target = target
        token.attempt_id = str(uuid.uuid4())
        token.state = _ISSUED
        token.thread_ident = threading.get_ident()
        token.lease = None
        token.sentinel = self._delete_sentinel   # this attempt's sentinel
        self._tokens.append(token)
        return token

    @contextlib.contextmanager
    def admit(self, handle, target: str, *, lease):
        owned = self._owns_current_lease(lease)                        # pre-L5
        with self._lock:                                               # L5
            if self._closed:
                raise D8AdmissionError(D8AdmissionReason.RUNTIME_CLOSED)
            if self._lifecycle._state is not D8PassState.RUNNING \
                    or handle is not self._handle \
                    or target not in handle.targets \
                    or target in self._admitted:
                raise D8AdmissionError(D8AdmissionReason.NO_RUNNING_PASS)
            if not owned:
                raise D8AdmissionError(D8AdmissionReason.LEASE_FOREIGN)
            if self._send_unresolved:
                raise D8AdmissionError(D8AdmissionReason.SEND_UNRESOLVED)
            if self._append_gate is not D8AppendGate.OPEN:
                raise D8AppendSuppressed(self._append_gate.value)
            if not (self._clock() < self._deadline):                   # X-2
                raise _D8BudgetExpired()
            token = self._grant_locked(handle, target)                 # GRANT
            token.lease = lease
        try:
            yield token
        finally:
            with self._lock:
                if token.state in (_ISSUED, _BOUND):
                    token.state = _EXPIRED

    def _token_lease_owned(self, token) -> bool:
        """Pre-L5 lease check for a token (exact type first; a forged
        object is never asked for its lease)."""
        if type(token) is not _Token \
                or getattr(token, "owner", None) is not self._mint_key:
            return False                  # forged: refused under L5 below
        return self._owns_current_lease(getattr(token, "lease", None))

    def _require_token_locked(self, token, owned: bool) -> None:
        if type(token) is not _Token \
                or getattr(token, "owner", None) is not self._mint_key:
            raise D8BoundaryError("foreign or forged D8 token")
        if token.thread_ident != threading.get_ident() or not owned:
            raise D8AdmissionError(D8AdmissionReason.LEASE_FOREIGN)

    def bind_prepared(self, token, prepared: D8CancelPreparedRecord) -> None:
        owned = self._token_lease_owned(token)                         # pre-L5
        with self._lock:
            self._require_token_locked(token, owned)
            if token.state != _ISSUED:
                raise D8BoundaryError("token is not ISSUED")
            if prepared.attempt_id != token.attempt_id \
                    or prepared.target_broker_order_id != token.target:
                raise D8BoundaryError("PREPARED does not match the token")
            token.state = _BOUND

    def consume_prepared_token(self, token) -> str:
        owned = self._token_lease_owned(token)                         # pre-L5
        with self._lock:
            self._require_token_locked(token, owned)
            if token.state != _BOUND:
                raise D8BoundaryError("consume requires PREPARED_BOUND")
            token.state = _CONSUMED
            self._consumed_targets.add(token.target)
            return token.target

    # -- coordinator-owned latch / revocation transitions ------------------
    #
    # The ONLY writers of `_send_unresolved` and `_revocation` after
    # construction. Each: ownership checked BEFORE L5 (leaf lease lock never
    # nests under L5), then validation and a single store under L5.
    # One-way: the latch arms False->True; it clears True->False only on a
    # durable-record proof; revocation moves NOT_REQUIRED->CONFIRMED only.
    # Interruption: validation precedes the single store, so an interrupt
    # leaves the previous (conservative) value.

    def _require_running_locked(self) -> None:
        if self._closed or self._lifecycle._state is not D8PassState.RUNNING:
            raise D8AdmissionError(D8AdmissionReason.NO_RUNNING_PASS)

    def arm_send_unresolved(self, token) -> None:
        """C-2: arm the send latch for an ISSUED or PREPARED_BOUND token of
        THIS pass, on its owning thread and lease. Raises (before any send)
        otherwise. Idempotent once armed; never disarms."""
        owned = self._token_lease_owned(token)                         # pre-L5
        with self._lock:
            self._require_running_locked()
            self._require_token_locked(token, owned)
            if token.state not in (_ISSUED, _BOUND):
                raise D8BoundaryError("latch armed with a spent token")
            self._send_unresolved = True

    def clear_send_unresolved_after_durable_skip(self, token, record) -> None:
        """Clear the latch after a DURABLE `d8_target_skip_v1` for the
        token's target, written BEFORE any DELETE (token never consumed)."""
        owned = self._token_lease_owned(token)                         # pre-L5
        with self._lock:
            self._require_running_locked()
            self._require_token_locked(token, owned)
            handle = self._handle
            if token.state is not _ISSUED \
                    or type(record) is not D8TargetSkipRecord \
                    or handle is None \
                    or record.operation_id != handle.operation_id \
                    or record.target_broker_order_id != token.target \
                    or not (type(record.seq) is int and record.seq > 0):
                raise D8BoundaryError("no durable pre-send skip proof")
            self._send_unresolved = False

    def clear_send_unresolved_after_durable_outcome(self, token,
                                                    record) -> None:
        """Clear the latch after a DURABLE ACKNOWLEDGED or REJECTED
        transition for THIS consumed attempt. AMBIGUOUS never clears."""
        owned = self._token_lease_owned(token)                         # pre-L5
        with self._lock:
            self._require_running_locked()
            self._require_token_locked(token, owned)
            sentinel = self._delete_sentinel
            if token.state is not _CONSUMED \
                    or not getattr(sentinel, "entered", False) \
                    or type(record) is not D8CancelTransitionRecord \
                    or record.attempt_id != token.attempt_id \
                    or record.target_broker_order_id != token.target \
                    or record.state not in (D8CancelState.ACKNOWLEDGED,
                                            D8CancelState.REJECTED) \
                    or not (type(record.seq) is int and record.seq > 0):
                raise D8BoundaryError("no durable definitive outcome proof")
            self._send_unresolved = False
            self._cleared_attempts.add(token.attempt_id)

    def mark_revocation_confirmed(self, *, lease) -> bool:
        """Publish CONFIRMED after the executor's own `revoke()` returned.
        Requires: the caller owns `lease`, the pass is RUNNING, the DELETE
        was entered, and the authority is actually REVOKED. NEVER RAISES
        (it runs inside the executor's single exception handler and must
        not replace the original exception); on any refusal it returns
        False and the status stays derived ("revocation not confirmed"
        while the latch is armed).

        A1 (owner-approved): catches BaseException, so a KeyboardInterrupt,
        SystemExit or GeneratorExit raised DURING validation or state
        inspection is absorbed here and the caller's original exception
        keeps propagating from its own handler. HONEST LIMITS: this cannot
        stop an asynchronous exception delivered outside this method (e.g.
        in the caller's handler before or after the call); if one arrives
        after the CONFIRMED store it is absorbed and False is returned while
        the status already (accurately) reads CONFIRMED. It never clears the
        latch and never revokes or restores authority."""
        try:
            owned = self._owns_current_lease(lease)                    # pre-L5
            with self._lock:
                sentinel = self._delete_sentinel
                if not owned or self._closed \
                        or self._lifecycle._state is not D8PassState.RUNNING \
                        or not getattr(sentinel, "entered", False) \
                        or self._lease_manager.authority.state \
                        is not MutationAuthorityState.REVOKED:
                    return False
                self._revocation = REVOCATION_CONFIRMED
                return True
        except BaseException:                             # noqa: BLE001 (A1)
            return False

    # -- stop / close helpers for the pass driver --------------------------

    def is_admitted(self, target: str) -> bool:
        with self._lock:
            return target in self._admitted

    def skip_not_admitted(self, handle, targets, disposition) -> bool:
        """skip(...) for each target not admitted; False once suppressed."""
        for target in targets:
            if self.is_admitted(target):
                continue
            record = D8TargetSkipRecord(
                journal_schema=JOURNAL_SCHEMA, seq=1,
                process_epoch=handle.process_epoch,
                operation_id=handle.operation_id,
                target_broker_order_id=target, disposition=disposition,
                observed_at=self._wall_clock(), last_observation=None)
            if not self._record(self._writer.append_d8_target_skip_at_next_seq,
                                record):
                return False
        return True

    def close_pass(self, handle, result: D8CloseResult,
                   reason: D8CloseReason) -> bool:
        record = D8PassClosedRecord(
            journal_schema=JOURNAL_SCHEMA, seq=1,
            process_epoch=handle.process_epoch,
            operation_id=handle.operation_id, result=result, reason=reason,
            closed_at=self._wall_clock())
        written = self._record(self._writer.append_d8_pass_closed_at_next_seq,
                               record)
        self._close_append = (D8PassAppendFact.WRITTEN if written
                              else _failed_append_fact(self._append_gate))
        return written

    def note_lease_release_failure(self) -> None:
        """R-31 diagnostic: lease exit raised after the attempt body."""
        self._release_failed = True

    # -- report (R-29..R-34) -----------------------------------------------

    def revocation_status(self) -> str:
        """Derived only from pre-armed facts plus CONFIRMED (consolidated
        §3.3). Never 'not required' while a DELETE was entered with the
        latch armed."""
        if self._revocation == REVOCATION_CONFIRMED:
            return REVOCATION_CONFIRMED
        sentinel = self._delete_sentinel
        entered = bool(getattr(sentinel, "entered", False))
        if entered and self._send_unresolved:
            return _REVOCATION_NOT_CONFIRMED
        return REVOCATION_NOT_REQUIRED

    def report(self) -> dict:
        """In-memory diagnostics only; never a broker claim. Private error
        names never appear here."""
        sentinel = self._delete_sentinel
        return {
            "containment_class": CONTAINMENT_CLASS,
            "revocation": self.revocation_status(),
            "send_unresolved": bool(self._send_unresolved),
            "delete_entered": bool(getattr(sentinel, "entered", False)),
            "append_gate": self._append_gate.value,
            "append_failures": [c for c, _t in list(self._failures)],
            "admitted": len(self._admitted),
            "consumed": len(self._consumed_targets),
            "lease_release_failed": bool(self._release_failed),
            # R-34: one exact statement per ADMITTED attempt, derived only
            # from pre-armed facts (never from the hold name).
            "attempts": [self._attempt_report(t) for t in list(self._tokens)],
        }

    def _attempt_report(self, token) -> dict:
        attempt_id = getattr(token, "attempt_id", None)
        sentinel = getattr(token, "sentinel", None)
        return {
            "attempt_id": attempt_id,
            "target": getattr(token, "target", None),
            "statement": attempt_statement(
                consumed=getattr(token, "state", None) == _CONSUMED,
                entered=bool(getattr(sentinel, "entered", False)),
                recorded_state=self._recorded_outcomes.get(attempt_id),
                latch_cleared=attempt_id in self._cleared_attempts,
                revocation_confirmed=(self._revocation
                                      == REVOCATION_CONFIRMED)),
        }


def _classify_delete_failure(exc: BaseException):
    """Same conservative rule as the legacy boundary: only the four
    definitive statuses are REJECTED; everything else is AMBIGUOUS."""
    status = _http_status(exc)
    definitive = status is not None and status in CANCEL_REJECTED_STATUSES
    state = D8CancelState.REJECTED if definitive else D8CancelState.AMBIGUOUS
    observation = Observation(
        http_status=status, broker_code=_broker_code(exc),
        exception_type=type(exc).__name__,
        note=_note("cancellation failed with HTTP %s" % status
                   if status is not None
                   else "cancellation failed with no HTTP status"))
    return state, observation


def _canonical_uuid_text(value: object) -> bool:
    """Exact `str`, canonical lower-case uuid text. Same rule as the record
    layer and the legacy boundary; D8-local so D8 never names the legacy
    boundary's error type."""
    if isinstance(value, bool) or type(value) is not str:
        return False
    try:
        return str(uuid.UUID(value)) == value
    except (ValueError, AttributeError, TypeError):
        return False


def _require_lookup(result: object, requested: str) -> CancelTargetLookup:
    """Identical rules to the legacy boundary's lookup check; violations
    are `D8BoundaryError`."""
    if type(result) is not CancelTargetLookup:
        raise D8BoundaryError("lookup must return a CancelTargetLookup")
    if type(result.disposition) is not CancelTargetDisposition:
        raise D8BoundaryError("lookup disposition has the wrong type")
    if result.disposition in (CancelTargetDisposition.ACTIVE,
                              CancelTargetDisposition.TERMINAL):
        if result.broker_order_id is None:
            raise D8BoundaryError("an identified lookup names no order")
        if not _canonical_uuid_text(result.broker_order_id):
            raise D8BoundaryError("lookup broker_order_id is not canonical")
        if result.broker_order_id != requested:
            raise D8BoundaryError("lookup answered about another order")
    elif result.broker_order_id is not None:
        raise D8BoundaryError("an unidentified lookup names an order")
    if result.observation is not None and \
            type(result.observation) is not Observation:
        raise D8BoundaryError("lookup observation has the wrong type")
    return result


_SKIP_FOR = {
    CancelTargetDisposition.TERMINAL: D8SkipDisposition.TERMINAL,
    CancelTargetDisposition.ABSENT: D8SkipDisposition.ABSENT,
    CancelTargetDisposition.INCONCLUSIVE: D8SkipDisposition.INCONCLUSIVE,
    CancelTargetDisposition.PERMANENT_FAILURE:
        D8SkipDisposition.PERMANENT_FAILURE,
}


class D8CancelBoundary:
    """B1..B21 for ONE admitted target, inside the executor's lease. Holds
    no client: `lookup` and `mutate` are injected callables."""

    __slots__ = ("_coord",)

    def __init__(self, coord: D8ShutdownCoordinator) -> None:
        self._coord = coord

    def _skip(self, handle, target, disposition, observation):
        coord = self._coord
        return coord._d8_append(
            coord._writer.append_d8_target_skip_at_next_seq,
                         D8TargetSkipRecord(
                             journal_schema=JOURNAL_SCHEMA, seq=1,
                             process_epoch=handle.process_epoch,
                             operation_id=handle.operation_id,
                             target_broker_order_id=target,
                             disposition=disposition,
                             observed_at=coord._wall_clock(),
                             last_observation=observation))

    def _transition(self, handle, token, state, observation):
        coord = self._coord
        return coord._d8_append(
            coord._writer.append_d8_cancel_transition_at_next_seq,
            D8CancelTransitionRecord(
                journal_schema=JOURNAL_SCHEMA, seq=1,
                process_epoch=handle.process_epoch,
                operation_id=handle.operation_id,
                attempt_id=token.attempt_id,
                target_broker_order_id=token.target,
                prev_state=D8CancelState.PREPARED, state=state,
                transition_at=coord._wall_clock(),
                last_observation=observation))

    def attempt(self, *, handle, token, lookup, mutate) -> D8AttemptOutcome:
        coord = self._coord
        writer = coord._writer
        target = token.target
        owning: D8Target = handle.by_broker_id[target]
        coord._d8_append(writer.append_d8_target_admitted_at_next_seq,   # B1
                         D8TargetAdmittedRecord(
                             journal_schema=JOURNAL_SCHEMA, seq=1,
                             process_epoch=handle.process_epoch,
                             operation_id=handle.operation_id,
                             attempt_id=token.attempt_id,
                             target_broker_order_id=target,
                             target_set_digest=handle.digest,
                             admitted_at=coord._wall_clock()))
        try:
            raw = lookup(target)                                         # B2
        except Exception as exc:
            skipped = self._skip(
                handle, target, D8SkipDisposition.LOOKUP_ERROR,
                Observation(exception_type=type(exc).__name__,
                            note="exact read attempted; outcome "
                                 "unknown; no DELETE"))
            coord.clear_send_unresolved_after_durable_skip(token, skipped)
            return D8AttemptOutcome(kind="SKIPPED",
                                    disposition=D8SkipDisposition.LOOKUP_ERROR)
        try:
            found = _require_lookup(raw, target)                          # B3
        except D8BoundaryError as exc:
            self._skip(handle, target, D8SkipDisposition.LOOKUP_CONTRADICTION,
                       None)
            raise D8BoundaryError("lookup contradiction") from exc
        if found.disposition is not CancelTargetDisposition.ACTIVE:      # B4
            disposition = _SKIP_FOR[found.disposition]
            skipped = self._skip(handle, target, disposition,
                                 found.observation)
            coord.clear_send_unresolved_after_durable_skip(token, skipped)
            return D8AttemptOutcome(kind="SKIPPED", disposition=disposition)
        epoch_fp, epoch_mode = writer.fingerprint, writer.mode
        draft = D8CancelPreparedRecord(
            journal_schema=JOURNAL_SCHEMA, seq=1,
            process_epoch=handle.process_epoch,
            operation_id=handle.operation_id, attempt_id=token.attempt_id,
            account_fingerprint=epoch_fp, mode=epoch_mode,
            target_set_digest=handle.digest, target_broker_order_id=target,
            client_order_id=owning.client_order_id,
            owning_prepared_seq=owning.owning_prepared_seq,
            owning_ack_seq=owning.owning_ack_seq,
            created_at=coord._wall_clock())
        try:
            prepared = coord._d8_append(                                  # B5
                writer.append_d8_cancel_prepared_at_next_seq, draft)
        except BaseException:
            if coord._last_append_class is \
                    D8AppendClass.REFUSED_BEFORE_WRITE:
                self._skip(handle, target,
                           D8SkipDisposition.PREPARED_REFUSED_BEFORE_WRITE,
                           None)
            raise
        coord.bind_prepared(token, prepared)                              # B6
        coord.arm_send_unresolved(token)                                  # B7
        t = coord.consume_prepared_token(token)                           # B8
        try:                                                              # B9
            mutate(t)                                                     # B10
        except BaseException as exc:                                      # B11
            state, observation = _classify_delete_failure(exc)            # B12
            recorded = None
            try:
                recorded = self._transition(handle, token, state,
                                            observation)                  # B14
            except Exception:                                             # B15
                recorded = None
            if not isinstance(exc, Exception):                            # B17
                raise
            if state is D8CancelState.REJECTED and recorded is not None:
                coord.clear_send_unresolved_after_durable_outcome(
                    token, recorded)
            return D8AttemptOutcome(kind="MUTATED", state=state,          # B18
                                    recorded=recorded is not None,
                                    exception_type=type(exc).__name__)
        acked = self._transition(handle, token,
                                 D8CancelState.ACKNOWLEDGED, None)        # B19
        coord.clear_send_unresolved_after_durable_outcome(token, acked)   # B20
        return D8AttemptOutcome(kind="MUTATED",                           # B21
                                state=D8CancelState.ACKNOWLEDGED,
                                recorded=True)


def append_process_epoch(session, *, process_epoch: str,
                         expected_next_seq: int,
                         wall_clock: Callable[[], _datetime.datetime] = _utcnow
                         ) -> ProcessEpochOpenedRecord:
    """
    Startup step 7a's one append, built from the session's own writer so
    the runtime never handles the writer, the account fingerprint or the
    mode. Raises on every failure; the caller sets FAILED and revokes.
    """
    writer = session.writer
    record = ProcessEpochOpenedRecord(
        journal_schema=JOURNAL_SCHEMA, seq=1, process_epoch=process_epoch,
        account_fingerprint=writer.fingerprint, mode=writer.mode,
        opened_at=wall_clock())
    return writer.append_process_epoch_opened_at_next_seq(
        record, expected_next_seq=expected_next_seq)


def d8_complete_qualifies(outcome: Optional[D8AttemptOutcome]) -> bool:
    """Does one target's outcome let the pass close `complete`?"""
    if outcome is None:
        return False
    if outcome.kind == "SKIPPED":
        return outcome.disposition in D8_COMPLETE_SKIPS
    return outcome.recorded and outcome.state in (
        D8CancelState.ACKNOWLEDGED, D8CancelState.REJECTED)


# -- refusal -> approved outcome maps (U-3, Gate B §3.3, contract REV4 §1) --
#
# The pass driver lives in the orchestrator; these maps keep the
# orchestrator free of authority, lease and record types. Each maps ONLY to
# an existing approved outcome; anything unrecognised returns None so the
# caller treats it as an ordinary exception (attempt_error / P4).

def selection_refusal_reason(exc: BaseException) -> Optional[D8NotRunReason]:
    """Selection-phase refusal -> the approved not-run reason, or None."""
    if isinstance(exc, MutationLeaseError):
        return D8NotRunReason.LEASE_UNAVAILABLE_BEFORE_SELECTION     # E-B
    if isinstance(exc, MutationHaltError):
        return D8NotRunReason.AUTHORITY_REVOKED_BEFORE_PASS          # E-C/F
    if isinstance(exc, _D8BudgetExpired):
        return D8NotRunReason.BUDGET_EXPIRED_BEFORE_SELECTION        # E-G
    return None


def attempt_stop(exc: BaseException):
    """Per-target refusal -> (skip disposition, close reason). Ordered as
    the contract orders the driver's except clauses: the budget signal
    precedes the generic attempt_error mapping."""
    if isinstance(exc, _D8BudgetExpired):
        return (D8SkipDisposition.NOT_ADMITTED_BUDGET_EXPIRED,
                D8CloseReason.BUDGET_EXPIRED)
    if isinstance(exc, MutationHaltError):
        return (D8SkipDisposition.NOT_ADMITTED_AUTHORITY_REVOKED,
                D8CloseReason.AUTHORITY_REVOKED)
    if isinstance(exc, MutationLeaseError):
        return (D8SkipDisposition.NOT_ADMITTED_LEASE_UNAVAILABLE,
                D8CloseReason.LEASE_UNAVAILABLE)
    if isinstance(exc, D8AdmissionError):
        return exc.disposition, D8CloseReason.ADMISSION_REFUSED
    return (D8SkipDisposition.NOT_ADMITTED_PASS_TERMINATED,
            D8CloseReason.ATTEMPT_ERROR)


def is_pass_abort(exc: BaseException) -> bool:
    """P7 in memory: gate not OPEN, snapshot refused, or a defensive
    admission refusal (E-D/E-E/E-H). No record is written for these."""
    return isinstance(exc, (D8AppendSuppressed, D8SnapshotRefused,
                            D8AdmissionError))


# -- operator wording: APPROVED C-5 text only (R-20, R-29..R-34) -----------
#
# R-34 members, each ONLY at its exact trigger (C-5 table rows; REV4
# failure-site table S4..S15; consolidated design 3.3; OC-1a). Statements
# are derived from pre-armed facts, never from a hold name.

R34_NO_DELETE_SENT = "no DELETE sent by this process"
R34_DELETE_ENTRY_UNKNOWN = "PREPARED; DELETE entry unknown"
R34_MAY_HAVE_BEEN_SENT = (
    "DELETE may have been sent; authority revocation not confirmed")
R34_SENT_OUTCOME_UNRECORDED = "SENT_OUTCOME_UNRECORDED"
R34_JOURNAL_UNCERTAIN_NO_PASS = "journal uncertain; no pass; replay decides"
R34_EPOCH_NO_ACTIVITY = "epoch with no D8 activity"

_NOTHING_EXAMINED = "no order examined; broker state not observed"
_IN_MEMORY = "in-memory outcome only; not persisted"

#: U-3 (D8-DECISION-ADDENDUM-U1-U8): the gate is not OPEN, so no further
#: D8 record is written and the pass is P7 ABORTED in memory.
U3_JOURNAL_UNCERTAIN = "journal uncertain; replay decides"

# Owner-approved pass-level lines (R-34 wording correction), each emitted
# ONLY when its complete trigger is proven from explicit facts.
D8_SELECTION_FAILED_BEFORE_OPENING = (
    "D8 not run: selection failed before pass opening "
    "(in-memory outcome only; not persisted)")
D8_OPENING_REFUSED_BEFORE_WRITE = (
    "D8 not run: pass opening refused before write "
    "(in-memory outcome only; not persisted)")
D8_PASS_ENDED_BEFORE_CLOSE = (
    "pass ended before close; per-attempt statements stand; replay decides")
D8_CLOSE_REFUSED_BEFORE_WRITE = (
    "pass close refused before write; per-attempt statements stand; "
    "replay decides")
#: Owner-approved residual: every unexpected end that no line above proves.
D8_OUTCOME_NOT_CLASSIFIED = "D8 outcome not classified; replay decides"


def attempt_statement(*, consumed: bool, entered: bool, recorded_state,
                      latch_cleared: bool, revocation_confirmed: bool) -> str:
    """
    The ONE R-34 statement for one admitted attempt:

    - DELETE not entered, token never consumed      -> no DELETE sent
    - DELETE not entered, token consumed (E6/X1)    -> PREPARED; entry unknown
    - DELETE entered, no durable outcome (E2/E3/E5) -> SENT_OUTCOME_UNRECORDED
    - durable ACK/REJECTED whose latch was cleared  -> the recorded state
    - DELETE entered, revocation not CONFIRMED
      (X4/X5 under OC-1a)                           -> may have been sent
    - otherwise (e.g. AMBIGUOUS, revocation CONFIRMED) -> the recorded state
    """
    if not entered:
        return R34_DELETE_ENTRY_UNKNOWN if consumed else R34_NO_DELETE_SENT
    if recorded_state is None:
        return R34_SENT_OUTCOME_UNRECORDED
    if latch_cleared and recorded_state in (D8CancelState.ACKNOWLEDGED,
                                            D8CancelState.REJECTED):
        return recorded_state.value
    if not revocation_confirmed:
        return R34_MAY_HAVE_BEEN_SENT
    return recorded_state.value


def _not_run(reason_text: str) -> str:
    """The approved family: 'D8 not run: <reason>; no order examined;
    broker state not observed'."""
    return "D8 not run: %s; %s" % (reason_text, _NOTHING_EXAMINED)


def not_run_outcome(reason: D8NotRunReason, write: D8NotRunWrite,
                    gate: D8AppendGate):
    """(phase, detail) for a not-run decision. P5 only when the record is
    durable; the journal's own state is the report's `append_gate` (R-28),
    never an added sentence."""
    if write is D8NotRunWrite.WRITTEN:
        return D8PassPhase.P5_NOT_RUN, _not_run(reason.value)
    if write is D8NotRunWrite.EPOCH_ABSENT:
        return D8PassPhase.P7_ABORTED, _not_run(
            "%s (epoch_not_opened; %s)" % (reason.value, _IN_MEMORY))
    if write is D8NotRunWrite.SUPPRESSED or gate is not D8AppendGate.OPEN:
        # U-3: suppressed (gate not OPEN) or failed with durability unknown.
        return D8PassPhase.P7_ABORTED, U3_JOURNAL_UNCERTAIN
    # FAILED with the gate back OPEN: refused before write (R-28).
    return D8PassPhase.P7_ABORTED, _not_run(reason.value)


def pass_abort_detail(exc: BaseException, *, epoch_opened: bool,
                      gate: D8AppendGate) -> str:
    """Detail for a P7 abort before any pass began (`is_pass_abort`)."""
    if not epoch_opened \
            or (isinstance(exc, D8AdmissionError)
                and exc.reason is D8AdmissionReason.EPOCH_NOT_OPENED) \
            or (isinstance(exc, D8SnapshotRefused) and exc.epoch_absent):
        return _not_run("epoch_not_opened (%s)" % _IN_MEMORY)
    if isinstance(exc, D8SnapshotRefused):
        # exact R-34 trigger: snapshot refused; no pass began.
        return R34_JOURNAL_UNCERTAIN_NO_PASS
    if gate is not D8AppendGate.OPEN or isinstance(exc, D8AppendSuppressed):
        return U3_JOURNAL_UNCERTAIN                                 # U-3
    if isinstance(exc, D8AdmissionError):
        return _not_run("admission refused: %s (%s)"
                        % (exc.reason.value, _IN_MEMORY))
    return D8_OUTCOME_NOT_CLASSIFIED


def pass_failure_outcome(exc: Exception, *, stage: D8PassStage,
                         decided: bool, epoch_opened: bool,
                         gate: D8AppendGate,
                         opening: Optional[D8PassAppendFact],
                         closing: Optional[D8PassAppendFact]):
    """
    (phase, detail) for an Exception that ended the 4c pass. Every outcome
    is P7. Each line is emitted only when its complete trigger is proven
    from explicit facts (the driver's stage, this pass's opened/closed
    append facts and the gate); nothing is inferred from an unset handle:

    - pass-abort before opening was called (and no decision) -> pass_abort_detail
    - gate not OPEN                                          -> U-3
    - a decision had already been reached                    -> not classified
    - selection lease requested, open_pass never called      -> selection failed
    - opened append refused before write (gate OPEN)         -> opening refused
    - opened append written, close never reached             -> ended before close
    - anything else                                          -> not classified
    """
    phase = D8PassPhase.P7_ABORTED
    if not decided and is_pass_abort(exc) and stage in (
            D8PassStage.BEFORE_SELECTION, D8PassStage.SELECTION):
        return phase, pass_abort_detail(exc, epoch_opened=epoch_opened,
                                        gate=gate)
    if gate is not D8AppendGate.OPEN:
        return phase, U3_JOURNAL_UNCERTAIN
    if decided:
        return phase, D8_OUTCOME_NOT_CLASSIFIED
    if stage is D8PassStage.SELECTION and opening is None:
        return phase, D8_SELECTION_FAILED_BEFORE_OPENING
    if stage is D8PassStage.OPENING \
            and opening is D8PassAppendFact.REFUSED_BEFORE_WRITE:
        return phase, D8_OPENING_REFUSED_BEFORE_WRITE
    if stage is D8PassStage.OPENED \
            and opening is D8PassAppendFact.WRITTEN and closing is None:
        return phase, D8_PASS_ENDED_BEFORE_CLOSE
    return phase, D8_OUTCOME_NOT_CLASSIFIED


def pass_close_outcome(result: D8CloseResult, reason: D8CloseReason,
                       written: bool, gate: D8AppendGate,
                       closing: Optional[D8PassAppendFact]):
    """(phase, detail) at the end of an opened pass. REV4 notation over
    approved wire values when the close is durable; otherwise U-3 when the
    gate is not OPEN, the approved refused-before-write line when THIS
    close append was refused before write, else not classified (e.g. a
    skip refused before write, so the close was never attempted)."""
    if written:
        return (D8PassPhase.P4_FINISHED,
                "closed(%s, %s)" % (result.value, reason.value))
    if gate is not D8AppendGate.OPEN:
        return D8PassPhase.P7_ABORTED, U3_JOURNAL_UNCERTAIN
    if closing is D8PassAppendFact.REFUSED_BEFORE_WRITE:
        return D8PassPhase.P7_ABORTED, D8_CLOSE_REFUSED_BEFORE_WRITE
    return D8PassPhase.P7_ABORTED, D8_OUTCOME_NOT_CLASSIFIED
