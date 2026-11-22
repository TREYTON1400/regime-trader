"""
mutation_runtime.py

The one process-local composition root for the F17 mutation-safety stack.

WHAT THIS OWNS. Exactly one thing: assembling already-reviewed primitives
around ONE already-open `JournalSession`, and deciding -- by construction,
not by caller discipline -- whether a mutation authority may exist at all.

THE INVARIANT THIS CLASS EXISTS FOR.

    A `MutationAuthority` exists IF AND ONLY IF the replay gate reported
    SAFE_TO_MUTATE for the exact session that was injected.

That is enforced structurally: the runtime classifies the session ITSELF
rather than accepting a verdict, so no caller can present a forged one; and
when reconciliation is owed it constructs no authority and therefore no
lease manager, which makes mutation admission impossible rather than merely
refused. There is no object to ask.

EXACT TYPE, AND THIS IS THE THIRD LAYER OF IT. `classify_replay_eligibility`
and `SubmissionBoundary` each independently require `type(x) is
JournalSession`, because a SUBCLASS satisfies `isinstance` while being free
to carry any origin its author chose -- a coherent `Forged(writer, CREATED,
None)` passes `validate()` and turned an unresolved journal into
SAFE_TO_MUTATE before those two boundaries were hardened. This constructor
repeats the check rather than leaning on them: a container that trusted its
collaborators to validate its own input would be relying on the order in
which it happens to call them.

WHAT THIS DOES NOT OWN, and every one of these is a later, separately
reviewed slice. Journal bootstrap -- it neither resolves a path, nor opens,
creates or resumes a journal, and `allow_create` is a question it never
sees. Account identity and paper/live mode -- both already bound into the
injected journal's own header, and re-deciding either here would be a second
policy free to drift from the first. Reconciliation. Broker transport. The
orchestrator and the order executor. Configuration and the environment.

IT ADDS NO POLICY OF ITS OWN. In particular it does not read `origin`,
`replay` or the blocking identities to form a second opinion about
eligibility: `classify_replay_eligibility` is the sole authority on that
question, and a container that re-derived the answer would be a second
implementation of the policy, free to disagree with the first after a state
model change.

UNWIRED BY DESIGN (this slice). Nothing in production imports or constructs
this; a census test pins ZERO production consumers. It is landed on its own
so the composition -- and the iff invariant above -- is settled and reviewed
before startup depends on it.
"""
from __future__ import annotations

import threading
import time
import uuid
from typing import Optional

from core.cancel_boundary import CancelBoundary
from core.d8_shutdown import (
    REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE,
    D8ShutdownCoordinator,
    EpochState,
    EpochStateError,
    append_process_epoch,
)
from core.cancel_permit import CancelPermitRegistry
from core.liquidation_boundary import (
    LiquidationBoundary,
    LiquidationLifecycleGate,
    LiquidationRuntimeBusyError,
)
from core.liquidation_permit import LiquidationAuthorizer
from core.mutation_authority import MutationAuthority
from core.mutation_journal_session import JournalSession
from core.mutation_lease import MutationLeaseManager
from core.mutation_replay_gate import (
    ReplayEligibility,
    ReplayEligibilityVerdict,
    classify_replay_eligibility,
)
from core.submission_boundary import SubmissionBoundary
from core.submission_permit import SubmissionPermitRegistry

__all__ = ["MutationRuntime"]


class MutationRuntime:
    """
    One process's assembled mutation-safety stack, or the refusal of one.

    PER INSTANCE, NEVER CLASS-LEVEL, matching every primitive it composes.
    Two runtimes built over two sessions share nothing: separate registries,
    separate boundaries, separate authorities. A module-level singleton would
    make that false in tests and, worse, would survive re-instantiation in
    production.

    ONE EPOCH, AND NO WAY TO START A SECOND. The authority and the lease
    manager are created once, in `__init__`, or never. There is no re-grant,
    no rearm, no reclassify-and-resume: once an authority is revoked, this
    process is done mutating, and recovery is a restart whose fresh replay
    either clears or does not. Adding a second epoch here would need the
    runtime to swap objects that an injected consumer may still hold.

    THE OBJECTS ARE EXPOSED READ-ONLY because later wiring needs to reach
    them, not because anything may replace them. There is deliberately no
    setter, no `grant`, no `reconcile`, and no wrapper around
    `SubmissionBoundary.submit` -- the outcome of a mutation is trading
    semantics this container does not know and must not learn.
    """

    def __init__(self, *, session: JournalSession,
                 liquidation_adapter: Optional[object] = None) -> None:
        """
        Compose the safety stack around *session*, or refuse to.

        THE ORDER IS THE SAFETY PROPERTY:

            exact-type check -> classify -> submit registry -> submit
                             boundary -> cancel registry -> cancel boundary
                             -> [authority -> lease manager] iff SAFE

        The type check is first so a substitute session never reaches the
        classifier, never becomes a boundary's journal authority, and never
        influences whether an authority is built. The authority is LAST so
        it cannot come into existence over a half-assembled stack: if any
        registry or either boundary raises, no authority was ever granted.

        BOTH BOUNDARIES ARE BUILT UNCONDITIONALLY, and the cancellation one
        carries a PAPER gate this method does not repeat. `CancelBoundary`
        refuses a LIVE journal in its own constructor, and the production
        path cannot reach one anyway -- `bootstrap_mutation_runtime` refuses
        a live client before a runtime exists. Adding a mode branch here
        would put a second, weaker copy of that rule in a place that has no
        client to ask, so the refusal is left where it already lives and is
        allowed to propagate.

        OWNERSHIP TRANSFERS ONLY ON SUCCESS. Until this method returns, the
        session belongs to the caller and is neither closed nor altered --
        a rejected subclass in particular is left exactly as it arrived. A
        constructor that tidied up after itself would be closing a resource
        its caller still owns and may still need.

        Args:
            session: An already-open `JournalSession`, obtained by the
                caller. Keyword-only, required. Never opened here.

        Raises:
            TypeError: *session* is not EXACTLY a `JournalSession`.
            MutationJournalError: the session's origin and replay disagree
                (raised by the gate's own `validate()`).
        """
        if type(session) is not JournalSession:
            raise TypeError(
                f"session must be exactly a JournalSession, got {session!r} "
                f"of type {type(session).__name__}. The runtime composes an "
                f"already-open session; it never obtains one, and a subclass "
                f"is not one -- it can carry any origin its author chose."
            )

        # THE VERDICT IS COMPUTED HERE, NOT ACCEPTED. There is deliberately
        # no `replay_verdict` parameter: a caller able to supply one could
        # supply SAFE_TO_MUTATE, and the iff invariant would become caller
        # discipline instead of a property of construction.
        verdict: ReplayEligibilityVerdict = classify_replay_eligibility(session)

        registry = SubmissionPermitRegistry()
        boundary = SubmissionBoundary(session, registry)

        # THE CANCELLATION PAIR, BUILT THE SAME WAY AND FOR THE SAME REASON.
        # One registry per runtime, and the boundary is handed THAT object
        # rather than making its own: a boundary with a private registry
        # would know nothing of the permissions this process has already
        # spent, which is the whole property a one-shot permit exists to
        # provide. The session is the one this runtime just classified, so
        # both boundaries write through the same validated writer.
        #
        # CONSTRUCTED, NOT CALLED. Nothing here reaches a venue: no permit
        # is granted or consumed, no record is appended and no lookup is
        # made. `cancel()` has no production caller in this slice.
        cancel_registry = CancelPermitRegistry()
        cancel_boundary = CancelBoundary(session, cancel_registry)

        authority: Optional[MutationAuthority] = None
        lease_manager: Optional[MutationLeaseManager] = None
        if verdict.eligibility is ReplayEligibility.SAFE_TO_MUTATE:
            # THE VERDICT IS THE EVIDENCE. It is the narrowest non-circular
            # value that actually justified the grant, and it carries no
            # session, writer or permit -- so passing it grants nothing.
            authority = MutationAuthority(evidence=verdict)
            lease_manager = MutationLeaseManager(authority=authority)

        self._session: JournalSession = session
        self._replay_verdict: ReplayEligibilityVerdict = verdict
        self._permit_registry: SubmissionPermitRegistry = registry
        self._submission_boundary: SubmissionBoundary = boundary
        self._cancel_permit_registry: CancelPermitRegistry = cancel_registry
        self._cancel_boundary: CancelBoundary = cancel_boundary
        self._mutation_authority: Optional[MutationAuthority] = authority
        self._mutation_lease_manager: Optional[MutationLeaseManager] = (
            lease_manager)
        self._liquidation_authorizer: Optional[LiquidationAuthorizer] = None
        self._closed: bool = False

        # CIRCUIT-BREAKER L2-C. Liquidation authorisation exists iff the
        # lease manager does, and it is composed from THIS runtime: it is
        # handed `self` and reads the session, authority and lease manager
        # from the fields just assigned, so no other pair can be supplied.
        # Built last, after every other object; it reaches no venue, starts
        # with its execution policy UNDECLARED (refusing everything), and
        # nothing calls it yet.
        if lease_manager is not None:
            self._liquidation_authorizer = LiquidationAuthorizer(owner=self)

        # CIRCUIT-BREAKER L2-D2B. ONE lifecycle gate, always: `close()`
        # closes its admission before releasing anything, and refuses while
        # a liquidation scope is active. The boundary exists iff authority
        # does AND the bootstrap bound an adapter; it is composed from THIS
        # runtime and that adapter only, and nothing calls it yet.
        self._liquidation_lifecycle = LiquidationLifecycleGate()

        # FULL D8. The process epoch id is minted here (pure; the
        # constructor still writes nothing) and opened only by
        # `open_process_epoch` at startup step 7a. L9 is a leaf lock.
        self._epoch_id: str = str(uuid.uuid4())
        self._epoch_lock = threading.Lock()
        self._epoch_state: EpochState = EpochState.NOT_OPENED
        # The D8 coordinator exists iff the lease manager does (authority).
        self._d8_coordinator: Optional[D8ShutdownCoordinator] = None
        if lease_manager is not None:
            self._d8_coordinator = D8ShutdownCoordinator(
                session=session, lease_manager=lease_manager,
                epoch_opened=self._epoch_is_opened)
        self._liquidation_boundary: Optional[LiquidationBoundary] = None
        if self._liquidation_authorizer is not None \
                and liquidation_adapter is not None:
            self._liquidation_boundary = LiquidationBoundary(
                owner=self, lifecycle=self._liquidation_lifecycle,
                adapter=liquidation_adapter)

    # -- composed objects, read-only -------------------------------------

    @property
    def session(self) -> JournalSession:
        """The exact session given, never a copy and never a substitute."""
        return self._session

    @property
    def replay_verdict(self) -> ReplayEligibilityVerdict:
        """
        The gate's verdict for this session, as computed at construction.

        STARTUP EVIDENCE, NOT A LIVE READ. It is not recomputed per access:
        replay state cannot change under a process that holds the journal,
        and re-asking would add a journal dependency to every property read.
        """
        return self._replay_verdict

    @property
    def permit_registry(self) -> SubmissionPermitRegistry:
        """The process's one registry for this runtime. Never re-created."""
        return self._permit_registry

    @property
    def submission_boundary(self) -> SubmissionBoundary:
        """
        The one boundary, holding this runtime's exact session and registry.

        That pairing is the reason the boundary is built here rather than by
        a caller: a boundary given a different session would write durable
        bytes through a writer this runtime never classified, and one given
        a private registry would know nothing of what the process has
        already sent.
        """
        return self._submission_boundary

    @property
    def cancel_boundary(self) -> CancelBoundary:
        """
        The one cancellation boundary, over this runtime's session.

        THE REGISTRY IS DELIBERATELY NOT EXPOSED. A caller holding the
        registry could grant itself a permit and consume it without a
        durable PREPARED record ever being written, which is precisely the
        ordering the boundary exists to enforce. Handing out the boundary
        and keeping the registry behind it is what makes that ordering a
        property of the composition rather than of caller discipline.

        CONSTRUCTED, NOT ACTIVE. Returning it grants nothing on its own: no
        production module calls `cancel()` in this slice, so the protected
        cancellation path is composed and not yet reachable.
        """
        return self._cancel_boundary

    @property
    def mutation_authority(self) -> Optional[MutationAuthority]:
        """
        This runtime's authority, or None when replay owes reconciliation.

        `None` MEANS NEVER GRANTED, not "granted and revoked". A runtime
        built over an unresolved journal has no authority object at all, so
        there is nothing for a caller to ask and nothing to mistake for a
        revoked-but-present one.
        """
        return self._mutation_authority

    @property
    def mutation_lease_manager(self) -> Optional[MutationLeaseManager]:
        """
        The lease manager over this runtime's authority, or None.

        It is `None` exactly when `mutation_authority` is: a manager cannot
        exist without an authority to ask, and its absence is what makes
        mutation admission structurally impossible rather than merely
        refused.
        """
        return self._mutation_lease_manager

    @property
    def liquidation_authorizer(self) -> Optional[LiquidationAuthorizer]:
        """
        This runtime's liquidation authorisation, or None with no authority.

        It issues a capability and single-use permits bound to this
        runtime, its lease and the journal's durably accepted trip, and
        nothing else: no broker, no record, no re-arm. Closing the runtime
        invalidates everything it issued.
        """
        return self._liquidation_authorizer

    @property
    def liquidation_boundary(self) -> Optional[LiquidationBoundary]:
        """
        This runtime's protected liquidation boundary, or None.

        None without authority, and None when no adapter was bound. There
        is deliberately no setter and no way to bind another adapter.
        """
        return self._liquidation_boundary

    # -- FULL D8: process epoch and shutdown coordinator ------------------

    @property
    def epoch_id(self) -> str:
        """This process's epoch id (canonical uuid4 text). Never reused."""
        return self._epoch_id

    @property
    def epoch_state(self) -> EpochState:
        """NOT_OPENED -> OPENING -> OPENED | FAILED. One-way (L9)."""
        with self._epoch_lock:
            return self._epoch_state

    def _epoch_is_opened(self) -> bool:
        with self._epoch_lock:
            return self._epoch_state is EpochState.OPENED

    @property
    def d8_coordinator(self) -> Optional[D8ShutdownCoordinator]:
        """The D8 shutdown coordinator, or None without authority."""
        return self._d8_coordinator

    def open_process_epoch(self, *, expected_next_seq: int):
        """
        Startup step 7a: durably record this process's epoch, once.

        A second call, or one after FAILED, raises EpochStateError. ANY
        failure of the append sets FAILED, revokes this runtime's existing
        authority (trusted constant) and re-raises the original: mutation
        is never enabled. Nothing here can grant or restore authority.
        """
        with self._epoch_lock:
            if self._epoch_state is not EpochState.NOT_OPENED:
                raise EpochStateError(
                    "the process epoch was already opened or failed; a "
                    "process gets exactly one epoch attempt.")
            self._epoch_state = EpochState.OPENING
        try:
            opened = append_process_epoch(
                self._session, process_epoch=self._epoch_id,
                expected_next_seq=expected_next_seq)
        except BaseException:
            with self._epoch_lock:
                self._epoch_state = EpochState.FAILED
            if self._mutation_authority is not None:
                self._mutation_authority.revoke(
                    reason=REVOKE_REASON_EPOCH_PROVENANCE_UNAVAILABLE)
            raise
        with self._epoch_lock:
            self._epoch_state = EpochState.OPENED
        return opened

    # -- lifetime ---------------------------------------------------------

    def close_liquidation_admission_for_shutdown(self) -> int:
        """
        Shutdown step 1. Close liquidation
        admission ONE-WAY and return the number of scopes still active.
        An active scope (already admitted) is left to finish; no NEW
        liquidation may begin. Never raises the busy refusal; releases
        nothing (that stays `close()`'s job).
        """
        gate = self._liquidation_lifecycle
        try:
            gate.close_admission()
        except LiquidationRuntimeBusyError:
            pass
        return gate.active

    def liquidation_scopes_active(self) -> int:
        """Diagnostic count of admitted liquidation
        scopes still running. Read-only; never an admission test."""
        return self._liquidation_lifecycle.active

    def wait_liquidation_drained(self, timeout: float,
                                 poll_seconds: float = 0.05) -> bool:
        """
        Wait at most `timeout` seconds for every
        already-admitted liquidation scope to finish. True when none is
        active. Bounded and sleeping (the existing lifecycle gate offers no
        condition variable and its module is not edited). Admits nothing,
        closes nothing, releases nothing.
        """
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            if self._liquidation_lifecycle.active == 0:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(float(poll_seconds), remaining))

    def close(self) -> None:
        """
        Release the journal this runtime took ownership of. Idempotent.

        IT DOES NOT WAIT FOR A LEASE, and that is deliberate rather than an
        oversight. A mutation already in flight is bounded only by the
        broker transport timeout; making shutdown block behind it would add
        a second unbounded wait to the exact path that needs to end. The
        caller must stop mutation-producing work before closing -- this is a
        resource-release call, not a quiescence barrier.

        IT GRANTS NOTHING AND REVOKES NOTHING. Closing cleanly is not
        evidence about anything: crash-correctness comes from each append
        being durably fsynced before it is considered written, so replay
        after a kill -9 is exactly as authoritative as replay after this.
        Nothing here writes a marker saying otherwise.

        No broker is contacted, no reconciliation is attempted, and nothing
        is opened or created.
        """
        if self._closed:
            return
        # CLOSE ADMISSION FIRST, ATOMICALLY. If a liquidation scope is
        # active this raises and NOTHING is closed -- the journal, the
        # authoriser and the scope are left intact, and no new liquidation
        # may begin. Otherwise no scope can start from here on.
        self._liquidation_lifecycle.close_admission()
        # FULL D8: the D8 admission closes next. A pass scope still active
        # (or leaked) or an armed send latch refuses with NOTHING closed.
        if self._d8_coordinator is not None:
            self._d8_coordinator.close_admission()
        self._closed = True
        # Invalidated BEFORE the journal is released, so no permit is ever
        # usable over a closed session. `close()` there cannot fail.
        if self._liquidation_authorizer is not None:
            self._liquidation_authorizer.close()
        if self._d8_coordinator is not None:
            self._d8_coordinator.close()
        self._session.close()
