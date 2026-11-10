"""
liquidation_permit.py -- circuit-breaker L2-C: liquidation AUTHORISATION.

WHAT THIS OWNS. Exactly one question, and nothing that acts on the answer:
may THIS runtime, under THIS lease, liquidate for THIS durably accepted
circuit-breaker trip -- once? No broker client is importable from here, no
journal record is written, and nothing is sent. L2-C HAS NO BROKER-SEND PATH
AND NO DURABLE LIQUIDATION-ATTEMPT STATE; the boundary that will spend a
permit, and the durable PREPARED-before-send record it must write, are a
later slice.

THE CHAIN, AND WHERE EACH LINK IS ENFORCED.

    owning runtime          exact `MutationRuntime`, which adopted THIS
                            authoriser; session, authority and lease manager
                            are read FROM it, never supplied by a caller
    execution policy        declared once by the lifecycle owner; undeclared
                            or dry-run refuses everything
    durable accepted trip   the writer's own `accepted_risk_trip`, by identity
    -> runtime authority    checked by the lease at admission, and again here
                            at issuance and consumption
    -> mutation lease       ACQUIRED HERE, by `authorize()`, once per scope
    -> capability           one per authoriser, minted only by it
    -> single-use permit    bound to the scope's lease and thread
    -> future boundary      spends it with `consume()`, inside the same lease

WHY THE LEASE IS ACQUIRED HERE, NOT ACCEPTED FROM A CALLER. The lease is
POSITIONAL by design: `MutationLease` is diagnostic evidence, never a token,
and only the composition root may name the lease types. A caller could never
PROVE it holds the lease by presenting anything, so the place that opens the
lease body is the only place that knows a permit lives inside one. Nesting is
refused by the lease manager itself (`MutationLeaseError`); there is no
second lock here and no hidden second hold.

PROVENANCE IS OBJECT IDENTITY, AS IN EVERY PERMIT REGISTRY HERE. The right
lives in this authoriser, not in the tokens: a copied, rebuilt or
equal-looking capability or permit is a different object and is refused. The
token types also refuse construction without this module's private mint key,
refuse attribute assignment, and refuse pickling. An authoriser that its
runtime did not adopt refuses every operation. This is a construction
firewall over the supported interface, not cryptography: Python reflection
and private-state tampering can reach anything.

THE LOCAL PERMIT LIFECYCLE, per accepted trip, per authoriser:

    ISSUED   -- inside one `authorize()` scope; at most one exists at a time
    ISSUED -> CONSUMED  the one atomic spend. Terminal for the TRIP in this
                runtime: no further permit is ever issued for it here.
    ISSUED -> EXPIRED   the scope exited unspent, or the runtime closed. The
                permit is dead forever. Because it was never spent, a NEW
                permit may be issued for the same trip under a NEW lease --
                never two valid at once, never the old one revived.

NOT IDEMPOTENCY, NOT RETRY AUTHORISATION. A permit id, a source trip key, a
lease and a restart are internal correlation. None of them makes a resend
safe. A restart builds a fresh authoriser that may derive fresh authorisation
from the durable accepted trip; whether that may lead to a broker send is the
future boundary's question, answered from its own durable attempt record,
which does not exist yet. L2-C does NOT establish durable one-attempt-per-trip
broker safety.

NOT A RE-ARM TOKEN. Nothing here resets, clears or resolves a halt, an
accepted trip or the breaker.

UNWIRED (this slice). Only `MutationRuntime` constructs an authoriser, only
the orchestrator declares its policy, and no production module calls
`issue_capability`, `authorize` or `consume`.
"""
from __future__ import annotations

import threading
import uuid as _uuid
from contextlib import contextmanager
from enum import Enum
from typing import Any, Iterator, List, Optional, Set

from core.mutation_journal_record import (
    JournalMode,
    RiskTripAcceptedRecord,
    RiskTripStatus,
)
from core.mutation_journal_session import JournalSession

__all__ = [
    "LiquidationRefusal",
    "LiquidationAuthorizationError",
    "LiquidationPermitState",
    "LiquidationExecutionPolicy",
    "LiquidationCapability",
    "LiquidationPermit",
    "LiquidationAuthorizer",
]


#: The journal writer's READY state, by its stable enum VALUE token.
_WRITER_READY_VALUE = "ready"

#: The construction key. Module-private: the token constructors refuse any
#: other value, so the supported public interface cannot mint one.
_MINT = object()


def _runtime_type() -> type:
    """
    The one owner type, resolved at call time.

    LAZY BECAUSE THE ROOT IMPORTS THIS MODULE. A module-level import would be
    circular; by the time any authoriser is constructed, `core.mutation_runtime`
    has finished loading. This is a static `from ... import`, visible to every
    import census, not a dynamic load.
    """
    from core.mutation_runtime import MutationRuntime
    return MutationRuntime


class LiquidationRefusal(Enum):
    """Why an authorisation step was refused. The VALUE is the stable token."""

    RUNTIME_CLOSED = "runtime_closed"
    JOURNAL_NOT_READY = "journal_not_ready"
    FOREIGN_RUNTIME = "foreign_runtime"
    POLICY_UNDECLARED = "policy_undeclared"
    POLICY_ALREADY_DECLARED = "policy_already_declared"
    DRY_RUN = "dry_run"
    INVALID_CAPABILITY = "invalid_capability"
    FOREIGN_CAPABILITY = "foreign_capability"
    WRONG_ACCOUNT = "wrong_account"
    WRONG_MODE = "wrong_mode"
    NO_ACCEPTED_TRIP = "no_accepted_trip"
    WRONG_TRIP = "wrong_trip"
    INVALID_PERMIT = "invalid_permit"
    FOREIGN_PERMIT = "foreign_permit"
    TRIP_ALREADY_CONSUMED = "trip_already_consumed"
    PERMIT_CONSUMED = "permit_consumed"
    LEASE_INACTIVE = "lease_inactive"
    LEASE_FOREIGN = "lease_foreign"


class LiquidationAuthorizationError(RuntimeError):
    """
    A liquidation authorisation step was refused. Nothing was sent.

    Callers that must tell refusals apart read `refusal`, never the message.
    A revoked authority surfaces as the existing `MutationHaltError` and a
    misused or timed-out lease as `MutationLeaseError`, unchanged: those are
    the layer's own verdicts and are not re-wrapped here.
    """

    def __init__(self, message: str, *,
                 refusal: LiquidationRefusal) -> None:
        super().__init__(message)
        self.refusal = refusal


class LiquidationPermitState(Enum):
    """One permit's life. Every non-ISSUED state is terminal for the permit."""

    ISSUED = "issued"
    CONSUMED = "consumed"
    EXPIRED = "expired"


class LiquidationExecutionPolicy(Enum):
    """
    The lifecycle owner's one-shot declaration. UNDECLARED refuses.

    There is deliberately no transition out of DRY_RUN and no second
    declaration: a later caller cannot turn a dry-run process into one that
    may authorise liquidation.
    """

    UNDECLARED = "undeclared"
    DRY_RUN = "dry_run"
    MUTATION_CAPABLE = "mutation_capable"


class _Sealed:
    """Immutable, unpicklable, identity-equal, mint-key-only construction."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("%s is immutable" % type(self).__name__)

    def __delattr__(self, name: str) -> None:
        raise AttributeError("%s is immutable" % type(self).__name__)

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError(
            "%s is not serialisable: an authorisation must never become a "
            "durable or transferable credential." % type(self).__name__)

    def __reduce__(self) -> Any:
        return self.__reduce_ex__(2)


def _require_mint(key: object, what: str) -> None:
    if key is not _MINT:
        raise TypeError(
            "%s cannot be constructed directly; only the runtime's "
            "LiquidationAuthorizer issues one." % what)


class LiquidationCapability(_Sealed):
    """
    The runtime's narrow right to REQUEST a liquidation permit.

    CARRIES NO RIGHT OF ITS OWN. Its fields are diagnostic; the authoriser
    accepts only the exact object it minted. It exposes no client, no
    session, no writer, no lease and no authority.
    """

    __slots__ = ("capability_id", "account_fingerprint", "mode")

    def __init__(self, *, _key: object, capability_id: str,
                 account_fingerprint: str, mode: JournalMode) -> None:
        _require_mint(_key, "LiquidationCapability")
        object.__setattr__(self, "capability_id", capability_id)
        object.__setattr__(self, "account_fingerprint", account_fingerprint)
        object.__setattr__(self, "mode", mode)

    def __repr__(self) -> str:
        return "LiquidationCapability(capability_id=%r, mode=%s)" % (
            self.capability_id, self.mode.value)


class LiquidationPermit(_Sealed):
    """
    Authorisation for ONE future liquidation obligation from ONE accepted trip.

    Liquidation-specific: it names a trip, not an order, and no submission,
    cancellation, replacement or journal surface accepts it. The right lives
    in the issuing authoriser; this object is evidence of the binding.
    """

    __slots__ = ("permit_id", "source_trip_key", "status", "trip_record_seq",
                 "account_fingerprint", "mode")

    def __init__(self, *, _key: object, permit_id: str, source_trip_key: str,
                 status: RiskTripStatus, trip_record_seq: int,
                 account_fingerprint: str, mode: JournalMode) -> None:
        _require_mint(_key, "LiquidationPermit")
        object.__setattr__(self, "permit_id", permit_id)
        object.__setattr__(self, "source_trip_key", source_trip_key)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "trip_record_seq", trip_record_seq)
        object.__setattr__(self, "account_fingerprint", account_fingerprint)
        object.__setattr__(self, "mode", mode)

    def __repr__(self) -> str:
        return ("LiquidationPermit(permit_id=%r, status=%s, "
                "trip_record_seq=%d)" % (self.permit_id, self.status.value,
                                         self.trip_record_seq))


class _PermitEntry:
    """One permit's binding. Private; mutated only under the authoriser lock."""

    __slots__ = ("permit", "record", "capability", "scope", "owner_ident",
                 "lease", "state")

    def __init__(self, *, permit: LiquidationPermit,
                 record: RiskTripAcceptedRecord,
                 capability: LiquidationCapability, scope: object,
                 owner_ident: int, lease: object) -> None:
        self.permit = permit
        self.record = record
        self.capability = capability
        self.scope = scope
        self.owner_ident = owner_ident
        self.lease = lease
        self.state = LiquidationPermitState.ISSUED


class LiquidationAuthorizer:
    """
    One runtime's liquidation authorisation.

    CONSTRUCTED ONLY BY ITS OWNING `MutationRuntime`, which passes itself.
    Every collaborator is read FROM that owner -- the session, the authority
    and the lease manager -- so no caller can supply a fake manager, another
    runtime's genuine manager, or a mismatched session/manager pair. A
    runtime adopts exactly one authoriser; a second one built over it is
    refused at construction, and any authoriser its owner does not hold
    refuses every operation.

    PER INSTANCE. The capability, the permits and the active lease scope live
    on the instance, so a runtime built after a restart shares none of them.

    LOCK ORDER. lease execution lock -> this lock -> authority state lock /
    writer lock. Nothing takes them the other way round; `close()` and
    `declare_execution_policy()` take only this lock.
    """

    def __init__(self, *, owner: Any) -> None:
        """
        Bind to the owning runtime, which has not yet adopted an authoriser.

        Raises:
            TypeError: *owner* is not exactly a `MutationRuntime`, or its
                session is not exactly a `JournalSession`.
            LiquidationAuthorizationError(FOREIGN_RUNTIME): the owner already
                holds an authoriser, holds no authority, or its lease
                manager does not serialise its own authority.
            LiquidationAuthorizationError(WRONG_MODE): the journal is not
                PAPER. LIVE liquidation is not authorised.
        """
        if type(owner) is not _runtime_type():
            raise TypeError(
                "owner must be exactly a MutationRuntime, got %s. Only the "
                "composition root composes liquidation authorisation."
                % type(owner).__name__)
        if owner.liquidation_authorizer is not None:
            raise LiquidationAuthorizationError(
                "this runtime already owns a liquidation authoriser; a second "
                "would keep a second permit map over the same trip.",
                refusal=LiquidationRefusal.FOREIGN_RUNTIME)
        session = owner.session
        authority = owner.mutation_authority
        lease_manager = owner.mutation_lease_manager
        if type(session) is not JournalSession:
            raise TypeError(
                "the owner's session must be exactly a JournalSession, got "
                "%s." % type(session).__name__)
        if authority is None or lease_manager is None \
                or lease_manager.authority is not authority:
            raise LiquidationAuthorizationError(
                "the owner's lease manager does not serialise the owner's own "
                "mutation authority; refusing a mismatched composition.",
                refusal=LiquidationRefusal.FOREIGN_RUNTIME)
        writer = session.writer
        if writer.mode is not JournalMode.PAPER:
            raise LiquidationAuthorizationError(
                "liquidation authorisation is PAPER-only; this journal is "
                "not PAPER. Live trading is not authorised.",
                refusal=LiquidationRefusal.WRONG_MODE)
        # THE WRITER MUST BE READY, NOW AND ON EVERY LATER USE. Its READY
        # member is captured here by the enum's stable VALUE token rather
        # than by importing `core.mutation_journal`, so this module gains no
        # route into the writer module. Later checks compare by identity.
        ready_state = writer.state
        if ready_state.value != _WRITER_READY_VALUE:
            raise LiquidationAuthorizationError(
                "the journal writer is not READY (%s); no liquidation "
                "authorisation is composed over it." % ready_state.value,
                refusal=LiquidationRefusal.JOURNAL_NOT_READY)
        self._ready_state = ready_state
        self._owner = owner
        self._session = session
        self._authority = authority
        self._lease_manager = lease_manager
        self._writer = writer
        self._lock = threading.Lock()
        self._closed = False
        self._policy = LiquidationExecutionPolicy.UNDECLARED
        self._capability: Optional[LiquidationCapability] = None
        self._entries: List[_PermitEntry] = []
        self._consumed_keys: Set[str] = set()
        self._active_scope: Optional[object] = None

    # -- lifetime and policy -------------------------------------------------

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    @property
    def execution_policy(self) -> LiquidationExecutionPolicy:
        with self._lock:
            return self._policy

    def declare_execution_policy(self, *, dry_run: bool) -> None:
        """
        The lifecycle owner's ONE declaration of whether this process may
        authorise liquidation at all. Until it is made, everything refuses.

        One-shot and one-way: a second call is refused whatever it says, so
        a dry-run declaration can never be overridden, and a call that is
        not an exact bool is refused before anything changes.

        Raises:
            TypeError: *dry_run* is not exactly a bool.
            LiquidationAuthorizationError(POLICY_ALREADY_DECLARED).
        """
        if type(dry_run) is not bool:
            raise TypeError(
                "dry_run must be exactly a bool, got %s."
                % type(dry_run).__name__)
        with self._lock:
            if self._policy is not LiquidationExecutionPolicy.UNDECLARED:
                raise LiquidationAuthorizationError(
                    "the liquidation execution policy was already declared "
                    "(%s); it is never re-declared." % self._policy.value,
                    refusal=LiquidationRefusal.POLICY_ALREADY_DECLARED)
            self._policy = (LiquidationExecutionPolicy.DRY_RUN if dry_run
                            else LiquidationExecutionPolicy.MUTATION_CAPABLE)

    def close(self) -> None:
        """
        Invalidate everything this authoriser issued. Idempotent; never fails.

        Called by `MutationRuntime.close()` before the journal is released.
        After it, no capability is issued and no permit is consumed.
        """
        with self._lock:
            self._closed = True
            for entry in self._entries:
                if entry.state is LiquidationPermitState.ISSUED:
                    entry.state = LiquidationPermitState.EXPIRED

    # -- capability -------------------------------------------------------

    def issue_capability(self) -> LiquidationCapability:
        """
        This runtime's liquidation capability. Broker-free.

        The same object is returned on every call: there is one per runtime.

        Raises:
            LiquidationAuthorizationError: see `LiquidationRefusal`.
            MutationHaltError: authority was revoked.
        """
        with self._lock:
            self._require_usable_locked()
            self._authority.require_allowed()
            if self._capability is None:
                self._capability = LiquidationCapability(
                    _key=_MINT, capability_id=str(_uuid.uuid4()),
                    account_fingerprint=self._writer.fingerprint,
                    mode=self._writer.mode)
            return self._capability

    # -- permit -----------------------------------------------------------

    @contextmanager
    def authorize(self, *, capability: LiquidationCapability,
                  timeout: Optional[float] = None
                  ) -> Iterator[LiquidationPermit]:
        """
        Acquire the mutation lease, then issue ONE permit inside it.

        TIMEOUT SCOPE (R-W1 OD-1, owner-approved). `timeout` bounds ONLY
        the wait to acquire the mutation lease. The readiness and
        durable-trip reads made before and inside the lease take the
        journal writer lock and wait for any append in progress,
        including its durability barrier. Those storage waits are
        outside `timeout` and unbounded on hung storage; this method can
        therefore take longer than `timeout` without timing out.

        The permit is bound to the durably accepted trip this runtime's
        journal holds -- read from the writer, never supplied by a caller --
        to this lease body and to this thread. It expires when the block
        exits unspent.

        THE ORDER IS THE SAFETY PROPERTY:

            cheap pre-check -> lease (authority checked after the lock)
            -> full re-check under this lock -> durable trip by identity
            -> trip not already consumed here -> yield -> expire if unspent

        Raises:
            LiquidationAuthorizationError: see `LiquidationRefusal`.
            MutationHaltError: authority was revoked.
            MutationLeaseError: this thread already holds the lease, or the
                bounded wait expired.
        """
        # Refused BEFORE blocking on the lease, so an invalid or dry-run
        # caller never queues behind a real mutation.
        with self._lock:
            self._require_usable_locked()
            self._require_capability_locked(capability)

        with self._lease_manager.acquire(timeout=timeout) as lease:
            # THE CLEANUP REGION STARTS BEFORE REGISTRATION. `entry` is bound
            # before it is published, so an exception at any point after
            # that -- including between publication and the yield -- still
            # reaches the `finally`, which expires an unspent permit and
            # clears the scope while the lease is still held.
            entry: Optional[_PermitEntry] = None
            scope: Optional[object] = None
            try:
                with self._lock:
                    self._require_usable_locked()
                    self._require_capability_locked(capability)
                    self._authority.require_allowed()
                    record = self._durable_trip_locked()
                    key = record.source_trip_key
                    if key in self._consumed_keys:
                        raise LiquidationAuthorizationError(
                            "a liquidation permit for this accepted trip was "
                            "already consumed in this runtime; it is never "
                            "permitted again here.",
                            refusal=LiquidationRefusal.TRIP_ALREADY_CONSUMED)
                    for other in self._entries:
                        if other.state is LiquidationPermitState.ISSUED:
                            # Unreachable while the lease serialises scopes;
                            # refused rather than assumed.
                            raise LiquidationAuthorizationError(
                                "another liquidation permit is still live.",
                                refusal=LiquidationRefusal.LEASE_INACTIVE)
                    scope = object()
                    permit = LiquidationPermit(
                        _key=_MINT, permit_id=str(_uuid.uuid4()),
                        source_trip_key=key, status=record.status,
                        trip_record_seq=record.seq,
                        account_fingerprint=record.account_fingerprint,
                        mode=record.mode)
                    entry = _PermitEntry(
                        permit=permit, record=record, capability=capability,
                        scope=scope, owner_ident=threading.get_ident(),
                        lease=lease)
                    self._entries.append(entry)
                    self._active_scope = scope
                yield permit
            finally:
                if entry is not None:
                    with self._lock:
                        if self._active_scope is scope:
                            self._active_scope = None
                        if entry.state is LiquidationPermitState.ISSUED:
                            entry.state = LiquidationPermitState.EXPIRED

    def state(self, permit: LiquidationPermit) -> LiquidationPermitState:
        """
        The state of a permit THIS authoriser issued. Never a transition.

        Raises:
            LiquidationAuthorizationError: not a permit, or not issued here.
        """
        with self._lock:
            return self._entry_for_locked(permit).state

    def consume(self, permit: LiquidationPermit, *,
                capability: LiquidationCapability) -> RiskTripAcceptedRecord:
        """
        Spend the permit -- the one atomic ISSUED -> CONSUMED transition.

        Must be called by the lease-holding thread, inside the `authorize()`
        block that issued the permit, while authority is still ALLOWED and
        the journal still holds the very record the permit was bound to.
        Returns that record: the one obligation the future boundary may act
        on. Broker-free, and NOT evidence that any send is safe to repeat.

        Raises:
            LiquidationAuthorizationError: see `LiquidationRefusal`.
            MutationHaltError: authority was revoked.
        """
        with self._lock:
            entry = self._entry_for_locked(permit)
            self._require_usable_locked()
            self._require_capability_locked(capability)
            if entry.capability is not capability:
                raise LiquidationAuthorizationError(
                    "the capability presented is not the one this permit was "
                    "issued under.",
                    refusal=LiquidationRefusal.FOREIGN_CAPABILITY)
            if entry.state is LiquidationPermitState.CONSUMED:
                raise LiquidationAuthorizationError(
                    "this liquidation permit was already consumed; a permit "
                    "authorises one attempt, never a resend.",
                    refusal=LiquidationRefusal.PERMIT_CONSUMED)
            if entry.state is not LiquidationPermitState.ISSUED \
                    or entry.scope is not self._active_scope:
                raise LiquidationAuthorizationError(
                    "the lease this permit was issued under is no longer "
                    "held; the permit expired with it.",
                    refusal=LiquidationRefusal.LEASE_INACTIVE)
            if entry.owner_ident != threading.get_ident():
                raise LiquidationAuthorizationError(
                    "this thread does not hold the lease the permit was "
                    "issued under.",
                    refusal=LiquidationRefusal.LEASE_FOREIGN)
            self._authority.require_allowed()
            if self._writer.accepted_risk_trip is not entry.record:
                raise LiquidationAuthorizationError(
                    "the journal no longer holds the accepted trip this "
                    "permit was bound to.",
                    refusal=LiquidationRefusal.WRONG_TRIP)
            entry.state = LiquidationPermitState.CONSUMED
            self._consumed_keys.add(entry.record.source_trip_key)
            return entry.record

    # -- internals (lock held) ---------------------------------------------

    def _require_usable_locked(self) -> None:
        """Bound, open, policy-cleared and PAPER -- or refuse."""
        owner = self._owner
        if owner.liquidation_authorizer is not self \
                or owner.session is not self._session \
                or owner.mutation_authority is not self._authority \
                or owner.mutation_lease_manager is not self._lease_manager:
            raise LiquidationAuthorizationError(
                "this authoriser is not the one its runtime owns, or the "
                "runtime's composition no longer matches it.",
                refusal=LiquidationRefusal.FOREIGN_RUNTIME)
        if self._closed:
            raise LiquidationAuthorizationError(
                "the mutation runtime is closed; nothing it issued is valid.",
                refusal=LiquidationRefusal.RUNTIME_CLOSED)
        if self._policy is LiquidationExecutionPolicy.DRY_RUN:
            raise LiquidationAuthorizationError(
                "this process is a dry run; liquidation authorisation is "
                "refused, including for a durably accepted trip.",
                refusal=LiquidationRefusal.DRY_RUN)
        if self._policy is not LiquidationExecutionPolicy.MUTATION_CAPABLE:
            raise LiquidationAuthorizationError(
                "the lifecycle owner has not declared this process mutation "
                "capable; liquidation authorisation is refused.",
                refusal=LiquidationRefusal.POLICY_UNDECLARED)
        if self._writer.mode is not JournalMode.PAPER:
            raise LiquidationAuthorizationError(
                "liquidation authorisation is PAPER-only.",
                refusal=LiquidationRefusal.WRONG_MODE)
        # CLOSED, POISONED or anything else that is not READY refuses. This
        # catches a journal closed directly -- `runtime.session.close()` or
        # `writer.close()` -- without going through `runtime.close()`.
        # A READ OF THE WRITER'S STATE, NOT A HOLD OF ITS LOCK: a close that
        # completes after this check is not seen by the operation already
        # past it. Any operation that starts its check after the close has
        # returned is refused.
        if self._writer.state is not self._ready_state:
            raise LiquidationAuthorizationError(
                "the journal writer is no longer READY; liquidation "
                "authorisation is refused.",
                refusal=LiquidationRefusal.JOURNAL_NOT_READY)

    def _require_capability_locked(self, capability: object) -> None:
        if type(capability) is not LiquidationCapability:
            raise LiquidationAuthorizationError(
                "a LiquidationCapability is required; got %s."
                % type(capability).__name__,
                refusal=LiquidationRefusal.INVALID_CAPABILITY)
        if capability is not self._capability:
            raise LiquidationAuthorizationError(
                "the capability was not issued by this runtime.",
                refusal=LiquidationRefusal.FOREIGN_CAPABILITY)
        if capability.account_fingerprint != self._writer.fingerprint:
            raise LiquidationAuthorizationError(
                "the capability is bound to a different account.",
                refusal=LiquidationRefusal.WRONG_ACCOUNT)
        if capability.mode is not self._writer.mode:
            raise LiquidationAuthorizationError(
                "the capability is bound to a different mode.",
                refusal=LiquidationRefusal.WRONG_MODE)

    def _durable_trip_locked(self) -> RiskTripAcceptedRecord:
        record = self._writer.accepted_risk_trip
        if record is None:
            raise LiquidationAuthorizationError(
                "this journal holds no durably accepted risk trip; nothing "
                "is eligible for liquidation.",
                refusal=LiquidationRefusal.NO_ACCEPTED_TRIP)
        if type(record) is not RiskTripAcceptedRecord \
                or type(record.status) is not RiskTripStatus:
            raise LiquidationAuthorizationError(
                "the journal's accepted trip is not a well-formed record.",
                refusal=LiquidationRefusal.WRONG_TRIP)
        if record.account_fingerprint != self._writer.fingerprint:
            raise LiquidationAuthorizationError(
                "the accepted trip belongs to a different account.",
                refusal=LiquidationRefusal.WRONG_ACCOUNT)
        if record.mode is not self._writer.mode:
            raise LiquidationAuthorizationError(
                "the accepted trip belongs to a different mode.",
                refusal=LiquidationRefusal.WRONG_MODE)
        return record

    def _entry_for_locked(self, permit: object) -> _PermitEntry:
        if type(permit) is not LiquidationPermit:
            raise LiquidationAuthorizationError(
                "a LiquidationPermit is required; got %s."
                % type(permit).__name__,
                refusal=LiquidationRefusal.INVALID_PERMIT)
        for entry in self._entries:
            if entry.permit is permit:
                return entry
        raise LiquidationAuthorizationError(
            "this permit was not issued by this runtime; holding equal "
            "values is not evidence of having been granted them.",
            refusal=LiquidationRefusal.FOREIGN_PERMIT)
