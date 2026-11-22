"""
mutation_lease.py

One broker mutation at a time, and none at all after revocation (audit F17-5).

THE GAP THIS CLOSES. `MutationAuthority.require_allowed()` answers a question
about the PAST. Between it returning and the request reaching the venue,
another thread may revoke authority, and nothing stops the first thread from
sending anyway:

    thread A   require_allowed() -> returns
    thread B   revoke()          -> REVOKED commits
    thread A   ... sends the mutation regardless

A second, quieter defect shares the same cause. Two threads can each pass
`require_allowed()` and send CONCURRENTLY. `SubmissionPermitRegistry`
serialises per `client_order_id`, so two DIFFERENT intents never contend, and
this repository's bar callbacks run on independent stream threads.

Both are admission problems, and the fix is the same: make admission a single
serialised act, and check authority INSIDE it.

    execution lock acquired  ->  authority checked  ->  mutation admitted

The check happens AFTER the lock, never before. Checking first and then
queueing is exactly the bug: a thread that waits behind another mutation would
be acting on a verdict formed before it waited, which is precisely the stale
answer this module exists to refuse.

WHY SERIALISATION IS GLOBAL RATHER THAN PER SYMBOL. Unresolved exposure is an
ACCOUNT-level fact. `RiskManager` sizes from equity and buying power and
`CircuitBreaker` from realised profit and loss, so an order whose fate is
unknown corrupts the sizing of the NEXT order regardless of its symbol. A
per-symbol or per-intent lease would permit exactly the concurrency that makes
the account state unknowable.

WHAT REVOCATION DOES AND DOES NOT DO. `revoke()` needs only the authority's
own state lock -- never this module's execution lock -- so it returns promptly
even while a mutation is in flight, or hung. That is deliberate: a revocation
that queued behind the call it was trying to stop would be unavailable at the
one moment it matters. The cost is that an ALREADY ADMITTED mutation runs to
completion. It cannot be otherwise; a request on the wire cannot be recalled.
What is guaranteed is narrower and sufficient: once `revoke()` returns, NO
FURTHER LEASE IS EVER ADMITTED.

TWO LOCKS, ONE DIRECTION. The execution lock is taken first and the authority's
state lock second, briefly, inside `require_allowed()`. Nothing anywhere takes
them the other way round, so no cycle exists. `revoke()` takes only the second.

THIS IS NOT THE BROKER TIMEOUT. `acquire(timeout=...)` bounds how long a
thread waits for LOCAL serialisation. It does not bound the broker call, and it
never grants anything -- a timeout is a refusal. The absence of an HTTP timeout
on the SDK's REST path is a real and separate problem, and bounding a local
wait here must not be mistaken for having fixed it.

WHAT THIS IS NOT. Not authority: it holds a `MutationAuthority` and asks it,
but never grants, restores or revokes one. Not permission to submit: that is
`SubmissionPermitRegistry`'s, per identity. Not outcome policy: WHEN to revoke
-- on AMBIGUOUS, on a failed journal append, on a durable obligation left
unresolved -- belongs to the wiring that owns those facts, not here. Not a read
gate: this module names no broker read, holds no reader lock, and blocks none.
Reads must keep working while authority is revoked, because that is when
reconciliation needs them most.

UNWIRED BY DESIGN (this slice). Nothing in production calls this; a census
test pins ZERO production consumers. It is landed alone so the concurrency
argument -- which is the whole of its value -- is settled and reviewed before
any broker path depends on it.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator, NamedTuple, Optional

from core.mutation_authority import MutationAuthority

__all__ = [
    "MutationLeaseError",
    "MutationLease",
    "MutationLeaseManager",
]


class MutationLeaseError(RuntimeError):
    """
    The lease was MISUSED, or waiting for it timed out.

    DELIBERATELY NOT THE HALT ERROR. `MutationHaltError` means "this process
    holds no mutation authority" -- a safety verdict about the account.
    This means "the request to serialise was itself wrong or gave up": a
    nested acquisition, or a bounded wait that expired. Collapsing the two
    would let a caller treat a programming error as a safety stop, or worse,
    a safety stop as a retryable timeout.

    NEITHER PERMITS A MUTATION. Whichever is raised, no lease was admitted
    and no broker call may follow.
    """


class MutationLease(NamedTuple):
    """
    Evidence that a lease was held. It is not the lease.

    CARRIES NO CAPABILITY, AND THAT IS THE POINT. There is no authority
    here, no manager, no lock and no broker handle, so holding one -- or
    fabricating one -- grants nothing. Admission is POSITIONAL: a caller
    has the lease because it is inside the `with` block, never because it
    possesses this object. A token that could be presented for entry would
    be a second authority surface and something worth forging.

    `acquired_at` is MONOTONIC, for measuring how long a mutation held the
    lease. It is not a wall-clock time and carries no scheduling meaning.
    """

    #: `threading.get_ident()` of the thread that was admitted.
    owner_ident: int
    #: `time.monotonic()` at admission. Durations only; never a timestamp.
    acquired_at: float


def _validated_timeout(timeout: object) -> Optional[float]:
    """
    Return a usable wait bound, or None for an unbounded wait.

    REFUSES RATHER THAN COERCES. A timeout that silently became something
    else would change how long a mutation waits for admission, so every
    unusable value raises instead. `bool` is rejected explicitly because it
    is an `int` subclass, and `acquire(timeout=True)` would otherwise mean
    "one second" to a caller who meant "yes, block".

    Non-finite values are refused too: `inf` would be an unbounded wait
    written as though it were bounded, and `nan` compares false against
    everything.
    """
    if timeout is None:
        return None
    if type(timeout) is bool:
        raise TypeError(
            f"timeout must be a number of seconds or None, got {timeout!r}. "
            f"A bool would be read as 0 or 1 seconds, which is never what a "
            f"caller means."
        )
    if type(timeout) is not int and type(timeout) is not float:
        raise TypeError(
            f"timeout must be a float, an int or None, got {timeout!r} of "
            f"type {type(timeout).__name__}."
        )
    value = float(timeout)
    # NaN fails both comparisons, so this rejects it without a separate test.
    if not (value >= 0.0) or value == float("inf"):
        raise ValueError(
            f"timeout must be a finite, non-negative number of seconds or "
            f"None, got {timeout!r}. Use None for an unbounded wait rather "
            f"than an infinite timeout."
        )
    return value


class MutationLeaseManager:
    """
    Admits one broker mutation at a time, and only while authority allows.

    PER INSTANCE, NEVER SHARED. The execution lock lives on the instance, so
    two managers are genuinely independent and a manager cannot accidentally
    serialise a different account's mutations. A module-level or class-level
    lock would couple every authority in the process -- including two built
    side by side in a test -- and make the serialisation proof false.

    IT ASKS THE AUTHORITY; IT NEVER ANSWERS FOR IT. The authority is injected
    and read-only. This class cannot construct one (that would be
    manufacturing permission), cannot replace one (waiters would then be
    synchronised against an object that no longer decides anything), and does
    not revoke one. Deciding WHEN to revoke needs the mutation's outcome, which
    this class never sees.

    THE ORDER IS THE SAFETY PROPERTY:

        execution lock  ->  require_allowed()  ->  body  ->  release

    Reversing the first two re-opens the race in a new place, because a thread
    would then wait holding a verdict formed before it waited.
    """

    def __init__(self, *, authority: MutationAuthority) -> None:
        """
        Wrap an EXISTING authority in mutation serialisation.

        EXACT TYPE, NOT `isinstance`. A subclass could override
        `require_allowed` to return unconditionally, and a duck-typed stand-in
        could do the same by construction -- either would turn this class into
        an elaborate way of always saying yes. `type(...) is` cannot be
        overridden, so provenance is checked rather than assumed. The same
        reasoning already governs identity handling in `MutationAuthority`.

        Args:
            authority: The process's `MutationAuthority`. Keyword-only,
                required, and kept unchanged for this manager's lifetime.

        Raises:
            TypeError: *authority* is not exactly a `MutationAuthority`.
        """
        if type(authority) is not MutationAuthority:
            raise TypeError(
                f"authority must be a MutationAuthority, got {authority!r} "
                f"of type {type(authority).__name__}. A subclass or a stand-in "
                f"could answer require_allowed() unconditionally, which would "
                f"make this manager serialise mutations that nothing permits."
            )

        #: Held across the whole mutation body. This is the serialisation.
        self._execution_lock = threading.Lock()
        #: A LEAF lock, held only for trivial reads and writes of the two
        #: bookkeeping fields below and never across anything that can block.
        #: Because nothing is ever awaited while holding it, it cannot take
        #: part in a cycle with the execution lock.
        self._owner_lock = threading.Lock()
        self._owner_ident: Optional[int] = None
        self._acquired_at: Optional[float] = None
        #: The EXACT lease object yielded to the current body, or None.
        #: Guarded by `_owner_lock`. Compared by identity in
        #: `lease_matches`, so a stale lease from an earlier body -- or a
        #: fabricated one with equal fields -- never matches.
        self._current_lease: Optional[MutationLease] = None
        self._authority = authority

    # -- observation -----------------------------------------------------

    @property
    def authority(self) -> MutationAuthority:
        """
        The injected authority. Read-only: there is deliberately no setter.

        Replacing it would invalidate the synchronisation argument outright.
        A thread already waiting on the execution lock will re-check authority
        when it wakes; if the object had been swapped meanwhile, it would
        check a DIFFERENT authority from the one whose state it was waiting
        on, and a revocation could be stepped around simply by substitution.
        """
        return self._authority

    @property
    def active(self) -> bool:
        """
        Whether a lease body currently owns this manager. DIAGNOSTIC ONLY.

        NEVER AN ADMISSION TEST. Reading False here and then mutating would
        be a check-then-act race with no lock held between the two -- the
        same shape of bug this module exists to remove. Admission is
        `acquire()` and nothing else.
        """
        with self._owner_lock:
            return self._owner_ident is not None

    def lease_matches(self, *, lease: object) -> bool:
        """
        Is *lease* the lease of the body the CALLING thread is inside now?

        VALIDATION ONLY. It admits nothing, waits for nothing and changes
        nothing: no admission, no authority check, no revocation. It
        answers one question for a caller that must refuse to act on a
        lease it does not currently own -- a foreign thread's lease, a
        stale lease from a body that has already ended, or a fabricated
        `MutationLease` with plausible fields.

        EXACT TYPE, THEN IDENTITY, UNDER THE LEAF LOCK. `type(...) is`
        refuses subclasses and stand-ins; identity against the object this
        manager yielded refuses equal-valued forgeries and stale leases;
        the thread check refuses a lease handed to another thread. The
        three bookkeeping fields are read together under `_owner_lock`, so
        no torn read is possible.

        STABLE FOR THE CALLER. Only the owning thread's own `finally`
        clears ownership, so a True answer stays true until the caller
        leaves its `with` block, and a False answer cannot become True
        while the caller is executing here. Callers may therefore evaluate
        it BEFORE taking their own locks; it never needs to nest inside
        one.

        LEAF-LOCK DISCIPLINE. `_owner_lock` is held only for the reads
        below; nothing that can block runs under it.
        """
        if type(lease) is not MutationLease:
            return False
        me = threading.get_ident()
        with self._owner_lock:
            return (self._current_lease is lease
                    and self._owner_ident == me
                    and lease.owner_ident == me
                    and self._acquired_at == lease.acquired_at)

    # -- the one operation -----------------------------------------------

    @contextmanager
    def acquire(self, *,
                timeout: Optional[float] = None) -> Iterator[MutationLease]:
        """
        Serialise one broker mutation, refusing if authority is gone.

        THE SEQUENCE, AND WHY EACH STEP IS WHERE IT IS:

        1. REFUSE A NESTED ACQUISITION FIRST, before blocking. The execution
           lock is not reentrant, so a second acquisition by the same thread
           would wait for a lock that thread already holds -- a deadlock, and
           a silent one. Detecting it here turns an architecture violation
           into an immediate, attributable error.

        2. ACQUIRE THE EXECUTION LOCK. At most one caller proceeds.

        3. CHECK AUTHORITY, and only now. A caller that waited behind another
           mutation is asking a fresh question, not repeating an old answer.
           Revocation that happened while it waited is therefore seen.

        4. RUN THE BODY, then release in `finally` on every path.

        REVOCATION FROM INSIDE THE BODY IS SUPPORTED AND EXPECTED. The caller
        holds only the execution lock; `revoke()` takes only the authority's
        state lock. The two are disjoint, so a thread that discovers an
        AMBIGUOUS outcome can revoke and then exit normally. Wiring MUST
        revoke BEFORE leaving the block -- a waiter released first would read
        ALLOWED and send a mutation sized from an account nobody can see.

        AND IT MUST PASS ONLY TRUSTED PRIMITIVES TO `revoke()`. Those
        diagnostics are converted under the authority's state lock, so an
        object whose conversion re-entered this manager would take the state
        lock and then wait for the execution lock -- the one ordering that
        would complete a cycle. Pass strings this repository built.

        Args:
            timeout: Seconds to wait for serialisation, or None to wait
                indefinitely. A bounded wait that expires REFUSES; it never
                shortens, skips or weakens admission. This bounds the local
                wait only -- it is not a broker network timeout.

        Yields:
            MutationLease: Diagnostic evidence. It confers nothing; being
            inside this block is what admits the mutation.

        Raises:
            MutationLeaseError: this thread already holds the lease, the
                wait expired, or *timeout* was unusable.
            MutationHaltError: authority was revoked. Raised only after the
                execution lock was acquired and released again, so a refusal
                never leaves the manager wedged.
            TypeError: *timeout* was of an unusable type.
        """
        bound = _validated_timeout(timeout)
        me = threading.get_ident()

        # 1. Nested acquisition, refused BEFORE any blocking call.
        with self._owner_lock:
            if self._owner_ident == me:
                raise MutationLeaseError(
                    "this thread already holds the mutation lease. A broker "
                    "mutation started from inside another mutation's body "
                    "would break the serialisation this lease exists to "
                    "provide; refusing rather than deadlocking on a "
                    "non-reentrant lock."
                )

        # 2. Admission. One caller proceeds; the rest wait here.
        if bound is None:
            admitted = self._execution_lock.acquire()
        else:
            # `acquire(timeout=0)` is a valid non-blocking poll and returns
            # False immediately when the lock is held.
            admitted = self._execution_lock.acquire(timeout=bound)
        if not admitted:
            raise MutationLeaseError(
                f"timed out after {bound}s waiting for the mutation lease; "
                f"another broker mutation still holds it. Nothing was sent. "
                f"A timeout is a refusal: it never admits a mutation, and it "
                f"says nothing about whether the active mutation succeeded."
            )

        try:
            # 3. THE CHECK, deliberately after admission. Raises
            #    MutationHaltError if authority was revoked -- including
            #    while this thread was waiting at step 2.
            self._authority.require_allowed()
            acquired_at = time.monotonic()
            lease = MutationLease(owner_ident=me, acquired_at=acquired_at)
            with self._owner_lock:
                self._owner_ident = me
                self._acquired_at = acquired_at
                self._current_lease = lease
        except BaseException:
            # A refusal must not keep the manager. Released here because
            # ownership was never recorded, so the `finally` below -- which
            # belongs to the body -- is not yet in play.
            self._execution_lock.release()
            raise

        try:
            # 4. The mutation runs here, alone.
            yield lease
        finally:
            with self._owner_lock:
                self._owner_ident = None
                self._acquired_at = None
                self._current_lease = None
            self._execution_lock.release()
