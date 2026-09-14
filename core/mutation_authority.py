"""
mutation_authority.py

Whether this process may perform broker mutations at all (audit F17-5).

ONE QUESTION, PROCESS-WIDE. Not per intent, not per symbol, not per side --
those are other questions with other owners. This one is global to a single
authority instance: may this process mutate anything at the venue?

    ALLOWED   -> mutations may proceed
    REVOKED   -> no mutation may proceed, permanently

WHY GLOBAL RATHER THAN PER-SYMBOL. An unresolved mutation is an ACCOUNT-level
fact. `RiskManager` sizes from equity and buying power and `CircuitBreaker`
decides from realised P&L, so an order that may already have filled corrupts
every later sizing decision -- not only the one for its own symbol. A
per-symbol rule would also be a second scoping policy that must stay
consistent with the journal, which is account-scoped. The repository's own
precedent is global: `trading_halted.lock` halts everything.

ONE-WAY, AND DELIBERATELY SO. There is no `clear`, `grant`, `restore`,
`reset` or `resume`. Restoring authority is a decision that requires durable
evidence -- every outstanding obligation resolved and recorded -- and the
component that could produce that evidence does not exist yet. Landing a
re-grant method now would mean landing an untestable, unjustified way to
resume trading with unresolved obligations still on disk. A restart plus the
replay gate is the recovery path, and it reasons from the journal.

CONSTRUCTION IS THE AUTHORISATION BOUNDARY. There is no evidence-free
constructor, because `MutationAuthority()` reading as "allowed" is exactly
how a future bootstrap starts trading without consulting replay. Something
must be presented that justified creating authority at all. The evidence is
NOT interpreted here and is NOT retained: only its type name is kept, as a
diagnostic. Authorisation after construction depends on `state` and nothing
else.

REVOCATION MUST NEVER FAIL. Every input is accepted and the transition
always commits, because a `revoke()` that could raise would leave authority
ALLOWED -- failing OPEN at precisely the moment something went wrong.
Diagnostics are therefore bounded or dropped rather than validated.

WHAT THIS IS NOT. Not the mutation lease: the instance lock here protects
authority STATE, not a whole broker round-trip, so this primitive alone does
not close the check-then-send race -- that needs a lease spanning the
mutation, which is a later unit. Not per-intent permission: that is
`SubmissionPermitRegistry`'s, keyed by `client_order_id`, and a revoked
authority dominates every permit it ever granted. Not durable: unresolved
obligations live in the journal, and a restart's authority is decided by
replay, never by a file this module writes. Not a paper/live policy: it is
mode-agnostic, and live reachability is gated elsewhere.

UNWIRED (this slice). Nothing in production constructs one; a census test
pins ZERO production consumers. It is landed alone so the one-way model is
settled before sixteen broker mutation paths depend on it.
"""

from __future__ import annotations

import threading
from enum import Enum
from typing import NamedTuple, Optional

__all__ = [
    "MutationAuthorityState",
    "MutationHaltError",
    "MutationAuthoritySnapshot",
    "MutationAuthority",
]


#: Ceiling on retained diagnostic prose, matching the journal's
#: `MAX_OBSERVATION_TEXT`. Over-long text is TRUNCATED rather than refused,
#: because a diagnostic must never be able to block a revocation.
MAX_DIAGNOSTIC_TEXT: int = 200


class MutationAuthorityState(Enum):
    """
    Whether this authority still permits broker mutations.

    TWO MEMBERS, AND NO THIRD IS COMING. A "degraded" or "partial" member
    would be a per-symbol or per-intent policy, which is the thing this
    object deliberately is not. The VALUE is the stable token, matching
    every other enum in this layer: if a state is ever logged, `.value` is
    what may be written, never `.name` and never `str(...)`.
    """

    #: Mutations may proceed.
    ALLOWED = "allowed"
    #: A safety event occurred. No mutation may proceed, and no ordinary
    #: caller can undo this.
    REVOKED = "revoked"


class MutationHaltError(RuntimeError):
    """
    A broker mutation was refused because this process holds no authority.

    DISTINCT FROM A BROKER REJECTION, and the distinction is the whole
    point. A venue rejection means the request reached Alpaca and was
    refused there; this means the request was never sent, because something
    earlier left an outcome unresolved. Collapsing the two would let "we
    refused to send" and "the venue refused it" read alike, and only one of
    them leaves a broker order possible.

    `RuntimeError` matches the base every other refusal in this layer uses
    -- `SubmissionPermitError`, `MutationJournalError`,
    `SubmissionBoundaryError` -- so existing handling is not surprised by a
    new hierarchy. It deliberately inherits from nothing broker-related.
    """

    def __init__(self, message: str, *, reason: Optional[str] = None,
                 client_order_id: Optional[str] = None) -> None:
        super().__init__(message)
        #: Why authority was revoked, as recorded at revocation time.
        self.reason = reason
        #: The identity that triggered the revocation, when there was one.
        self.client_order_id = client_order_id


class MutationAuthoritySnapshot(NamedTuple):
    """
    A read of an authority's state and the evidence around it.

    IMMUTABLE, AND CARRYING NO AUTHORITY OF ITS OWN. It holds no lock, no
    evidence object, no journal, no registry and no client -- so it cannot
    be used to grant, revoke or mutate anything. It is a description of an
    authority, not a handle on one, which is why it may be logged or passed
    around freely.

    DIAGNOSTIC ONLY, NEVER AN AUTHORITY. Nothing may decide whether a
    mutation is permitted by reading these fields; `state` on the live
    authority is the only answer to that, and only `require_allowed`
    consults it under the lock.
    """

    #: ALLOWED or REVOKED at the moment the snapshot was taken.
    state: MutationAuthorityState
    #: Type name of the evidence presented at construction. Never the
    #: object itself.
    evidence_type: str
    #: Why authority was revoked, or None while ALLOWED.
    reason: Optional[str] = None
    #: The identity that triggered revocation, verbatim, or None.
    client_order_id: Optional[str] = None
    #: Exception CLASS NAME only, never a message.
    exception_type: Optional[str] = None


def _bounded(text: object) -> Optional[str]:
    """
    A short string for diagnostic prose, or None. TOTAL: never raises.

    TRUNCATES RATHER THAN REFUSES. Anything reaching this function is
    diagnostic, and a diagnostic that could raise would be able to abort a
    revocation -- leaving authority ALLOWED after a safety event, which is
    the one failure mode this module exists to prevent.

    THE HANDLER IS `BaseException`, NOT `Exception`, AND THAT WIDTH IS THE
    POINT. Every operation below runs on a CALLER-SUPPLIED object and can be
    overridden by it: `isinstance` dispatches through a `__class__` that may
    be a raising property, `str()` through a hostile `__str__`, and both
    `len()` and truthiness through a `__len__` on a `str` subclass. Any of
    those may raise `KeyboardInterrupt`, `SystemExit` or `GeneratorExit`,
    which are NOT `Exception` subclasses -- so an `except Exception` here
    would still let a hostile diagnostic abort a revocation. That was a real
    defect, not a hypothetical one.

    THE COST IS ACCEPTED DELIBERATELY. Swallowing a genuine interrupt that
    lands inside one of these conversions is the price of the guarantee. The
    window is one `str()` call on an untrusted object, and the alternative
    is letting that same window cancel a safety transition.

    THE WIDTH STOPS HERE. Nothing else in this module catches
    `BaseException`: the state transition, the lock and the assignments in
    `revoke` are deliberately unguarded, so an interpreter-level failure
    there is never hidden.
    """
    try:
        if text is None:
            return None
        value = text if type(text) is str else str(text)
        if type(value) is not str:        # a hostile __str__ returning junk
            return None
        if not value:
            return None
        if len(value) <= MAX_DIAGNOSTIC_TEXT:
            return value
        return value[:MAX_DIAGNOSTIC_TEXT - 3] + "..."
    except BaseException:
        return None


def _exact_identity(client_order_id: object) -> Optional[str]:
    """
    A `client_order_id` kept EXACTLY, or None. TOTAL: never raises.

    NEVER TRUNCATED, NEVER NORMALISED. These strings address real broker
    orders, so a trimmed, re-cased or shortened one names a different order
    -- or nothing. An id that cannot be kept faithfully is therefore
    DROPPED rather than altered: a missing diagnostic is recoverable from
    the journal, a wrong identity is not.

    `type(...) is str`, NOT `isinstance(...)`, and the difference is
    load-bearing rather than stylistic. `isinstance` consults the object's
    `__class__`, which a caller may define as a raising property -- so it
    can itself raise. `type()` reads the real type slot and cannot be
    overridden, so it answers safely for any object.

    Exact `str` ONLY, so a `str` SUBCLASS is dropped. Such an object is
    textually a string but carries caller-controlled `__len__`, `__eq__` and
    `__hash__`, and storing one would hand that behaviour to everything that
    later reads the diagnostic. Every real identity -- `encode_client_order_id`
    returns a plain `str` -- is unaffected. Once the type check passes,
    nothing below can be overridden.
    """
    try:
        if type(client_order_id) is not str:
            return None
        if not client_order_id:
            return None
        if len(client_order_id) > MAX_DIAGNOSTIC_TEXT:
            return None
        return client_order_id
    except BaseException:                 # pragma: no cover - belt and braces
        return None


class MutationAuthority:
    """
    One process's global permission to mutate at the broker.

    PER INSTANCE, NEVER CLASS-LEVEL. State lives on the instance so two
    authorities are genuinely independent and a fresh one carries nothing
    from a previous life. A module singleton or class attribute would make
    that false in tests and, worse, would survive re-instantiation in
    production.

    THREAD-SAFE, AND THE LOCK IS LOAD-BEARING. The bar callbacks that reach
    broker mutations run on independent stream threads and shutdown runs on
    another, so `revoke` and `require_allowed` must not race. Every read and
    write of the load-bearing state happens under one instance lock; CPython
    attribute atomicity is deliberately not relied upon.

    WHAT THE LOCK DOES NOT DO. It makes the STATE TRANSITION atomic. It does
    not hold across a broker round-trip, so a mutation already in flight
    when `revoke` commits is not recalled -- closing that window needs a
    lease spanning the whole mutation, which is a later unit. What this
    guarantees is the happens-before rule that matters: once `revoke`
    returns, no subsequent `require_allowed` can succeed.
    """

    def __init__(self, *, evidence: object) -> None:
        """
        Create an authority in the ALLOWED state.

        EVIDENCE IS REQUIRED AND NOT INTERPRETED. The parameter exists so
        that authority cannot come into being by accident: a caller must
        deliberately present whatever justified creating it -- at startup,
        the replay gate's verdict. This object does not read it, does not
        validate it, and does not keep it. Only its type name is retained,
        as a diagnostic, so the evidence can never be re-consulted later as
        a second authorisation predicate.

        ALLOWED ON CONSTRUCTION, deliberately. The alternative -- starting
        REVOKED and granting later -- would require a re-grant method, and
        this class must not have one. Requiring evidence up front puts the
        authorisation decision at the only moment it can be made safely.

        Args:
            evidence: Whatever justified creating this authority. Keyword-
                only, required, and may not be None.

        Raises:
            ValueError: no evidence was presented.
        """
        if evidence is None:
            raise ValueError(
                "evidence is required: a MutationAuthority may not be "
                "created without something that justified granting it. "
                "Startup presents the replay-eligibility verdict; this "
                "class does not interpret it."
            )

        self._lock = threading.Lock()
        self._state: MutationAuthorityState = MutationAuthorityState.ALLOWED
        self._evidence_type: str = type(evidence).__name__
        self._reason: Optional[str] = None
        self._client_order_id: Optional[str] = None
        self._exception_type: Optional[str] = None

    # -- observation -----------------------------------------------------

    @property
    def state(self) -> MutationAuthorityState:
        """The current state, read under the lock."""
        with self._lock:
            return self._state

    def snapshot(self) -> MutationAuthoritySnapshot:
        """
        An immutable, consistent read of state and diagnostics.

        Taken under the lock so state and its accompanying reason cannot be
        observed from different moments -- a snapshot showing REVOKED with
        no reason would be a confusing artefact of an unsynchronised read.
        """
        with self._lock:
            return MutationAuthoritySnapshot(
                state=self._state,
                evidence_type=self._evidence_type,
                reason=self._reason,
                client_order_id=self._client_order_id,
                exception_type=self._exception_type,
            )

    # -- the two operations ----------------------------------------------

    def require_allowed(self) -> None:
        """
        Return if mutations are permitted; raise if they are not.

        FAIL-CLOSED BY CONSTRUCTION. The test is `is not ALLOWED`, never
        `is REVOKED`. Those are identical for the two states that exist and
        different for every state that should not -- so a corrupted or
        unexpected value refuses rather than permits. Refusing wrongly costs
        a trade; permitting wrongly can duplicate a broker order.

        RAISES RATHER THAN RETURNING A FLAG. A boolean would be ignorable by
        exactly the broad `except`/`if` handling that makes an unresolved
        outcome dangerous in the first place.

        Raises:
            MutationHaltError: this process holds no mutation authority.
        """
        with self._lock:
            if self._state is MutationAuthorityState.ALLOWED:
                return
            reason = self._reason
            client_order_id = self._client_order_id

        raise MutationHaltError(
            f"broker mutations are refused: this process's mutation "
            f"authority was revoked ({reason or 'no reason recorded'}). "
            f"An outcome was left unresolved, so sending anything further "
            f"could duplicate a broker order. Authority is not restored "
            f"in-process; reconciliation and a restart decide it from the "
            f"journal.",
            reason=reason, client_order_id=client_order_id,
        )

    def revoke(self, *, reason: object,
               client_order_id: object = None,
               exception_type: object = None) -> None:
        """
        Revoke authority permanently. Always succeeds; never reversible.

        THE TRANSITION COMMITS BEFORE ANY FALLIBLE WORK, and that ordering
        is the safety property. Diagnostics are derived from CALLER-SUPPLIED
        objects whose `__str__`, `__len__` and `__class__` are caller-
        controlled; deriving them first meant a hostile object could raise
        and leave authority ALLOWED -- failing open at the exact moment
        failing closed matters. So `_state` is written first, and every
        diagnostic afterwards is produced by a total helper that cannot
        propagate. No caller-provided value can prevent revocation.

        WHAT "NEVER FAILS" MEANS PRECISELY. No value a caller passes can
        stop the transition or escape this method. It is not a claim about
        interpreter-level failure: lock acquisition and attribute assignment
        are deliberately unguarded, so a genuine `MemoryError` or an
        interrupt landing between them is not hidden. Guarding those would
        be speculative complexity that buys nothing.

        FIRST REVOCATION WINS, AND COSTS NOTHING. A later call returns
        before touching its arguments at all, so a hostile second revoke
        cannot even reach a converter. The first safety event is the one
        that actually cost this process its authority, and a subsequent
        refusal cascade must not bury it.

        Args:
            reason: Short prose describing the safety event. Truncated to
                `MAX_DIAGNOSTIC_TEXT`, or dropped if it cannot be rendered.
            client_order_id: The identity involved, kept EXACTLY or dropped
                -- never trimmed, re-cased or shortened.
            exception_type: Exception CLASS NAME only. Never a message, so
                no broker payload can be retained here.
        """
        with self._lock:
            if self._state is not MutationAuthorityState.ALLOWED:
                # Already revoked. The first evidence stands, and the
                # arguments to this call are never touched.
                return

            # THE SAFETY TRANSITION. Nothing above it can raise on a
            # caller's behalf, and nothing below it can undo this line.
            self._state = MutationAuthorityState.REVOKED

            # Diagnostics are secondary. Each helper is total, so these
            # three assignments cannot fail and cannot restore ALLOWED.
            self._reason = _bounded(reason)
            self._client_order_id = _exact_identity(client_order_id)
            self._exception_type = _bounded(exception_type)
