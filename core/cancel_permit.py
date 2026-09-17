"""
cancel_permit.py

Process-local permission for ONE cancellation mutation attempt (audit F17).

WHAT THIS OWNS. Exactly one question, asked once per cancellation
operation per process: may this process send a broker cancellation for
this operation, against this one frozen order? It answers from memory
alone and forgets nothing until the process ends.

TWO IDENTITIES, AND BOTH ARE LOAD-BEARING. A cancellation names an
OPERATION (`cancel_id`) and a RESOURCE (`target_broker_order_id`). They are
not interchangeable. The operation is what the durable layer refuses to
record twice, so it is the key here. The resource is what the venue will
actually act on, so it is FROZEN at grant and returned again by a
successful consume. Keying on the resource instead would make this a store
of which orders have been cancelled before -- broker evidence, which this
module must never hold, and which would also refuse a legitimate second
operation against an order that is still live.

WHY IT CANNOT BE DURABLE. Between durably recording the intent and sending
the request, the writing process holds additional in-memory knowledge --
"this has not been sent yet" -- and that knowledge licenses exactly one
attempt. After a restart the byte-identical durable record carries NONE of
it and means only "may or may not have been sent". So:

    NO code may infer permission to cancel merely from reading a durable
    cancellation intent back off disk.

A replayed intent is an obligation to reconcile, never a right to send.
That is why this module has no persistence of any kind, no constructor that
accepts prior state, and nothing that could turn a record into a token:
storing a permit would recreate exactly the durable permission the design
forbids.

THE INVARIANT.

    For one exact `cancel_id` in one registry, at most one permit is ever
    granted, at most one consume ever succeeds, and that consume returns
    exactly the one target frozen when the permit was granted.

CONSUME BEFORE THE SEND, AND THE TARGET COMES BACK OUT OF IT. The method is
named `consume_before_cancel` because the ordering is the safety property:
the right must be gone while the request is in flight, so a crash or a
concurrent caller cannot obtain a second right to send. It RETURNS the
frozen target rather than `None` so that the one-shot GRANTED -> CONSUMED
transition and the value to act on arrive together.

THE TOKEN'S TARGET IS PUBLICLY READABLE, AND THAT IS NOT A DEFECT. A
caller holding a granted permit can read `permit.target_broker_order_id`
before consuming anything, and reading it neither spends the permission
nor changes any state -- the right lives in this registry, not in the
object. So the return value is not a way of withholding the target. What
it is, is a single place a protected boundary can take its mutation
target FROM: one value, produced only by a transition that has already
happened, which a structural guard can require the broker call to use.

WHAT THAT DOES AND DOES NOT PROVE. This registry freezes the target and
refuses any token it did not itself issue. It CANNOT see what the caller
subsequently passes to a broker -- its authority ends when
`consume_before_cancel` returns. Proving that the request actually goes to
the returned target is the job of the future cancellation boundary, which
must use that return value as its sole target and prove it behaviourally.
Nothing here may be read as "the wrong order can no longer be cancelled".

NOT IDEMPOTENCY, AND NOT RETRY AUTHORISATION. A refused permit means "this
process may not send again", never "sending again would be harmless". No
broker outcome -- a timeout, a reset, a 404, a 429, a 5xx, a definitive
rejection, an ambiguous reply -- reaches this module or changes anything in
it. Re-sending after an unresolved outcome requires reconciliation, which
is a different layer's and is not implemented here.

NOTHING IS EVER EVICTED, AND THAT IS DELIBERATE. Entries are retained for
the life of the registry because forgetting a consumed operation would
silently re-grant it: an eviction policy here is a re-permission policy.
The cost is one small entry per cancellation operation a process performs,
bounded by process lifetime.

WHAT THIS DOES NOT OWN. The broker -- nothing here builds, sends or names a
request, and no venue client is importable from this module. Durable
storage -- it appends nothing, reads nothing and knows no sequence.
Recovery -- it imports no replay and cannot be hydrated. Global mutation
capability -- that is `MutationAuthority`'s, and a revoked process is
stopped by the lease that admits the operation, not by a second check here
that could only ever be a stale one. Execution exclusivity -- that is the
mutation lease's, which is re-acquirable by design where a permit is
one-shot by design. Whether the target is still live, already terminal, or
absent -- that is an exact broker read's, and no answer to it belongs in
this map.

UNWIRED (this slice). Nothing in production constructs one; a census test
pins ZERO production consumers. It is landed alone so the one-shot and
provenance arguments are settled before any broker path depends on them.
"""
from __future__ import annotations

import threading
import uuid as _uuid
from dataclasses import dataclass
from enum import Enum
from typing import Dict

__all__ = [
    "CancelPermitState",
    "CancelPermit",
    "CancelPermitError",
    "CancelPermitRegistry",
]


class CancelPermitState(Enum):
    """
    What this process knows about one cancellation operation's one attempt.

    THREE STATES, AND THE THIRD IS THE POINT. UNKNOWN and GRANTED alone
    would let a spent operation fall back to UNKNOWN and be granted again,
    which is the duplicate mutation this module exists to stop. CONSUMED is
    therefore terminal within a registry.

    NO OUTCOME MEMBER IS COMING. There is no acknowledged, rejected,
    ambiguous or unresolved member, because those describe what the venue
    did and belong to durable records and reconciliation. Admission and
    outcome are different questions, and a permit that could hold an
    outcome would invite "the venue rejected it, so re-permit it".
    """

    #: No permit has ever been granted for this operation in this registry.
    UNKNOWN = "unknown"
    #: A single-use permit exists, bound to one target, and is unspent.
    GRANTED = "granted"
    #: The permit was spent. Terminal -- no further permit is possible for
    #: this operation without a fresh registry.
    CONSUMED = "consumed"


class CancelPermitError(RuntimeError):
    """
    A cancellation-attempt right was requested or spent out of order.

    ONE TYPE, WITH THE OBSERVED STATE ATTACHED. Duplicate grant,
    consume-before-grant, duplicate consume and a token this registry never
    issued are all the same class of mistake -- an attempt to obtain a right
    this process does not have -- and callers that must tell them apart read
    the attributes, never the message. Parsing a message to decide whether a
    venue request may be sent would be the worst possible coupling.

    `RuntimeError` matches the base every other refusal in this layer uses,
    so existing handling is not surprised by a new hierarchy. It deliberately
    inherits from nothing broker-related and nothing storage-related: this is
    an in-memory admission refusal, not a venue rejection and not a write
    failure, and collapsing those would make three very different situations
    read alike.
    """

    def __init__(self, message: str, *, cancel_id: str,
                 target_broker_order_id: str,
                 state: CancelPermitState) -> None:
        super().__init__(message)
        #: The cancellation operation the refusal is about.
        self.cancel_id = cancel_id
        #: The order the refused request named. For a token this registry
        #: did not issue this is the CLAIMED target, not a stored one.
        self.target_broker_order_id = target_broker_order_id
        #: The state actually observed at refusal time.
        self.state = state


@dataclass(frozen=True, eq=False)
class CancelPermit:
    """
    Evidence that a permit was granted, and the exact pair it covers.

    FROZEN, AND CARRYING NO RIGHT OF ITS OWN. The right lives in the
    registry, not in this object, so copying or rebuilding a permit grants
    nothing: `consume_before_cancel` re-checks the registry under its lock
    every time and compares the object it stored. If the right lived here,
    two references to one permit would be two rights.

    `eq=False` IS A SAFETY SETTING, NOT A STYLE ONE. With dataclass equality
    a token rebuilt from the same two strings would compare equal to the one
    the registry issued, and any check written as `==` rather than `is`
    would accept it. Identity comparison is therefore the only equality this
    type has, so a value-equal impostor cannot be mistaken for the real
    token even by code that compares carelessly.

    FROZEN ALSO MEANS THE TARGET CANNOT MOVE. The whole point of binding the
    order here is that it is the value fixed at grant; a mutable field would
    let the thing being authorised change after it was authorised.
    """

    #: The cancellation operation this permit admits.
    cancel_id: str
    #: The one order it admits acting on. Frozen at grant.
    target_broker_order_id: str


@dataclass(frozen=True)
class _CancelPermitEntry:
    """
    One operation's admission state. Private: never returned to a caller.

    The token is retained rather than merely its values so that provenance
    is an identity question. It is kept after the permit is spent too --
    dropping it would make a consumed entry indistinguishable from a
    partially built one, and a registry that cannot tell those apart is one
    mutation away from re-permitting.
    """

    state: CancelPermitState
    target_broker_order_id: str
    token: CancelPermit


def _require_canonical_uuid(value: object, field: str) -> str:
    """
    Require canonical lower-case uuid TEXT, or raise `ValueError`.

    EXACT TYPE, NOT `isinstance`. A `str` subclass may override `__eq__`,
    `__hash__` or `__str__`, so the value used as a dictionary key need not
    behave like the value that was checked -- and these two identifiers ARE
    what the permit is about. `bool` is rejected before anything else
    because it is an `int` subclass. Nothing is ever coerced with `str()`:
    accepting a `uuid.UUID` object or anything with a `__str__` would let
    two spellings of one identity become two different map keys.

    CANONICAL, NOT MERELY PARSEABLE. `uuid.UUID` accepts upper case, braces
    and a `urn:uuid:` prefix, all of which denote the same value but are
    different TEXT. The durable layer stores the canonical spelling and
    compares text, so admitting a non-canonical one here would let a permit
    be keyed under a spelling the rest of the system will never use.

    A SECOND COPY OF A RULE THE DURABLE LAYER ALSO ENFORCES, on purpose.
    Importing the other module's private validator would be the first
    private cross-module import in this package and would drag a storage
    dependency into an admission primitive. The duplication is defended by a
    test that feeds one shared table of spellings to both and requires them
    to agree, so the copy cannot drift unnoticed.
    """
    if isinstance(value, bool) or type(value) is not str:
        raise ValueError(
            f"{field} must be an exact str carrying a uuid, got "
            f"{type(value).__name__}. Coercing an arbitrary object would "
            f"let anything with a __str__ name an order."
        )
    try:
        parsed = _uuid.UUID(value)
    except Exception:
        raise ValueError(
            f"{field} {value!r} is not a valid uuid. A malformed or "
            f"truncated identifier would name a different order, or none."
        ) from None
    if str(parsed) != value:
        raise ValueError(
            f"{field} {value!r} is not the CANONICAL spelling of that uuid "
            f"({str(parsed)!r}). Two spellings of one identity must not "
            f"become two admission entries."
        )
    return value


class CancelPermitRegistry:
    """
    The process-local record of which cancellations may still be sent once.

    PER-INSTANCE, NEVER CLASS-LEVEL. State is held on the instance so a
    fresh registry genuinely knows nothing -- the property that makes a
    process restart destroy permission, leaving the durable record to
    reconciliation. A module-level singleton or class attribute would make
    that false in tests and, worse, would survive re-instantiation in
    production.

    IT HOLDS NOTHING BUT ITS OWN MAP. No authority, no lease, no writer, no
    client. Whether this process may mutate at all is decided where an
    operation is admitted, and asking again here would be asking at a moment
    that has already passed by the time the answer is used. Adding those
    references would also create a second place capable of answering a
    question this object is not the owner of.

    Thread-safe: every check-and-transition happens under one lock, so N
    threads racing one operation produce exactly one winner. Different
    operations never contend semantically -- they share the lock only for
    the moment a dict entry is read and written. Nothing slow, blocking or
    re-entrant happens while it is held.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: Dict[str, _CancelPermitEntry] = {}

    # -- public API ------------------------------------------------------

    def state(self, cancel_id: str) -> CancelPermitState:
        """
        The state this registry holds for *cancel_id*.

        Provided so callers and tests can observe the machine without
        provoking a transition or parsing an error message. Reading state is
        not permission: only a granted permit, consumed once, is.

        It does NOT create an entry. A lazily stored UNKNOWN would be a
        lifecycle change caused by looking, and the difference between
        "never seen" and "seen and recorded as nothing" is exactly the kind
        of distinction that later becomes a bug.

        Raises:
            ValueError: *cancel_id* is not canonical uuid text.
        """
        key = _require_canonical_uuid(cancel_id, "cancel_id")
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return CancelPermitState.UNKNOWN
            return entry.state

    def grant(self, *, cancel_id: str,
              target_broker_order_id: str) -> CancelPermit:
        """
        Grant the one cancellation-attempt permit for *cancel_id*.

        KEYWORD-ONLY, AND THAT IS A SAFETY CHOICE. Both arguments are uuid
        text, so a positional call that transposed them would bind the
        permit to the wrong pair and every later check would faithfully
        enforce the wrong thing. Keywords make that transposition
        impossible to write by accident.

        Call this in the same flow that durably recorded the intent, and
        pass the values that were actually recorded -- never a parallel
        local copy, and never values taken from a replayed record, which
        carries no permission at all. This registry cannot check that for
        you: it holds no storage reference by design, so the ordering is the
        calling boundary's to prove.

        The returned token is the only one this registry will accept for
        this operation.

        Raises:
            ValueError: either identity is not canonical uuid text. No
                registry state changes.
            CancelPermitError: a permit was already granted (state GRANTED)
                or already spent (state CONSUMED) for this operation.
                `error.state` says which. A second operation against the
                same order is a different `cancel_id` and is not refused
                here.
        """
        key = _require_canonical_uuid(cancel_id, "cancel_id")
        target = _require_canonical_uuid(
            target_broker_order_id, "target_broker_order_id")

        token = CancelPermit(cancel_id=key, target_broker_order_id=target)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                raise CancelPermitError(
                    f"cancellation permit for operation {key!r} is already "
                    f"{existing.state.value}; refusing a second permit. "
                    f"Acting again on an operation this process has already "
                    f"permitted requires reconciliation, not another permit.",
                    cancel_id=key, target_broker_order_id=target,
                    state=existing.state)
            self._entries[key] = _CancelPermitEntry(
                state=CancelPermitState.GRANTED,
                target_broker_order_id=target,
                token=token,
            )
        return token

    def consume_before_cancel(self, permit: CancelPermit) -> str:
        """
        Spend the permit BEFORE the request is issued, and return its target.

        The ordering is the safety property, not a style preference: the
        right must be gone while the request is in flight, so that a crash
        or a concurrent caller cannot obtain a second right to act on the
        same operation.

        THE RETURN VALUE IS THE CONTRACT. It is the target this registry
        froze at grant, and it is the value the caller must act on -- not the
        field of the token it happens to be holding, and not a local
        variable from earlier in the flow.

        THIS DOES NOT MAKE THE TARGET SECRET. `permit.target_broker_order_id`
        is readable from the moment the permit exists, and reading it
        consumes nothing. What returning it here buys is narrower and
        honest: this registry produces the value only from a transition
        that has already succeeded, so a boundary written as

            target_to_cancel = registry.consume_before_cancel(permit)
            client.cancel_order(target_to_cancel)

        has exactly one mutation-target source, and a structural guard can
        require the broker argument to be that name. Nothing here prevents
        other code from reading the field, calling a broker without
        consuming, or ignoring the return -- that is the boundary's to
        enforce, and it is not enforced yet.

        WHAT THE RETURN VALUE IS NOT. It is not an authority on what the
        target is: an exact read established that and the durable record
        fixed it, and this merely hands back what was frozen. Presenting it
        to this registry again grants nothing -- the right was spent here.

        Raises:
            ValueError: *permit* is not exactly a `CancelPermit`, or carries
                an identity that is not canonical uuid text. No registry
                state changes.
            CancelPermitError: nothing was granted for this operation (state
                UNKNOWN), it was already spent (state CONSUMED), or the
                token is not the one this registry issued. `error.state`
                says which.
        """
        # EXACT TYPE, NOT `isinstance`, AND NOT DUCK TYPING. A subclass or a
        # stand-in exposing the same two attributes would be accepted by a
        # structural check, and the whole provenance argument rests on this
        # being the object the registry itself created.
        if type(permit) is not CancelPermit:
            raise ValueError(
                f"permit must be a CancelPermit, got {permit!r} of type "
                f"{type(permit).__name__}. An object that merely looks like "
                f"one carries no evidence that this registry issued it."
            )
        key = _require_canonical_uuid(permit.cancel_id, "cancel_id")
        claimed = _require_canonical_uuid(
            permit.target_broker_order_id, "target_broker_order_id")

        with self._lock:
            entry = self._entries.get(key)
            if entry is None or entry.state is not CancelPermitState.GRANTED:
                observed = (CancelPermitState.UNKNOWN if entry is None
                            else entry.state)
                raise CancelPermitError(
                    f"no unspent cancellation permit for operation {key!r} "
                    f"(state {observed.value}); refusing. A permit is spent "
                    f"once, before the request.",
                    cancel_id=key, target_broker_order_id=claimed,
                    state=observed)

            # PROVENANCE IS OBJECT IDENTITY. `is`, never `==`: a token
            # rebuilt from the same two strings is a different object and
            # must be refused, because possessing the values is not evidence
            # of having been granted anything. `CancelPermit` sets
            # `eq=False` so that even a careless `==` here could not accept
            # an impostor, but the check is written explicitly rather than
            # relying on that.
            if entry.token is not permit:
                raise CancelPermitError(
                    f"the permit presented for operation {key!r} is not the "
                    f"one this registry issued; refusing. Holding the right "
                    f"values is not evidence of having been granted them.",
                    cancel_id=key, target_broker_order_id=claimed,
                    state=entry.state)

            # Defence in depth. The identity check above already implies
            # this, because the stored token was built from the stored
            # target -- but if some future change ever let the two drift,
            # the safe answer is to refuse rather than to act on whichever
            # one happened to be read.
            if entry.target_broker_order_id != permit.target_broker_order_id:
                raise CancelPermitError(
                    f"the permit for operation {key!r} was granted against a "
                    f"different order than the one it now names; refusing "
                    f"rather than choosing between them.",
                    cancel_id=key, target_broker_order_id=claimed,
                    state=entry.state)

            self._entries[key] = _CancelPermitEntry(
                state=CancelPermitState.CONSUMED,
                target_broker_order_id=entry.target_broker_order_id,
                token=entry.token,
            )
            # RETURNED FROM THE STORED ENTRY, NOT FROM THE CALLER'S OBJECT.
            # They are equal here by construction; reading the stored one is
            # what makes this method the source of the target rather than a
            # pass-through for a value the caller already had.
            return entry.target_broker_order_id
