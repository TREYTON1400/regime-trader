"""
cancel_boundary.py

One protected cancellation attempt against one broker order (audit F17).

WHAT THIS SEQUENCES. Read the target, refuse unless it is live, commit the
intent durably, take the one-shot permission, spend it, and call the
injected mutation callable exactly once with the target that permission
handed back. Every step exists to make one sentence true:

    the request that reaches the venue names the order this process
    durably committed to cancelling, and it is sent at most once

THE TARGET CHAIN IS THE POINT, and it is a chain rather than a check
because no single assertion can hold it. Each link is the source of the
next:

    the caller's target  ==  lookup.broker_order_id
                         ->  the PREPARED record's target
                         ->  the permit's frozen target
                         ->  the value consuming that permit returns
                         ->  the sole argument to the mutation callable

THE FIRST LINK IS AN EQUALITY AND THE REST ARE ASSIGNMENTS, and the
difference is deliberate. An identified lookup result must name the very
order that was asked about, checked before anything else happens; a
result naming a different order is refused outright. Everything after
that is sourced from the link before it rather than re-derived, so no
later step can disagree with what was durably committed.

Both halves are required and neither substitutes for the other. Without
the equality the chain is internally perfect and anchored to nothing --
an adapter that answered about order B would have this process durably
commit to, permit and cancel B while the caller was asking about A.
Without the assignments the equality is a claim about a moment rather
than about what was recorded, and a defect reintroducing the caller's
own local -- a stale name, a shadowed one -- would be cancelling an
order this process never recorded, which the journal would only notice
when the outcome was written, after the venue acted.

So the caller's `target_broker_order_id` is read for exactly two things:
asking the lookup about it, and proving the answer is about it. It is
never the value that flows onward.

THIS IS NOT BROKER CODE. No client, no SDK, no HTTP, no status strings.
The lookup and the mutation arrive as callables and the lookup answers in
`CancelTargetLookup`, a value this module defines. That is not tidiness:
the broker layer imports the vendor SDK at module scope, so depending on
its result type would drag the whole vendor surface into a mutation
boundary and make every "no broker dependency" claim false. Deciding
whether a venue status means "dead" is the adapter's, next to the status
tables that already exist; deciding what may be cancelled and in what
order is this module's.

WHAT IT DOES NOT OWN, and must not be read as owning:

  * THE LEASE. `cancel()` must be called while the caller holds the
    process-wide mutation lease, because the lookup's verdict is only
    worth acting on if nothing else can mutate between reading and
    sending. Nothing here acquires or verifies one. It is a call
    contract, not an enforced fact.
  * AUTHORITY. This module neither reads nor revokes mutation authority.
    A caller that sees AMBIGUOUS, or an exception raised after the
    mutation callable was entered, must revoke before releasing the
    lease. This module makes no claim that a later unsafe mutation is
    prevented, because it implements nothing that would prevent one.
  * WHETHER THE CALLABLE REACHED THE VENUE. Only the callable knows, and
    a caller that must distinguish "spent but never sent" from "sent and
    the outcome write failed" has to record that itself, on entry, in its
    own frame. The two leave identical durable state and identical
    exception types, so nothing here can tell them apart afterwards.
  * TERMINALITY AFTER THE FACT. An accepted cancellation request is not a
    cancelled order. Establishing what became of the target is a read,
    and it belongs to reconciliation.

ONE ATTEMPT, NEVER TWO. The callable is invoked at most once on every
path. There is no loop, no re-call in an exception handler, and no status
that earns an exception -- not 429, not a timeout, not a 5xx, not a 404.
Re-sending a mutation whose outcome is unknown is the hazard the whole
audit exists to bound.

UNWIRED (this slice). Nothing in production constructs one; a census test
pins ZERO production callers. It is landed alone so the ordering argument
-- which is the whole of its value -- is settled before any path depends
on it.
"""
from __future__ import annotations

import uuid as _uuid
from enum import Enum
from typing import Callable, NamedTuple, Optional

from core.cancel_permit import CancelPermitRegistry
from core.mutation_journal_record import (
    CancelJournalState,
    CancelPreparedRecord,
    CancelTransitionRecord,
    JOURNAL_SCHEMA,
    JournalMode,
    Observation,
    SEQ_UNASSIGNED,
)
from core.mutation_journal_session import JournalSession

__all__ = [
    "CancelTargetDisposition",
    "CancelTargetLookup",
    "CancelDisposition",
    "CancelOutcome",
    "CancelBoundaryError",
    "CancelBoundary",
]


#: Statuses a MUTATION may be refused with and still be known never to have
#: applied. Identical to the submission layer's set, and identical for the
#: same reason: these four mean the venue rejected the request outright.
#: EVERYTHING ELSE IS AMBIGUOUS -- 404 included, and 409, 429, every 5xx,
#: timeouts and resets -- because for a mutation an unclear answer does not
#: mean nothing happened.
CANCEL_REJECTED_STATUSES: frozenset = frozenset({400, 401, 403, 422})

#: Ceiling on diagnostic prose, matching the record layer's own limit.
MAX_NOTE_TEXT: int = 200


class CancelTargetDisposition(Enum):
    """
    What a read established about the order a cancellation would target.

    BROKER-NEUTRAL ON PURPOSE. These are not venue statuses and not a
    vendor enum; they are the five answers this boundary can act on. The
    adapter that performs the real read decides which one a venue reply
    maps to, because the status tables that know "dead" already live
    beside the client and duplicating them here would be a second
    terminality policy free to drift from the first.
    """

    #: The order exists and can still fill. The ONLY value that proceeds.
    ACTIVE = "active"
    #: The order exists and is already dead. No cancellation exists to
    #: make, so no record, no permission and no request.
    TERMINAL = "terminal"
    #: The venue reported no such order. NOT terminality -- see the class
    #: docstring on `CancelBoundary`. Nothing is inferred from it.
    ABSENT = "absent"
    #: The read did not establish anything.
    INCONCLUSIVE = "inconclusive"
    #: The read failed in a way that will not resolve by repeating it.
    PERMANENT_FAILURE = "permanent_failure"


#: The dispositions that name a specific order, and therefore must carry a
#: canonical id. The rest must carry none: a result claiming to know an id
#: it could not have read is the shape of a fabricated verdict.
_IDENTIFIED_DISPOSITIONS = frozenset({
    CancelTargetDisposition.ACTIVE,
    CancelTargetDisposition.TERMINAL,
})


class CancelTargetLookup(NamedTuple):
    """
    The neutral facts a read hands back. Built by the caller's adapter.

    MINIMAL BY CONSTRUCTION. No order object, no client, no session, no
    status text, no retry metadata. The boundary needs to know whether it
    may proceed, against which canonical identity, and what to record as
    diagnostics -- and anything more would be a vendor model arriving
    through the back door.

    `broker_order_id` IS THE LOOKUP'S SPELLING OF THE ORDER THAT WAS
    ASKED ABOUT -- never another order. The read reports the identity it
    was issued for, and the record written from this value is what every
    later comparison uses, so this field may differ from the caller's
    argument in provenance but NOT in identity: an identified result
    whose id is not the requested one is refused before any durable byte.
    That refusal is not a formality. This type is a `NamedTuple` this
    module defines, constructible by anyone, and the adapter that will
    build one from a broker read does not exist yet; "the adapter would
    never name another order" is exactly the assumption a boundary should
    not be resting a DELETE on. It is validated on arrival, not trusted.
    """

    disposition: CancelTargetDisposition
    broker_order_id: Optional[str] = None
    observation: Optional[Observation] = None


class CancelDisposition(Enum):
    """
    What this boundary did, which is not the same as what the venue did.

    `MUTATED` says a request was issued and an outcome recorded; the
    outcome itself is the `CancelJournalState` beside it. The other four
    say no cancellation operation was ever created -- no identity, no
    durable record, no permission, no request.

    DELIBERATELY ABSENT: anything meaning the target is now dead, safe to
    replace, or safe to retry. No member of this enum is evidence about
    the order.
    """

    MUTATED = "mutated"
    TARGET_TERMINAL = "target_terminal"
    TARGET_ABSENT = "target_absent"
    LOOKUP_INCONCLUSIVE = "lookup_inconclusive"
    LOOKUP_PERMANENT_FAILURE = "lookup_permanent_failure"


class CancelOutcome(NamedTuple):
    """
    What one `cancel()` call did, in the narrowest terms that are true.

    `state` IS THE MUTATION'S OUTCOME, NEVER THE ORDER'S.
    `ACKNOWLEDGED` means the venue accepted the cancellation REQUEST. It
    does not mean the order is cancelled, dead or unable to fill -- an
    order can sit in `pending_cancel` and still fill. There is
    deliberately no field, and no accessor, from which terminality or a
    licence to resubmit could be read.

    `state` and `cancel_id` are None unless `disposition` is `MUTATED`,
    because the other paths create no operation at all.
    """

    disposition: CancelDisposition
    state: Optional[CancelJournalState] = None
    cancel_id: Optional[str] = None
    target_broker_order_id: Optional[str] = None
    exception: Optional[BaseException] = None
    observation: Optional[Observation] = None


class CancelBoundaryError(RuntimeError):
    """
    The boundary was given something it must not act on.

    FOR INVARIANT VIOLATIONS ONLY. Ordinary venue answers -- a refusal, an
    ambiguous reply, an order already dead -- are RESULTS, because they
    are things that legitimately happen and the caller must handle each
    differently. This type is for inputs that are wrong: a session that is
    not the one that was opened, a live journal, a lookup result that
    contradicts itself. Raising is the only safe answer to those, because
    proceeding would mean acting on a claim nothing established.

    `RuntimeError` matches every other refusal in this layer, so existing
    handling is not surprised by a new hierarchy.
    """


def _require_canonical_uuid(value: object, field: str) -> str:
    """
    Require canonical lower-case uuid TEXT, or raise `CancelBoundaryError`.

    EXACT TYPE, NOT `isinstance`. A `str` subclass may override `__eq__`
    or `__hash__`, so the value compared later need not be the value
    checked here -- and this value becomes the durable record's identity.
    `bool` is rejected first because it is an `int` subclass. Nothing is
    coerced with `str()`: accepting a `uuid.UUID` or anything with a
    `__str__` would let two spellings of one order become two identities.

    CANONICAL, NOT MERELY PARSEABLE, for the reason the record layer gives
    -- upper case, braces and a `urn:uuid:` prefix all denote the same
    value but are different TEXT, and text is what is stored and compared.

    THE RECORD LAYER WILL CHECK AGAIN, and that is the intent. This is a
    boundary-local gate so a malformed identity is refused before any
    durable byte, not a replacement for the durable rule.
    """
    if isinstance(value, bool) or type(value) is not str:
        raise CancelBoundaryError(
            f"{field} must be an exact str carrying a uuid, got "
            f"{type(value).__name__}. Coercing an arbitrary object would "
            f"let anything with a __str__ name an order."
        )
    try:
        parsed = _uuid.UUID(value)
    except Exception:
        raise CancelBoundaryError(
            f"{field} {value!r} is not a valid uuid. A malformed or "
            f"truncated identifier would name a different order, or none."
        ) from None
    if str(parsed) != value:
        raise CancelBoundaryError(
            f"{field} {value!r} is not the CANONICAL spelling of that uuid "
            f"({str(parsed)!r})."
        )
    return value


def _http_status(exc: BaseException) -> Optional[int]:
    """
    The HTTP status an exception carries, or None. Broker-neutral.

    ATTRIBUTE INSPECTION, NOT A VENDOR TYPE. This module must not import
    the broker's exception classes, so it reads the attribute the venue's
    errors are known to expose and gives up quietly when there is none.
    Giving up means AMBIGUOUS, which is the safe direction: an
    unrecognised failure must never be read as a definitive refusal.

    NOTHING HERE MAY RAISE. It runs while classifying a failure that has
    already happened, and an exception thrown from a diagnostic would
    replace a real outcome with a reporting bug.
    """
    for attr in ("status_code", "http_status", "code"):
        try:
            value = getattr(exc, attr, None)
        except BaseException:                             # noqa: BLE001
            continue
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
    return None


def _broker_code(exc: BaseException) -> Optional[int]:
    """The venue's own error code, if the exception exposes one plainly."""
    try:
        value = getattr(exc, "code", None)
    except BaseException:                                 # noqa: BLE001
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _note(text: str) -> str:
    """Bounded diagnostic prose. Never the exception's own message."""
    if len(text) <= MAX_NOTE_TEXT:
        return text
    return text[:MAX_NOTE_TEXT - 3] + "..."


class CancelBoundary:
    """
    Sequences one protected cancellation. PAPER journals only.

    CONSTRUCTED WITH WHAT IT MUST NOT CREATE. The journal session is
    opened elsewhere -- obtaining one is a startup decision this class
    must not make for itself -- and the permit registry is process-wide,
    so a private one would forget every consumed identity and re-permit
    it. Both are injected, neither is closed here.

    THE MODE CHECK IS THIS SLICE'S ONLY LIVE DEFENCE. A future protected
    caller will also require its client to have resolved to PAPER, and
    that check is the one that knows where orders actually go. But no such
    caller exists yet, so a journal-mode gate at construction is what
    stands between a directly-constructed boundary and a live mutation
    path. It costs no broker import and it fails closed.
    """

    def __init__(self, session: JournalSession,
                 registry: CancelPermitRegistry,
                 *, logger: object = None) -> None:
        """
        Take an already-open PAPER session and an existing registry.

        PROVENANCE IS CHECKED, NOT ASSUMED, exactly as the submission
        boundary checks it. `JournalSession` is a NamedTuple, so a
        hand-built one that `open_journal_session` would never have
        returned must not become this object's journal authority, and a
        SUBCLASS satisfies `isinstance` while being free to carry any
        origin and replay its author chose. `type(...) is` cannot be
        satisfied by a subclass.

        Raises:
            CancelBoundaryError: the session is not exactly a
                `JournalSession`, is not internally consistent, is not a
                PAPER journal, or the registry is not a
                `CancelPermitRegistry`.
        """
        if type(session) is not JournalSession:
            raise CancelBoundaryError(
                f"session must be exactly a JournalSession, got "
                f"{type(session).__name__}. A subclass can carry any origin "
                f"its author chose, and this object is about to write "
                f"durable bytes through the writer it holds."
            )
        try:
            session.validate()
        except Exception as exc:
            raise CancelBoundaryError(
                f"the session is not one open_journal_session would have "
                f"returned: {exc}"
            ) from exc
        if not isinstance(registry, CancelPermitRegistry):
            raise CancelBoundaryError(
                f"registry must be a CancelPermitRegistry, got "
                f"{type(registry).__name__}."
            )

        # PAPER ONLY, AND CHECKED AT CONSTRUCTION. Later is too late: a
        # caller that has already assembled a flow around this object
        # should not discover at the send that it was never allowed.
        mode = session.writer.mode
        if mode is not JournalMode.PAPER:
            raise CancelBoundaryError(
                f"this journal is {getattr(mode, 'value', mode)!r}; the "
                f"cancellation boundary refuses any journal that is not "
                f"PAPER. Live trading is not authorised."
            )

        self._session = session
        self._registry = registry
        self._logger = logger

    # -- helpers ---------------------------------------------------------

    def _require_lookup(self, result: object,
                        requested: str) -> CancelTargetLookup:
        """
        Refuse a lookup result that contradicts itself or names another order.

        THE CALLABLE IS INJECTED, SO THE RESULT IS AN INPUT. An adapter
        bug -- or a stand-in built by hand -- could report ACTIVE while
        naming no order, or report ABSENT while carrying one. Either would
        put a claim nothing established at the head of the target chain,
        so both are refused before a single durable byte.

        AND IT COULD NAME A DIFFERENT ORDER. That is the same class of
        defect and the only one whose cost is a cancellation sent against
        an order nobody asked about, so *requested* is passed in and every
        identified result must agree with it. Without this the chain below
        is internally perfect and anchored to nothing: the caller's
        argument would be read once, to ask the question, and then no
        answer about any order could be refused for being about the wrong
        one.
        """
        if type(result) is not CancelTargetLookup:
            raise CancelBoundaryError(
                f"lookup must return a CancelTargetLookup, got "
                f"{type(result).__name__}. An object that merely looks like "
                f"one carries no evidence that a read produced it."
            )
        if type(result.disposition) is not CancelTargetDisposition:
            raise CancelBoundaryError(
                f"lookup disposition must be a CancelTargetDisposition, got "
                f"{type(result.disposition).__name__}."
            )
        if result.disposition in _IDENTIFIED_DISPOSITIONS:
            if result.broker_order_id is None:
                raise CancelBoundaryError(
                    f"a {result.disposition.value!r} lookup names no order. "
                    f"A disposition that claims the order was read must "
                    f"carry the canonical id it was read under."
                )
            _require_canonical_uuid(result.broker_order_id, "broker_order_id")
            # THE ANSWER MUST BE ABOUT THE ORDER THAT WAS ASKED ABOUT.
            # EXACT STRING EQUALITY, AND NOTHING IS REPARSED: both sides
            # have just been through `_require_canonical_uuid`, so each is
            # an exact `str` in the one canonical spelling of its uuid, and
            # two equal uuid identities are therefore necessarily equal
            # text. Comparing parsed values instead would accept a
            # non-canonical spelling that the validators have already
            # refused, and casefolding or trimming would accept text no
            # canonical id can have.
            if result.broker_order_id != requested:
                raise CancelBoundaryError(
                    f"a {result.disposition.value!r} lookup answered about a "
                    f"different order: asked about {requested!r}, told about "
                    f"{result.broker_order_id!r}. An answer about another "
                    f"order is not an answer about this one -- acting on it "
                    f"would cancel an order nobody asked to cancel, or treat "
                    f"another order's death as this one's."
                )
        elif result.broker_order_id is not None:
            raise CancelBoundaryError(
                f"a {result.disposition.value!r} lookup carries a broker "
                f"order id. Nothing was established about a specific order, "
                f"so naming one would be evidence this read does not have."
            )
        if result.observation is not None and \
                type(result.observation) is not Observation:
            raise CancelBoundaryError(
                f"lookup observation must be an Observation or None, got "
                f"{type(result.observation).__name__}."
            )
        return result

    def _classify(self, exc: BaseException) -> "tuple":
        """
        Map a failed mutation onto a state plus its evidence.

        CONSERVATIVE BY CONSTRUCTION, and identical in shape to the
        submission layer's rule because the hazard is identical. REJECTED
        is reserved for the four statuses that mean the venue refused the
        request outright. Everything else -- 404 included, and 409, 429,
        every 5xx, timeouts, resets and anything unrecognised -- is
        AMBIGUOUS, because a lost or unclear answer to a MUTATION does not
        mean the mutation was lost.
        """
        status = _http_status(exc)
        definitive = status is not None and status in CANCEL_REJECTED_STATUSES
        state = (CancelJournalState.REJECTED if definitive
                 else CancelJournalState.AMBIGUOUS)
        observation = Observation(
            http_status=status,
            broker_code=_broker_code(exc),
            exception_type=type(exc).__name__,
            note=_note("cancellation failed with HTTP %s" % status
                       if status is not None
                       else "cancellation failed with no HTTP status"),
        )
        return state, observation

    def _log(self, level: str, message: str, *args: object) -> None:
        """Best effort. A logging failure must not change an outcome."""
        if self._logger is None:
            return
        try:
                                    # noqa: E117 - kept flat on purpose
            getattr(self._logger, level)(message, *args)
        except BaseException:                             # noqa: BLE001
            pass

    def _append_transition(self, *, prepared: CancelPreparedRecord,
                           state: CancelJournalState,
                           now: object,
                           observation: Optional[Observation]) -> None:
        """
        Append exactly one outcome out of PREPARED.

        EVERY IDENTITY COMES FROM THE DURABLE RECORD, never from a local
        that happens to hold the same value. The journal assigns the
        sequence under the lock that orders the append, so nothing here
        reads or carries one.
        """
        record = CancelTransitionRecord(
            journal_schema=JOURNAL_SCHEMA,
            cancel_id=prepared.cancel_id,
            target_broker_order_id=prepared.target_broker_order_id,
            seq=SEQ_UNASSIGNED,
            prev_state=CancelJournalState.PREPARED,
            state=state,
            transition_at=now,
            last_observation=observation,
        )
        self._session.writer.append_cancel_transition_at_next_seq(record)

    # -- public API ------------------------------------------------------

    def cancel(self, *, target_broker_order_id: str,
               now: object,
               lookup: Callable[[str], CancelTargetLookup],
               mutate: Callable[[str], None]) -> CancelOutcome:
        """
        Cancel one order at most once, or establish that none should be.

        CALL THIS WHILE HOLDING THE MUTATION LEASE. Nothing here acquires
        or verifies one, and the read below is only worth acting on if no
        other mutation can run between it and the send.

        `mutate` IS CALLED AT MOST ONCE, with the target this boundary
        selected. A caller that must know whether the venue was reached
        should record that inside its own `mutate`, on entry, in its own
        frame -- this method cannot tell it afterwards, because a failure
        before the send and a failed outcome write leave identical durable
        state.

        Args:
            target_broker_order_id: The order to cancel, as canonical
                lower-case uuid text. Used to call *lookup*, and to
                require that an identified answer is about this order.
                It is never the value that flows onward into the record,
                the permit or the request.
            now: Aware UTC datetime for both records. Supplied, never read
                from a clock here.
            lookup: Called exactly once, with *target_broker_order_id*.
                Must return a `CancelTargetLookup`, and an ACTIVE or
                TERMINAL one must name that same order.
            mutate: Called at most once, with the target the consumed
                permit returned. Whatever it raises is classified, never
                translated.

        Returns:
            CancelOutcome: `MUTATED` with the recorded state, or one of
            the four no-operation dispositions.

        Raises:
            CancelBoundaryError: an input was unusable -- including an
                ACTIVE or TERMINAL lookup result naming an order other
                than *target_broker_order_id*, which is an adapter
                contradiction and never a disposition. Nothing durable
                was written unless the message says otherwise.
            MutationJournalError / JournalRecordError: a durable append
                failed. If this is raised after *mutate* was entered, the
                venue may already have acted and the caller must treat it
                that way.
            CancelPermitError: permission was refused.
            BaseException: whatever *mutate* raised is classified and
                recorded, then the outcome is returned rather than raised.
        """
        requested = _require_canonical_uuid(
            target_broker_order_id, "target_broker_order_id")
        if not callable(lookup):
            raise CancelBoundaryError(
                f"lookup must be callable, got {lookup!r}.")
        if not callable(mutate):
            raise CancelBoundaryError(
                f"mutate must be callable, got {mutate!r}.")

        # 1. THE ONE DECISIVE READ. Performed here rather than accepted as
        # an argument: a result computed before this call could describe a
        # target that has since moved, and a caller could supply one that
        # no read produced.
        found = self._require_lookup(lookup(requested), requested)

        # 2. ONLY A LIVE ORDER HAS A CANCELLATION TO MAKE. The other four
        # answers create no identity, no record, no permission and no
        # request. ABSENT in particular is NOT terminality: the contract
        # that would make a by-id absence mean "gone" is unverified, so
        # nothing is inferred from it.
        if found.disposition is not CancelTargetDisposition.ACTIVE:
            return CancelOutcome(
                disposition=_NO_OPERATION[found.disposition],
                state=None,
                cancel_id=None,
                target_broker_order_id=(found.broker_order_id
                                        if found.broker_order_id is not None
                                        else requested),
                exception=None,
                observation=found.observation,
            )

        # 3. THE OPERATION BEGINS HERE, AND ONLY HERE. Minting earlier
        # would burn an identity for every read that decided nothing.
        cancel_id = str(_uuid.uuid4())

        # 4. The draft. THE TARGET IS THE LOOKUP'S OWN VALUE, already
        # proven to be the requested identity by `_require_lookup`. The
        # caller's argument is not read again from this point on: the
        # equality was established above, so re-deriving the target from
        # it here would only create a second source for one fact.
        draft = CancelPreparedRecord(
            journal_schema=JOURNAL_SCHEMA,
            cancel_id=cancel_id,
            target_broker_order_id=found.broker_order_id,
            account_fingerprint=self._session.writer.fingerprint,
            mode=self._session.writer.mode,
            created_at=now,
            seq=SEQ_UNASSIGNED,
        )

        # 5. DURABLE FIRST. A raise here means no permission was ever
        # created, so nothing can be sent for this operation.
        prepared = self._session.writer.append_cancel_prepared_at_next_seq(
            draft)

        # 6. Permission, only now, and BOUND TO WHAT WAS PERSISTED. Both
        # arguments come off the returned record rather than off the
        # locals that happen to hold the same values, so the permit is
        # mechanically tied to the durable intent.
        permit = self._registry.grant(
            cancel_id=prepared.cancel_id,
            target_broker_order_id=prepared.target_broker_order_id,
        )

        # 7-8. Spend it, then send. NOTHING GOES BETWEEN THESE TWO LINES.
        # The right must be gone while the request is in flight, and the
        # value the registry hands back is the only target that reaches
        # the callable.
        target_to_cancel = self._registry.consume_before_cancel(permit)
        try:
            mutate(target_to_cancel)
        except BaseException as exc:
            # BaseException, NOT Exception. A KeyboardInterrupt landing
            # after the callable was entered leaves the outcome exactly as
            # unknown as a timeout does, and recording it as anything less
            # would be a claim about the venue.
            state, observation = self._classify(exc)
            self._log("warning", "F17 cancellation %s for %s: %s",
                      state.value, prepared.cancel_id, exc)
            self._append_transition(prepared=prepared, state=state, now=now,
                                    observation=observation)
            return CancelOutcome(
                disposition=CancelDisposition.MUTATED,
                state=state,
                cancel_id=prepared.cancel_id,
                target_broker_order_id=prepared.target_broker_order_id,
                exception=exc,
                observation=observation,
            )

        # 9. The venue accepted the REQUEST. It says nothing about what
        # became of the order, and nothing here may be read as saying so.
        self._append_transition(
            prepared=prepared, state=CancelJournalState.ACKNOWLEDGED,
            now=now, observation=None)
        return CancelOutcome(
            disposition=CancelDisposition.MUTATED,
            state=CancelJournalState.ACKNOWLEDGED,
            cancel_id=prepared.cancel_id,
            target_broker_order_id=prepared.target_broker_order_id,
            exception=None,
            observation=None,
        )


#: The no-operation answer for each disposition that does not proceed.
#: A mapping rather than a chain of branches so a new disposition cannot
#: silently fall through to "proceed".
_NO_OPERATION = {
    CancelTargetDisposition.TERMINAL: CancelDisposition.TARGET_TERMINAL,
    CancelTargetDisposition.ABSENT: CancelDisposition.TARGET_ABSENT,
    CancelTargetDisposition.INCONCLUSIVE:
        CancelDisposition.LOOKUP_INCONCLUSIVE,
    CancelTargetDisposition.PERMANENT_FAILURE:
        CancelDisposition.LOOKUP_PERMANENT_FAILURE,
}
