"""
submission_boundary.py

Local sequencing for one broker mutation: durable record, one-time
permission, exactly one send (audit F17-5).

WHAT THIS OWNS. One question, asked once per submission: has a durable
record of EXACTLY this mutation been written, and does this process still
hold its one-time right to send it? Only when both are true does the
injected mutation callable run, and it runs once.

    stable OrderIntent
    -> PreparedRecord (which DERIVES the client_order_id)
    -> stamp that exact id onto the caller's request
    -> the request still matches the record
    -> durable PREPARED
    -> grant the one first-submit permit
    -> consume it
    -> the request STILL matches the record
    -> one call to the mutation callable
    -> exactly one outcome transition

UNWIRED BY DESIGN (this slice). Nothing in production constructs this
class; a census test pins ZERO production consumers. The ordering above is
the part worth reviewing calmly, and it is fully observable with a real
journal, a real registry and a fake mutation callable -- none of it needs a
venue. Wiring it into `OrderExecutor`'s eight submission sites is a
separate, much riskier change, and separating the two means the ordering
contract is settled before any live submission path moves.

WHAT IT DOES NOT OWN. Identity minting (the decision layer's), journal
creation and `allow_create` (startup's), permit-registry creation (the
caller's), pricing, sizing, risk approval, quotes, retry policy, broker
client construction, and reconciliation. It coordinates; it decides
nothing about the trade.

RECONCILIATION STOPS AT AMBIGUOUS. This module never looks an order up,
never transitions to LOOKUP_REPORTED_ABSENT, UNRESOLVED or CLOSED, and
never resubmits. An ambiguous outcome is a complete, durable, honest
answer -- "the request may or may not have been applied, and here is the
evidence we observed". Establishing what actually happened needs an exact
`client_order_id` lookup, which belongs to a later unit.

WHY THE ORDER IS THE SAFETY PROPERTY. Each step exists to make the step
after it survivable:

  * PREPARED BEFORE PERMISSION, because a permit for an identity with no
    durable record is a right nothing can reconcile. `grant` says so
    directly: call it "in the same process flow that durably wrote
    PREPARED -- never from a replayed record".
  * PERMISSION BEFORE SEND, and CONSUMED before rather than after, so the
    right is already spent while the request is in flight. A crash
    mid-flight then leaves a PREPARED obligation, never a second right.
  * EXACTLY ONE SEND, because `client_order_id` is a CORRELATION identity,
    not an idempotency key, and Alpaca's duplicate-id semantics are
    undocumented. Nothing here makes a resubmission safe.

THE CONSUME-TO-SEND WINDOW IS UNCLOSEABLE, AND IS NOT PRETENDED OTHERWISE.
Between `consume_before_send` returning and the bytes reaching the venue
the process can die, and the durable evidence is then a PREPARED record and
nothing else. That is the honest reading: F17-3a rejected a `SUBMITTING`
state precisely because recording it before the call leaves the identical
window and recording it after is meaningless. A restart treats such a
record as a reconciliation obligation, NEVER as licence to resubmit.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Optional

from core.journal_identity import JournalProvenanceBinding
from core.mutation_journal_record import (
    SEQ_UNASSIGNED,
    JournalOrderType,
    JournalSide,
    JournalState,
    JournalTimeInForce,
    Observation,
    PreparedRecord,
    new_prepared_record,
    new_transition_record,
)
from core.mutation_journal_session import JournalSession
from core.order_intent import OrderIntent
from core.submission_permit import SubmissionPermitRegistry

__all__ = [
    "SubmissionBoundaryError",
    "RequestDriftError",
    "SUBMISSION_REJECTED_STATUSES",
    "DRIFT_CHECKED_FIELDS",
    "SubmissionOutcome",
    "SubmissionBoundary",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SubmissionBoundaryError(RuntimeError):
    """
    The submission sequence was refused BEFORE the broker was called.

    DISTINCT FROM AN OUTCOME, and the distinction is the whole point. A
    `SubmissionOutcome` reports what the venue did. This exception reports
    that the venue was never asked, because a local invariant failed first.
    Collapsing the two would let "we refused to send" and "the send failed"
    read alike, and only one of them leaves a broker order possible.

    IT DOES NOT MEAN THE JOURNAL IS CLEAN. If this is raised after PREPARED
    was durably written, that record stands and is an honest reconciliation
    obligation. `prepared` says whether that happened.
    """

    def __init__(self, message: str, *, client_order_id: Optional[str] = None,
                 prepared: bool = False) -> None:
        super().__init__(message)
        #: Identity the refusal is about, when one had been derived.
        self.client_order_id = client_order_id
        #: True iff a PREPARED record was durably written before the refusal.
        self.prepared = prepared


class RequestDriftError(SubmissionBoundaryError):
    """
    The broker request no longer matches the record that describes it.

    ALPACA REQUEST OBJECTS ARE MUTABLE -- verified, not assumed: they are
    pydantic models with no frozen config, so `request.qty = 999` succeeds
    on a request this boundary is holding. Anything that kept a reference
    can therefore change the order after its parameters were made durable.

    REFUSED, NEVER REPAIRED. Rewriting the request back to the journal's
    values would silently send an order the caller did not ask for; writing
    a second record would create two authorities for one order's size. Both
    are worse than refusing, so neither is done.
    """


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

#: HTTP statuses this boundary accepts as proof a SUBMISSION was never
#: applied.
#:
#: DELIBERATELY NARROWER THAN `alpaca_client.PERMANENT_HTTP_STATUSES`, which
#: also contains 404. That constant is F15's READ-path classification, where
#: "resource does not exist" is a meaningful answer to a GET. It is not
#: evidence about a POST: nothing in this repository establishes that a 404
#: from the submission endpoint proves the order was never created, and
#: REJECTED asserts exactly that -- "no broker order exists under this
#: identity and none ever will" -- from a TERMINAL state with no outgoing
#: edges, so a later lookup could never correct it.
#:
#: 404 is therefore classified AMBIGUOUS here. AMBIGUOUS is correctable by
#: reconciliation; REJECTED is not. Where the evidence is thin, the
#: recoverable classification is the safe one.
#:
#: This set matches the four statuses `JournalState.REJECTED` itself names.
SUBMISSION_REJECTED_STATUSES: frozenset = frozenset({400, 401, 403, 422})


# ---------------------------------------------------------------------------
# Drift
# ---------------------------------------------------------------------------

#: Request attributes compared against the PreparedRecord before sending.
#:
#: EVERY SEMANTIC FIELD THE RECORD CARRIES, plus the identity. The record is
#: the authority for all of them, so no second fingerprint format is
#: invented and no clone is taken -- a clone would be a second object free
#: to diverge from the one the caller still holds.
#:
#: Read with `getattr(..., None)`: `MarketOrderRequest` has no `limit_price`
#: ATTRIBUTE AT ALL (accessing it raises `AttributeError`), so a direct read
#: would turn a market order into a crash.
DRIFT_CHECKED_FIELDS: tuple = (
    "client_order_id", "symbol", "side", "time_in_force", "type",
    "qty", "notional", "limit_price",
)


def _enum_value(value: object) -> object:
    """
    The `.value` of an enum member, or the value unchanged.

    ALPACA AND JOURNAL ENUMS AGREE ON VALUES, which is what makes a
    comparison possible without a hand-written mapping table: `OrderSide`
    and `JournalSide` are both `buy`/`sell`, `TimeInForce` and
    `JournalTimeInForce` are both `day`/`gtc`, `OrderType` and
    `JournalOrderType` are both `market`/`limit`. Comparing VALUES rather
    than members is what lets one function check both sides without
    importing alpaca-py here.
    """
    return getattr(value, "value", value)


def _numeric(value: object) -> object:
    """
    A float for anything numeric-looking, else the value unchanged.

    alpaca-py coerces `qty=1` to `1.0`, and some builds carry quantities as
    strings. The record holds floats. Comparing without normalising would
    report drift between `1` and `1.0`, which is not drift.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def _expected_request_fields(record: PreparedRecord) -> "dict":
    """The request field values *record* describes, as comparable values."""
    return {
        "client_order_id": record.client_order_id,
        "symbol": record.symbol,
        "side": record.side.value,
        "time_in_force": record.time_in_force.value,
        "type": record.order_type.value,
        "qty": _numeric(record.qty),
        "notional": _numeric(record.notional),
        "limit_price": _numeric(record.limit_price),
    }


def _describe_drift(record: PreparedRecord, request: object) -> "list":
    """
    Every field where *request* disagrees with *record*.

    Returns a list of `(field, expected, actual)`. Empty means they agree.
    """
    expected = _expected_request_fields(record)
    drifted = []
    for field in DRIFT_CHECKED_FIELDS:
        want = expected[field]
        got = getattr(request, field, None)
        got = _numeric(_enum_value(got)) if field in (
            "qty", "notional", "limit_price") else _enum_value(got)
        if want != got:
            drifted.append((field, want, got))
    return drifted


# ---------------------------------------------------------------------------
# Outcome
# ---------------------------------------------------------------------------

class SubmissionOutcome(NamedTuple):
    """
    What the venue did, and the evidence for saying so.

    NOT `FillResult`, and deliberately not shaped like it. That type carries
    an `OrderRecord` with fills, prices and timestamps -- execution
    DISPOSITION, which is R2-B3a's concern. It also collapses every failure
    into `success: bool`, which would erase the single distinction this
    whole boundary exists to preserve: REJECTED means no order exists and
    none will; AMBIGUOUS means one may exist and nobody knows. Those are not
    two shades of failure.

    `state` reuses `JournalState` rather than minting a parallel enum, so
    there is one vocabulary for what happened. It is always exactly one of
    ACKNOWLEDGED, REJECTED or AMBIGUOUS.

    THE ORIGINAL EXCEPTION IS KEPT, not translated. `_mutate_once` re-raises
    untranslated for the same reason: only the original object carries the
    status and type a later reconciler needs.
    """

    #: ACKNOWLEDGED, REJECTED or AMBIGUOUS. Never anything else.
    state: JournalState
    #: The identity, exactly as the PreparedRecord derived it.
    client_order_id: str
    #: The object the broker returned, when it returned one.
    broker_order: Optional[Any] = None
    #: The broker's own order id, when one could be read.
    broker_order_id: Optional[str] = None
    #: The exception the mutation callable raised, unchanged.
    exception: Optional[BaseException] = None
    #: The diagnostic evidence written to the journal.
    observation: Optional[Observation] = None


# ---------------------------------------------------------------------------
# Broker-response reading
# ---------------------------------------------------------------------------

def _http_status(exc: BaseException) -> Optional[int]:
    """
    HTTP status carried by *exc*, or None.

    DUPLICATED FROM `AlpacaClient._http_status` ON PURPOSE, and the
    duplication is cheaper than the alternative. Importing `AlpacaClient`
    for two static helpers would make this module a consumer of the broker
    adapter -- the one dependency it is designed not to have, since its
    whole testability rests on taking an opaque callable instead. The
    semantics are copied exactly, including the reasons.

    Reads ONLY `status_code`. `APIError.code` and `.message` both run
    `json.loads` on the raw body and raise on HTML or an empty body, so
    classification must never depend on them.
    """
    try:
        status = getattr(exc, "status_code", None)
    except Exception:
        return None
    if isinstance(status, bool) or not isinstance(status, int):
        return None
    return status


def _broker_code(exc: BaseException) -> Optional[int]:
    """
    Alpaca's numeric error code carried by *exc*, or None.

    Mirrors `AlpacaClient._broker_error_code`, defensively: `APIError.code`
    is a property that parses the response body and raises on HTML or an
    empty one, so every failure to obtain it means "no code", never "the
    code did not match".
    """
    try:
        code = exc.code                      # noqa: B009 -- property
    except Exception:
        return None
    return code if isinstance(code, int) else None


def _read_returned_identity(order: object) -> Optional[str]:
    """
    The `client_order_id` on a returned broker order, or None.

    None means NOT ESTABLISHED, never "it matched". The caller treats an
    unreadable identity exactly as it treats a wrong one.
    """
    value = getattr(order, "client_order_id", None)
    return value if isinstance(value, str) and value else None


def _read_broker_order_id(order: object) -> Optional[str]:
    """
    The broker's own order id, coerced to text, or None.

    Coerced because alpaca-py returns a `UUID` here, and `TransitionRecord`
    requires a non-empty string.
    """
    value = getattr(order, "id", None)
    if value is None:
        return None
    text = str(value)
    return text or None


def _bounded_note(text: str) -> str:
    """
    A note that `Observation` will accept.

    `MAX_OBSERVATION_TEXT` is 200 and over-long text is REFUSED rather than
    truncated, so an unbounded note would turn a diagnostic into a journal
    failure at exactly the moment the journal matters most. Truncating here
    is a deliberate local choice about OUR OWN generated text, not a silent
    coercion of a caller's.
    """
    return text if len(text) <= 200 else text[:197] + "..."


# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------

class SubmissionBoundary:
    """
    Coordinates one broker mutation across the journal and the permit
    registry.

    BOTH DEPENDENCIES ARE INJECTED AND EXTERNALLY OWNED. This class never
    opens a journal (a startup decision it must not make for itself), never
    constructs a registry (which must be one per process, so a private one
    would silently re-grant every identity), and never closes or replaces
    either. Whoever opened them closes them.

    NOTHING IS CACHED. Not the writer, not its state, not its sequence, not
    the replay. All of them change under this object's feet -- an append
    advances the sequence and a failed one can retire the writer -- so every
    use reads the live session.
    """

    def __init__(self, session: JournalSession,
                 registry: SubmissionPermitRegistry,
                 *, logger: object = None) -> None:
        """
        Take an already-open session and an existing registry.

        PROVENANCE IS CHECKED, NOT ASSUMED (closing the F17-5 injection
        slice's deferred finding). `JournalSession` is a NamedTuple, so a
        hand-built `JournalSession(writer, CREATED, replay)` that
        `open_journal_session` would never have returned must not become
        this object's journal authority. `validate()` is what rejects it,
        and this boundary is the first consumer for which that matters: it
        is about to write durable bytes through the writer that session
        carries.

        THE SESSION CHECK IS EXACT-TYPE, NOT `isinstance`. A subclass
        satisfies `isinstance` while being free to carry any origin and
        replay its author chose, and `validate()` passes it because such an
        object really is internally consistent -- it is simply not the
        session that was opened. An independent review demonstrated the
        same substitution defeating the replay gate outright. `type(...) is`
        cannot be satisfied by a subclass, so this boundary and the gate now
        refuse the substitute independently: two provenance checks, neither
        relying on the other.

        THE REGISTRY CHECK IS DELIBERATELY LEFT AS `isinstance`. That is a
        different type with a different threat model -- a permit registry
        carries no journal authority and cannot forge a replay verdict --
        and tightening it is not this slice's business.

        WHAT IS DELIBERATELY NOT CHECKED. The writer's state. It can change
        between any check here and the append, and `_append_payload` calls
        `_require_ready()` UNDER THE SAME LOCK as the write, so the writer
        is self-enforcing. A pre-check would be redundant, would go stale
        immediately, and would invite exactly the cached view this class
        refuses to hold.

        Args:
            session: An already-open `JournalSession`. Never created here.
            registry: The process's `SubmissionPermitRegistry`. Never
                created here.
            logger: Optional; every call is guarded, so None is safe.

        Raises:
            TypeError: either dependency is of the wrong type.
            MutationJournalError: the session's origin and replay disagree.
        """
        if type(session) is not JournalSession:
            raise TypeError(
                f"session must be exactly a JournalSession, got {session!r} "
                f"of type {type(session).__name__}. The boundary receives an "
                f"already-open session; it never obtains one, and a subclass "
                f"is not one -- it can carry any origin its author chose."
            )
        if not isinstance(registry, SubmissionPermitRegistry):
            raise TypeError(
                f"registry must be a SubmissionPermitRegistry, got "
                f"{registry!r} of type {type(registry).__name__}. The "
                f"boundary receives the process's registry; it never "
                f"constructs one, because a private registry would know "
                f"nothing of what the process has already sent."
            )

        # Provenance, before anything is stored. A session that cannot
        # describe itself coherently must not become this object's journal
        # authority even briefly.
        session.validate()

        self._session: JournalSession = session
        self._registry: SubmissionPermitRegistry = registry
        self._logger = logger

    # -- introspection ---------------------------------------------------

    @property
    def session(self) -> JournalSession:
        """The exact session given, never a copy."""
        return self._session

    @property
    def registry(self) -> SubmissionPermitRegistry:
        """The exact registry given, never a copy."""
        return self._registry

    def provenance_binding(self) -> JournalProvenanceBinding:
        """
        The identity of THIS boundary's journal session, as four scalars.

        F12 S4. The reduction route needs to prove that the inventory it
        reads belongs to the account this journal records, and it must get
        that proof from the SAME boundary that will write its PREPARED
        record -- never from a caller. So the boundary describes its own
        session, and describes nothing else:

          * `session.validate()` re-checks the origin/replay/writer pairing;
          * a CREATED session (no replay) has nothing verified to describe,
            so it refuses rather than inventing a description;
          * the ONLY facts read are the writer's `mode` and `fingerprint`
            and the verified replay's `mode` and `account_fingerprint`.

        A METHOD, NOT A PROPERTY, and nothing is cached: each call derives a
        fresh, immutable `JournalProvenanceBinding`. No session, writer or
        replay is returned or retained, nothing is appended, no lock is
        taken, and the result grants no authority of any kind.

        Raises:
            MutationJournalError: the session's pairing is invalid.
            SubmissionBoundaryError: the session carries no verified replay.
            TypeError / ValueError: the identity facts are malformed or the
                writer and replay disagree.
        """
        session = self._session
        session.validate()
        replay = session.replay
        if replay is None:
            raise SubmissionBoundaryError(
                "no provenance binding: this journal session carries no "
                "verified replay (a session created by this process has "
                "nothing replayed to describe)")
        writer = session.writer
        return JournalProvenanceBinding(
            writer_mode=writer.mode,
            writer_fingerprint=writer.fingerprint,
            replay_mode=replay.mode,
            replay_account_fingerprint=replay.account_fingerprint,
        )

    # -- internals -------------------------------------------------------

    def _log(self, level: str, message: str, *args: object) -> None:
        """Log if a logger was supplied and understands *level*."""
        method = getattr(self._logger, level, None)
        if callable(method):
            try:
                method(message, *args)
            except Exception:                 # pragma: no cover - defensive
                pass

    def _classify(self, exc: BaseException) -> "tuple":
        """
        Map a mutation-call failure onto a state plus its evidence.

        CONSERVATIVE BY CONSTRUCTION. REJECTED is reserved for the four
        statuses `JournalState.REJECTED` itself names as definitive.
        Everything else -- 404 included, and 409, 429, every 5xx, timeouts,
        resets, and anything unrecognised -- is AMBIGUOUS, because for a
        MUTATION a lost or unclear response does not mean a lost order.
        """
        status = _http_status(exc)
        definitive = (status is not None
                      and status in SUBMISSION_REJECTED_STATUSES)
        state = (JournalState.REJECTED if definitive
                 else JournalState.AMBIGUOUS)
        observation = Observation(
            http_status=status,
            broker_code=_broker_code(exc),
            exception_type=type(exc).__name__,
            note=_bounded_note(
                "submission failed with HTTP %s" % status if status is not None
                else "submission failed with no HTTP status"),
        )
        return state, observation

    def _append_transition(self, *, client_order_id: str,
                           state: JournalState,
                           now: object,
                           broker_order_id: Optional[str],
                           observation: Optional[Observation]) -> None:
        """
        Append exactly one transition out of PREPARED.

        THE JOURNAL ASSIGNS THE SEQUENCE, here and at PREPARED. This
        boundary never reads `writer.next_seq`: a value read here and
        appended a moment later describes a journal that another thread may
        already have moved, and the loser of that race lost a real outcome
        record. `append_transition_at_next_seq` takes the number under the
        same lock that orders the append, so there is no window.
        """
        writer = self._session.writer
        record = new_transition_record(
            client_order_id=client_order_id,
            seq=SEQ_UNASSIGNED,
            prev_state=JournalState.PREPARED,
            state=state,
            transition_at=now,
            broker_order_id=broker_order_id,
            last_observation=observation,
        )
        writer.append_transition_at_next_seq(record)

    # -- public API ------------------------------------------------------

    def submit(
        self,
        intent: OrderIntent,
        request: object,
        *,
        symbol: str,
        side: JournalSide,
        order_type: JournalOrderType,
        time_in_force: JournalTimeInForce,
        now: object,
        mutate: Callable[[Any], Any],
        qty: Optional[float] = None,
        notional: Optional[float] = None,
        limit_price: Optional[float] = None,
    ) -> SubmissionOutcome:
        """
        Record, permit and send one broker mutation, exactly once.

        THE IDENTITY HAS ONE SOURCE, AND IT IS NOT THIS METHOD. There is
        deliberately no `client_order_id` parameter and no call to
        `encode_client_order_id`: `new_prepared_record` derives it, because
        it is "the only thing standing between a malformed intent and a
        record". Every downstream use -- the request, the grant, the
        consume, the transition -- reads `record.client_order_id` back from
        that one derivation, so two layers cannot disagree about who was
        told what.

        THE CALLER OWNS THE REQUEST, THIS METHOD OWNS ITS IDENTITY. The
        request arrives policy-complete: priced, sized, TIF'd, already
        checked for venue admissibility. All of that is the executor's and
        none of it is re-decided here. The one field this method writes is
        `client_order_id`, and it writes it BEFORE the record is made
        durable, so what is recorded is what will be sent.

        DRIFT IS CHECKED TWICE, and the second time is the one that matters.
        The first check runs before any durable write, so a mismatched
        request costs nothing. The second runs immediately before the send,
        after the permit is spent, because the request is mutable and a
        reference held elsewhere can change it in between -- the window is
        narrow but it is real, and closing it is cheap. The cost of the late
        check is that a drift detected there has already spent the permit:
        the identity becomes unsendable by this process and PREPARED stands
        as an obligation. That is the safe direction. A silently-sent wrong
        order is not.

        NOTHING IS SENT UNLESS EVERY EARLIER STEP SUCCEEDED. A failed
        PREPARED append, a refused grant, a refused consume or detected
        drift all raise, and the mutation callable is never reached.

        NO TRANSITION IS WRITTEN FOR A REFUSAL. AMBIGUOUS means "an
        ambiguous outcome was OBSERVED by the submitting process"; refusing
        to send observes nothing at the venue, so recording one would be a
        claim about the broker that nobody made. PREPARED alone is the
        honest durable state, and it already means "may or may not have
        reached the broker".

        Args:
            intent: The identity of this order. Not minted here.
            request: The policy-complete broker request. Mutated only to
                carry `client_order_id`.
            symbol: Venue symbol, recorded verbatim.
            side: `JournalSide.BUY` or `.SELL`.
            order_type: `JournalOrderType.MARKET` or `.LIMIT`.
            time_in_force: `JournalTimeInForce.DAY` or `.GTC`.
            now: Aware UTC datetime for both records. Supplied, never read
                from a clock here, so tests and production share one
                source of time.
            mutate: Called with *request* exactly once. Whatever it raises
                is classified, never translated.
            qty: Quantity, XOR *notional*.
            notional: Dollar notional, XOR *qty*.
            limit_price: Required for LIMIT, forbidden for MARKET.

        Returns:
            SubmissionOutcome: ACKNOWLEDGED, REJECTED or AMBIGUOUS.

        Raises:
            TypeError: *mutate* is not callable.
            OrderIntentError: the intent is malformed.
            JournalRecordError: the record parameters are malformed.
            RequestDriftError: the request disagrees with the record.
            SubmissionBoundaryError: the request would not carry the
                identity.
            SubmissionPermitError: no first-submit right is available.
            MutationJournalError: a durable append failed.
        """
        if not callable(mutate):
            raise TypeError(
                f"mutate must be callable, got {mutate!r} of type "
                f"{type(mutate).__name__}."
            )

        # 1-2. The record, which DERIVES the identity. Any malformed input
        # fails here, before a single durable byte and before any permit.
        record = new_prepared_record(
            intent,
            symbol=symbol,
            side=side,
            order_type=order_type,
            time_in_force=time_in_force,
            created_at=now,
            # NOT A SEQUENCE, AND DELIBERATELY NOT READ FROM THE WRITER. The
            # record exists at this point only to DERIVE `client_order_id`
            # and to be drift-checked; the journal's sequence is handed out
            # by the writer under its own lock at step 6. Reading
            # `writer.next_seq` here and appending later is precisely the
            # window in which another thread could take the number, which
            # cost one legitimate submission per collision.
            seq=SEQ_UNASSIGNED,
            qty=qty,
            notional=notional,
            limit_price=limit_price,
        )
        client_order_id = record.client_order_id

        # 3-4. Stamp the one derived identity onto the caller's request.
        try:
            request.client_order_id = client_order_id
        except Exception as exc:
            raise SubmissionBoundaryError(
                f"could not set client_order_id on the request object "
                f"{type(request).__name__}: {exc}. The identity must reach "
                f"the request before the record is made durable, so that "
                f"what is recorded is what will be sent.",
                client_order_id=client_order_id, prepared=False,
            ) from exc

        # 5. First drift check: free, because nothing is durable yet.
        self._require_no_drift(record, request, prepared=False)

        # 6. Durable PREPARED, and the journal assigns its sequence here.
        # A raise means the caller must not treat the record as recorded --
        # and means no permit is ever created. The returned record is the
        # one actually on disk, so it replaces the local draft.
        record = self._session.writer.append_prepared_at_next_seq(record)

        # 7. Permission, only now. A permit for an identity with no durable
        # record would be a right nothing could reconcile.
        permit = self._registry.grant(client_order_id)

        # 8. Spend it BEFORE the send, so the right is gone while the
        # request is in flight.
        self._registry.consume_before_send(permit)

        # 9. Second drift check, immediately before the call. The request is
        # mutable and the reference is not ours alone.
        self._require_no_drift(record, request, prepared=True)

        # 10. Exactly one attempt. No loop, no sleep, no backoff, no status
        # exemption -- resending an intent whose fate is unknown is the
        # hazard this whole boundary exists to bound.
        try:
            order = mutate(request)
        except BaseException as exc:
            state, observation = self._classify(exc)
            self._log("warning",
                      "F17-5 submission %s for %s: %s",
                      state.value, client_order_id, exc)
            self._append_transition(
                client_order_id=client_order_id, state=state, now=now,
                broker_order_id=None, observation=observation)
            return SubmissionOutcome(
                state=state, client_order_id=client_order_id,
                exception=exc, observation=observation)

        return self._acknowledge(
            record=record, order=order, now=now)

    # -- outcome handling ------------------------------------------------

    def _require_no_drift(self, record: PreparedRecord, request: object,
                          *, prepared: bool) -> None:
        """Refuse a request that disagrees with the record describing it."""
        drifted = _describe_drift(record, request)
        if not drifted:
            return
        detail = "; ".join(
            "%s: record=%r request=%r" % (f, want, got)
            for f, want, got in drifted)
        raise RequestDriftError(
            f"the broker request no longer matches its PreparedRecord "
            f"({detail}). Refusing to send: the journal would describe one "
            f"order and the venue would receive another. The request is not "
            f"repaired -- only the caller can know which side is wrong.",
            client_order_id=record.client_order_id, prepared=prepared,
        )

    def _acknowledge(self, *, record: PreparedRecord, order: object,
                     now: object) -> SubmissionOutcome:
        """
        Classify a SUCCESSFUL broker call and record its outcome.

        IDENTITY IS THE WHOLE TEST. `ACKNOWLEDGED` means exactly "the broker
        returned an order object whose client_order_id matched". Symbol,
        side, quantity and fill state are NOT required to match, and
        requiring them would be actively less safe: a venue-side
        normalisation would block the acknowledgement of an order that
        demonstrably exists, leaving a live order recorded as merely
        PREPARED. Disposition is R2-B3a's question, not this one.
        """
        client_order_id = record.client_order_id
        returned = _read_returned_identity(order)
        broker_order_id = _read_broker_order_id(order)

        if returned != client_order_id:
            # The call succeeded, so SOMETHING was applied -- but not
            # provably ours. Not REJECTED: that would claim nothing was
            # applied, from a terminal state no later lookup could correct.
            # The read path already treats a wrong-identity answer as its
            # own class of error (`OrderLookupIdentityError`); this mirrors
            # it on the write path.
            observation = Observation(
                exception_type=None,
                note=_bounded_note(
                    "identity mismatch: requested %s, broker returned %s"
                    % (client_order_id, returned)),
            )
            self._log("error",
                      "F17-5 identity mismatch: requested %s, returned %s",
                      client_order_id, returned)
            self._append_transition(
                client_order_id=client_order_id,
                state=JournalState.AMBIGUOUS, now=now,
                broker_order_id=None, observation=observation)
            return SubmissionOutcome(
                state=JournalState.AMBIGUOUS, client_order_id=client_order_id,
                broker_order=order, broker_order_id=broker_order_id,
                observation=observation)

        if not broker_order_id:
            # The identity matched but the handle is unreadable.
            # ACKNOWLEDGED requires a broker_order_id -- "recording it
            # without the id would discard the only handle on that order" --
            # so the honest state is AMBIGUOUS, not a fabricated id.
            observation = Observation(
                note=_bounded_note(
                    "identity matched but the broker order id was "
                    "unreadable, so ACKNOWLEDGED cannot be recorded"),
            )
            self._log("error",
                      "F17-5 matched identity %s with no readable order id",
                      client_order_id)
            self._append_transition(
                client_order_id=client_order_id,
                state=JournalState.AMBIGUOUS, now=now,
                broker_order_id=None, observation=observation)
            return SubmissionOutcome(
                state=JournalState.AMBIGUOUS, client_order_id=client_order_id,
                broker_order=order, observation=observation)

        self._append_transition(
            client_order_id=client_order_id,
            state=JournalState.ACKNOWLEDGED, now=now,
            broker_order_id=broker_order_id, observation=None)
        return SubmissionOutcome(
            state=JournalState.ACKNOWLEDGED, client_order_id=client_order_id,
            broker_order=order, broker_order_id=broker_order_id)
