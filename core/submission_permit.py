"""
submission_permit.py

Process-local first-submit permission for one broker-order intent (audit
F17-5).

WHAT THIS OWNS. Exactly one question, asked once per identity per process:
may this process send a FIRST broker mutation for this `client_order_id`?
It answers from memory alone and forgets nothing until the process ends.

WHY IT CANNOT BE DURABLE. F17-3a states the rule this module exists to
enforce: between durably recording PREPARED and sending the request, the
writing process holds additional in-memory knowledge -- "this request has
not been sent yet" -- and that knowledge licenses exactly one submit
attempt. After a restart the byte-identical record carries NONE of it and
means only "may or may not have been submitted". So:

    NO code may infer permission to submit merely from reading PREPARED
    out of the journal.

A replayed PREPARED is an obligation to reconcile, never a right to send.
That is why no `SUBMITTING` journal state exists, why F17-3c refuses to
expose `safe_to_submit`, and why this module has no persistence of any kind:
storing a permit would recreate exactly the durable permission the design
forbids.

THE INVARIANT.

    For one exact `client_order_id` in one process, at most one permit is
    ever granted, and at most one consume ever succeeds.

CONSUME BEFORE THE SEND, NOT AFTER -- which is why the method is named
`consume_before_send`. A permit consumed after the broker returns would
still be held while the request was in flight, so a crash or a concurrent
caller mid-flight could obtain a second right to send the same intent.
Consuming first means the right is spent even if the process dies during the
call, and the durable PREPARED record is then a reconciliation obligation
rather than a licence to retry.

THIS IS NOT IDEMPOTENCY, AND NOT RETRY AUTHORISATION. Alpaca's duplicate-
`client_order_id` semantics are UNDOCUMENTED and were deliberately not
tested by the F17 probe, so nothing here makes a resubmission safe. A
refused permit means "this process may not send again", never "sending
again would be harmless". Re-sending after an ambiguous outcome requires
reconciliation, which is F17-5/F17-7's and is not implemented here.

NOTHING IS EVER EVICTED, AND THAT IS DELIBERATE. Entries are retained for
the life of the registry because forgetting a CONSUMED identity would
silently re-grant it -- an eviction policy here is a re-permission policy.
The cost is memory proportional to the number of distinct identities a
process has seen, on the order of the key string plus a small enum
reference per entry. There is deliberately no ceiling: inventing one would
be a capacity policy that trades the invariant for bytes. Journal rotation
and process lifetime are the real bounds.

WHAT THIS DOES NOT OWN. The broker -- nothing here builds, sends or names a
request. The journal -- it imports no writer, session, record or state, and
appends nothing. Identity -- F17-2's `encode_client_order_id` remains the
sole authority on what a valid identity is; this module keys on the exact
string it is handed and validates only that it is a non-empty one, so no
second identity policy can drift from the first. Reconciliation, retry
policy, symbol serialisation and startup recovery.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum
from typing import Dict

__all__ = [
    "PermitState",
    "SubmissionPermit",
    "SubmissionPermitError",
    "SubmissionPermitRegistry",
]


class PermitState(Enum):
    """
    What this process knows about one identity's first-submit right.

    THREE STATES, AND THE THIRD IS THE POINT. UNKNOWN and GRANTED alone
    would let a consumed identity fall back to UNKNOWN and be granted
    again, which is the duplicate submission this module exists to stop.
    CONSUMED is therefore terminal within a process.
    """

    #: No permit has ever been granted for this identity in this process.
    UNKNOWN = "unknown"
    #: A single-use permit exists and has not been consumed.
    GRANTED = "granted"
    #: The permit was consumed. Terminal -- no further permit is possible
    #: for this identity without a fresh process.
    CONSUMED = "consumed"


class SubmissionPermitError(RuntimeError):
    """
    A first-submit right was requested or spent out of order.

    ONE TYPE, WITH THE OBSERVED STATE ATTACHED. Duplicate grant,
    consume-before-grant and duplicate consume are all the same class of
    mistake -- an attempt to obtain a right this process does not have --
    and callers that must tell them apart read `state`, never the message.
    Parsing a message to decide whether an order may be sent would be the
    worst possible coupling.
    """

    def __init__(self, message: str, *, client_order_id: str,
                 state: PermitState) -> None:
        super().__init__(message)
        #: The identity the refusal is about.
        self.client_order_id = client_order_id
        #: The state actually observed at refusal time.
        self.state = state


@dataclass(frozen=True)
class SubmissionPermit:
    """
    Evidence that a permit was granted, and the identity it covers.

    FROZEN, AND CARRYING NO RIGHT OF ITS OWN. The right lives in the
    registry, not in this object, so copying, pickling or re-using a permit
    grants nothing: `consume_before_send` re-checks the registry under its
    lock every time. If the right lived here, two references to one permit
    would be two rights.
    """

    client_order_id: str


class SubmissionPermitRegistry:
    """
    The process-local record of which identities may still be sent once.

    PER-INSTANCE, NEVER CLASS-LEVEL. State is held on the instance so a
    fresh registry genuinely knows nothing -- the property that makes a
    process restart destroy permission, leaving the durable PREPARED record
    to reconciliation. A module-level singleton or class attribute would
    make that false in tests and, worse, would survive re-instantiation in
    production.

    Thread-safe: every check-and-transition happens under one lock, so N
    threads racing the same identity produce exactly one winner. Different
    identities never contend semantically -- they share the lock only for
    the moment a dict entry is read and written.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: Dict[str, PermitState] = {}

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def _require_identity(client_order_id: object) -> str:
        """
        Refuse anything that is not a non-empty string, and NOTHING MORE.

        VALIDATION STOPS HERE ON PURPOSE. F17-2 owns what a valid
        `client_order_id` looks like; re-checking its pattern or length
        here would be a second policy free to drift from the first. The key
        is used verbatim -- no trim, case-fold, truncation or re-encoding --
        because a transformed key would track a different identity than the
        one the order was submitted under.
        """
        if not isinstance(client_order_id, str) or not client_order_id:
            raise ValueError(
                f"client_order_id must be a non-empty string, got "
                f"{client_order_id!r}."
            )
        return client_order_id

    # -- public API ------------------------------------------------------

    def state(self, client_order_id: str) -> PermitState:
        """
        The state this process holds for *client_order_id*.

        Provided so callers and tests can observe the machine without
        provoking a transition or parsing an error message. Reading state
        is not permission: only a granted permit, consumed once, is.
        """
        key = self._require_identity(client_order_id)
        with self._lock:
            return self._states.get(key, PermitState.UNKNOWN)

    def grant(self, client_order_id: str) -> SubmissionPermit:
        """
        Grant the one first-submit permit for *client_order_id*.

        Call this in the same process flow that durably wrote PREPARED --
        never from a replayed record, which carries no permission at all.

        Raises:
            ValueError: *client_order_id* is not a non-empty string. No
                registry state changes.
            SubmissionPermitError: a permit was already granted (state
                GRANTED) or already consumed (state CONSUMED) in this
                process. `error.state` says which.
        """
        key = self._require_identity(client_order_id)
        with self._lock:
            current = self._states.get(key, PermitState.UNKNOWN)
            if current is not PermitState.UNKNOWN:
                raise SubmissionPermitError(
                    f"first-submit permit for {key!r} is already {current.value}; "
                    f"refusing a second permit. Re-sending an intent this "
                    f"process has already permitted requires reconciliation, "
                    f"not another permit.",
                    client_order_id=key, state=current)
            self._states[key] = PermitState.GRANTED
        return SubmissionPermit(client_order_id=key)

    def consume_before_send(self, permit: SubmissionPermit) -> None:
        """
        Spend the permit, BEFORE the broker call is issued.

        The ordering is the safety property, not a style preference: the
        right must be gone while the request is in flight, so that a crash
        or a concurrent caller cannot obtain a second right to send the
        same intent.

        Raises:
            ValueError: *permit* is not a `SubmissionPermit`, or carries an
                invalid identity. No registry state changes.
            SubmissionPermitError: nothing was granted for this identity
                (state UNKNOWN) or it was already spent (state CONSUMED).
                `error.state` says which.
        """
        if not isinstance(permit, SubmissionPermit):
            raise ValueError(
                f"permit must be a SubmissionPermit, got {permit!r}."
            )
        key = self._require_identity(permit.client_order_id)
        with self._lock:
            current = self._states.get(key, PermitState.UNKNOWN)
            if current is not PermitState.GRANTED:
                raise SubmissionPermitError(
                    f"no unconsumed first-submit permit for {key!r} "
                    f"(state {current.value}); refusing. A permit is spent "
                    f"once, before the send.",
                    client_order_id=key, state=current)
            self._states[key] = PermitState.CONSUMED
